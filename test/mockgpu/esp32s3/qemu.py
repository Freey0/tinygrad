# DEV=MOCK+ESP32S3: the board is Espressif's QEMU, running the RPC firmware. Kernels take the board's whole path: the Xtensa compiler, the flat binary
# linked at its load address, the RPC protocol and the PIE assembly
import atexit, functools, pathlib, re, shutil, socket, subprocess, tempfile
from tinygrad.helpers import unwrap
from tinygrad.renderer import Compiler
from tinygrad.runtime import ops_esp32s3

FIRMWARE = pathlib.Path(__file__).parents[3] / "extra/esp32s3/rpc_firmware/main"
HEADERS = ["sdkconfig.h", "freertos/FreeRTOS.h", "freertos/task.h", "esp_heap_caps.h", "esp_memory_utils.h", "esp_timer.h", "esp_rom_crc.h",
           "driver/uart.h", "esp_partition.h", "soc/ext_mem_defs.h"]
PSRAM_MB = 32
LINKER_SCRIPT = """ENTRY(_start)
MEMORY { iram (rwx) : ORIGIN = 0x40378000, LENGTH = 0x18000 dram (rw) : ORIGIN = 0x3FCA0000, LENGTH = 0x60000 }
SECTIONS {
  .vectors : { *(.vectors.literal) *(.vectors) } > iram
  .text : { *(.literal .literal.*) *(.text .text.*) } > iram
  .data : ALIGN(16) { *(.rodata .rodata.*) *(.data .data.*) *(.sdata*) } > dram
  .bss (NOLOAD) : ALIGN(16) { _bss_start = .; *(.bss .bss.*) *(.sbss*) *(COMMON) . = ALIGN(16); _bss_end = .; . += 0x8000; _stack = .; } > dram
  _heap_start = ALIGN(16); _heap_end = ORIGIN(dram) + LENGTH(dram);
}"""

def qemu_code(src:str) -> str:
  """ee.ldxq.32 loads the word before in QEMU 9.2.2: the helpers that look up a table get the address of its second word"""
  def later(m:re.Match) -> str:
    t = unwrap(re.search(r"ee\.ldxq\.32 q\d,q\d,(%\d)", m[0]))[1]
    return m[0].replace('"r"(t)', '"a"(t)').replace('volatile("', f'volatile("addi.n {t},{t},4\\n') \
               .replace("ee.vst.128.ip q2,%0,0", f"ee.vst.128.ip q2,%0,0\\naddi.n {t},{t},-4")
  return re.sub(r"(?s)#ifndef TINYGRAD_ESP32S3_q?vlut.*?#endif", later, src)

class QEMUCompiler(ops_esp32s3.ESP32S3Compiler):
  def __init__(self): Compiler.__init__(self, "compile_esp32s3_qemu")
  def compile_cached(self, src:str) -> bytes: return super().compile_cached(qemu_code(src))

@functools.cache
def qemu() -> str|None:
  # not any qemu-system-xtensa: only Espressif's has the esp32s3 machine
  found = [str(p) for p in sorted(pathlib.Path.home().glob(".espressif/tools/qemu-xtensa/*/qemu/bin/qemu-system-xtensa"), reverse=True)]
  if (path:=shutil.which("qemu-system-xtensa")) is not None: found.append(path)
  return next((q for q in found if b"esp32s3" in subprocess.run([q, "-M", "help"], capture_output=True).stdout), None)

def build_firmware(out:pathlib.Path) -> pathlib.Path:
  for h in HEADERS:
    (out / h).parent.mkdir(exist_ok=True)
    (out / h).touch()
  (out / "link.ld").write_text(LINKER_SCRIPT)
  subprocess.run([unwrap(ops_esp32s3._xtensa_gcc()), "-O2", "-ffreestanding", "-nostartfiles", "-mlongcalls", f"-I{out}", f"-I{FIRMWARE}",
                  f"-DPSRAM_SIZE={PSRAM_MB << 20}", "-Wl,--no-warn-rwx-segments", f"-T{out}/link.ld",
                  str(pathlib.Path(__file__).with_name("esp_idf_shim.c")), "-lgcc", "-lc", "-o", str(out / "firmware.elf")], check=True)
  return out / "firmware.elf"

def start_qemu(timeout:float=60.0):
  if (exe:=qemu()) is None: raise RuntimeError("MOCK+ESP32S3 needs Espressif's qemu-system-xtensa: idf_tools.py install qemu-xtensa")
  sock: socket.socket|None = None
  with tempfile.TemporaryDirectory() as td, socket.create_server(("127.0.0.1", 0)) as srv:
    srv.settimeout(timeout)
    proc = subprocess.Popen([exe, "-M", "esp32s3", "-m", f"{PSRAM_MB}M",
                             "-display", "none", "-monitor", "none", "-semihosting", "-serial", f"tcp:127.0.0.1:{srv.getsockname()[1]}",
                             "-kernel", str(build_firmware(pathlib.Path(td)))], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    atexit.register(proc.kill)
    try:
      sock = srv.accept()[0]
      sock.settimeout(timeout)
      # the ELF is read before the CPU runs: wait for the first answer before its directory goes away
      sock.sendall(ops_esp32s3.rpc_pack(ops_esp32s3.CMD_PING))
      ops_esp32s3.rpc_read(sock.recv)
    except BaseException as e:
      if sock is not None: sock.close()
      proc.kill()
      err = proc.communicate()[1].decode()
      atexit.unregister(proc.kill)
      if isinstance(e, TimeoutError): raise RuntimeError(f"QEMU did not start: {err}") from e
      raise
  assert sock is not None
  def recv(n:int) -> bytes:
    if not (ret:=sock.recv(n)): raise RuntimeError(f"QEMU ended with code {proc.wait()} (81: break, 82: exception, 83: double exception)")
    return ret
  def close():
    sock.close()
    proc.kill()
    proc.wait()
    atexit.unregister(proc.kill)
  return recv, sock.sendall, close
