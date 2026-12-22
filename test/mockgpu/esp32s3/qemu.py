# DEV=MOCK+ESP32S3: the board is Espressif's QEMU, running the RPC firmware. Kernels take the board's whole path: the Xtensa compiler, the flat binary
# linked at its load address, the RPC protocol and the PIE assembly
import atexit, functools, os, pathlib, shutil, socket, subprocess, tempfile
from tinygrad.helpers import getenv, unwrap
from tinygrad.runtime import ops_esp32s3

FIRMWARE = pathlib.Path(__file__).parents[3] / "extra/esp32s3/rpc_firmware/main"
HEADERS = ["sdkconfig.h", "freertos/FreeRTOS.h", "esp_attr.h", "esp_heap_caps.h", "esp_timer.h", "esp_rom_crc.h", "driver/uart.h"]
LINKER_SCRIPT = """ENTRY(_start)
MEMORY { iram (rwx) : ORIGIN = 0x40378000, LENGTH = 0x18000 dram (rw) : ORIGIN = 0x3FCA0000, LENGTH = 0x60000 }
SECTIONS {
  .vectors : { *(.vectors.literal) *(.vectors) } > iram
  .text : { *(.literal .literal.*) *(.text .text.*) } > iram
  .iram_pool (NOLOAD) : ALIGN(16) { *(.iram_pool) } > iram
  .data : ALIGN(16) { *(.rodata .rodata.*) *(.data .data.*) *(.sdata*) } > dram
  .bss (NOLOAD) : ALIGN(16) { _bss_start = .; *(.bss .bss.*) *(.sbss*) *(COMMON) . = ALIGN(16); _bss_end = .; . += 0x8000; _stack = .; } > dram
  _heap_start = ALIGN(16); _heap_end = ORIGIN(dram) + LENGTH(dram);
}"""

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
                  f"-DPSRAM_SIZE={getenv('MOCK_PSRAM_MB', 32) << 20}", "-Wl,--no-warn-rwx-segments", f"-T{out}/link.ld",
                  str(pathlib.Path(__file__).with_name("esp_idf_shim.c")), "-lgcc", "-lc", "-o", str(out / "firmware.elf")], check=True)
  return out / "firmware.elf"

def start_qemu(addr:str="", timeout:float=60.0):
  if (exe:=qemu()) is None: raise RuntimeError("MOCK+ESP32S3 needs Espressif's qemu-system-xtensa: idf_tools.py install qemu-xtensa")
  with tempfile.TemporaryDirectory() as td, socket.create_server(("127.0.0.1", 0)) as srv:
    srv.settimeout(timeout)
    proc = subprocess.Popen([exe, "-M", "esp32s3", "-m", f"{getenv('MOCK_PSRAM_MB', 32)}M",
                             "-display", "none", "-monitor", "none", "-semihosting", "-serial", f"tcp:127.0.0.1:{srv.getsockname()[1]}",
                             "-kernel", str(build_firmware(pathlib.Path(td)))], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    atexit.register(proc.kill)
    try: sock = srv.accept()[0]
    except TimeoutError as e:
      proc.kill()
      raise RuntimeError(f"QEMU did not start: {proc.communicate()[1].decode()}") from e
    sock.settimeout(timeout)
    # the ELF is read before the CPU runs: wait for the first answer before its directory goes away
    sock.sendall(ops_esp32s3.rpc_pack(ops_esp32s3.CMD_PING))
    ops_esp32s3.rpc_read(sock.recv)
  def recv(n:int) -> bytes:
    if not (ret:=sock.recv(n)): raise RuntimeError(f"QEMU ended with code {proc.wait()} (81: break, 82: exception, 83: double exception)")
    return ret
  def close():
    sock.close()
    proc.kill()
    proc.wait()
    atexit.unregister(proc.kill)
  return recv, sock.sendall, close

# QEMU 9.2.2 (20260417) loads the 40-bit accumulator without its sign (ee.ld.accx.ip), the hardware does not: the sum starts at 0 here, and the
# old value is added to its low 32 bits afterwards
def without_accx_reload(src:str) -> str:
  def fix(l:str) -> str:
    if "ee.ld.accx.ip %[s],0" not in l: return l
    l = l.replace("ee.ld.accx.ip %[s],0", "ee.zero.accx").replace(
      "ee.st.accx.ip %[s],8", r"rur.accx_0 %[t]\nl32i %[v],%[s],0\nadd %[t],%[t],%[v]\ns32i %[t],%[s],0\naddi %[s],%[s],8")
    return l.replace("int n =", "int t, v, n =").replace('[b]"+r"(b) :', '[b]"+r"(b), [t]"=&r"(t), [v]"=&r"(v) :')
  return "\n".join(map(fix, src.split("\n")))

class QEMUCompiler(ops_esp32s3.ESP32S3Compiler):
  def __init__(self, board:bool):
    super().__init__(board)
    if board and self.cachekey is not None: self.cachekey = "compile_esp32s3_qemu"  # never served to the board
  def compile(self, src:str) -> bytes: return super().compile(without_accx_reload(src) if self.board else src)

os.environ["ESP32S3_ADDR"] = "qemu"
ops_esp32s3.ESP32S3Compiler, ops_esp32s3._open_tcp = QEMUCompiler, start_qemu  # type: ignore[misc]
