# DEV=MOCK+ESP32S3: the board is Espressif's QEMU, running the RPC firmware. Kernels take the board's whole path: the Xtensa compiler, the flat binary
# linked at its load address, the RPC protocol and the PIE assembly
import atexit, contextlib, functools, hashlib, os, pathlib, re, shutil, socket, subprocess, tempfile
from tinygrad.device import Compiled
from tinygrad.helpers import Target, diskcache, system, temp, unwrap
from tinygrad.renderer.esp32s3 import ESP32S3Renderer
from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler, ESP32S3Device, RPCIface, _xtensa_gcc

ROOT = pathlib.Path(__file__).parents[3]
SOURCES = ["test/mockgpu/esp32s3/esp_idf_shim.c", "extra/esp32s3/rpc_firmware/main/tinygrad_rpc.c", "extra/esp32s3/esp32s3_smp.h"]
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

@functools.cache
def qemu() -> str|None:
  # not any qemu-system-xtensa: only Espressif's has the esp32s3 machine
  found = [str(p) for p in sorted(pathlib.Path.home().glob(".espressif/tools/qemu-xtensa/*/qemu/bin/qemu-system-xtensa"), reverse=True)]
  if (path:=shutil.which("qemu-system-xtensa")) is not None: found.append(path)
  return next((q for q in found if b"esp32s3" in subprocess.run([q, "-M", "help"], capture_output=True).stdout), None)

@diskcache
def build_firmware(cmd:str, files:dict[str, str]) -> bytes:
  """gcc sees nothing but these files: a change of any of them, or of the command, is another key of the cache"""
  with tempfile.TemporaryDirectory() as td:
    for name, text in files.items():
      (path:=pathlib.Path(td, name)).parent.mkdir(parents=True, exist_ok=True)
      path.write_text(text)
    system(f"{cmd} -o firmware.elf", cwd=td)
    return pathlib.Path(td, "firmware.elf").read_bytes()

def firmware() -> str:
  cmd = (f"{unwrap(_xtensa_gcc())} -O2 -ffreestanding -nostartfiles -mlongcalls -I. -Iextra/esp32s3/rpc_firmware/main "
         f"-DPSRAM_SIZE={PSRAM_MB << 20} -Wl,--no-warn-rwx-segments -Tlink.ld {SOURCES[0]} -lgcc -lc")
  elf = build_firmware(cmd, {**dict.fromkeys(HEADERS, ""), "link.ld": LINKER_SCRIPT, **{f: (ROOT / f).read_text() for f in SOURCES}})
  # it stays there: QEMU reads it some time after it was started, and other processes use it too
  path = pathlib.Path(temp(f"esp32s3_qemu_{hashlib.sha256(elf).hexdigest()}.elf", append_user=True))
  if not path.exists() or path.read_bytes() != elf:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f: f.write(elf)
    os.replace(f.name, path)
  return str(path)

def start_qemu():
  if (exe:=qemu()) is None: raise RuntimeError("MOCK+ESP32S3 needs Espressif's qemu-system-xtensa: idf_tools.py install qemu-xtensa")
  sock, uart = socket.socketpair()
  sock.settimeout(Compiled.wait_timeout_ms / 1000)
  with uart:
    proc = subprocess.Popen([exe, "-M", "esp32s3", "-m", f"{PSRAM_MB}M", "-display", "none", "-monitor", "none", "-semihosting",
                             "-chardev", f"socket,id=uart,fd={uart.fileno()}", "-serial", "chardev:uart", "-kernel", firmware()],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, pass_fds=[uart.fileno()])
  atexit.register(proc.kill)
  def recv(n:int) -> bytes:
    with contextlib.suppress(ConnectionError):
      if (ret:=sock.recv(n)): return ret
    err = unwrap(proc.stderr).read().decode()
    raise RuntimeError(f"QEMU ended with code {proc.wait()} (81: break, 82: exception, 83: double exception) {err}")
  def send(data:bytes):
    with contextlib.suppress(ConnectionError): sock.sendall(data)  # it has ended: recv says why
  def close():
    sock.close()
    with proc: proc.kill()
    atexit.unregister(proc.kill)
  return recv, send, close

class QEMUCompiler(ESP32S3Compiler):
  def compile_cached(self, src:str) -> bytes: return super().compile_cached(qemu_code(src))

class MockESP32S3Renderer(ESP32S3Renderer):
  def __init__(self, target:Target):
    super().__init__(target)
    # a process with DEV=MOCK can compile for the board too. The results of BEAM are not the same for both, the suffix is in the key of its cache
    if target.interface == "MOCK": self.compiler, self.suffix = QEMUCompiler(), f"MOCK_{self.suffix}"

class MOCKIface(RPCIface):
  def __init__(self, dev:ESP32S3Device|None=None, device_id:int=0): super().__init__(*start_qemu())

ESP32S3Device.ifaces, ESP32S3Device.renderers = [*ESP32S3Device.ifaces, MOCKIface], [MockESP32S3Renderer]
