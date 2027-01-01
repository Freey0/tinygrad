# DEV=MOCK+ESP32S3: the board is Espressif's QEMU, running the RPC firmware. Kernels take the board's whole path: the Xtensa compiler, the flat binary
# linked at its load address, the RPC protocol and the PIE assembly
import atexit, contextlib, functools, hashlib, os, pathlib, shutil, socket, subprocess, tempfile
from tinygrad.device import Compiled
from tinygrad.helpers import Target, diskcache, system, temp, unwrap
from tinygrad.renderer import Renderer
from tinygrad.runtime.ops_esp32s3 import ESP32S3Compiler, ESP32S3Device, RPCIface, _xtensa_gcc

ROOT = pathlib.Path(__file__).parents[3]
SOURCES = ["test/mockgpu/esp32s3/esp_idf_shim.c", "extra/esp32s3/rpc_firmware/main/tinygrad_rpc.c", "extra/esp32s3/esp32s3_smp.h"]
HEADERS = ["sdkconfig.h", "freertos/FreeRTOS.h", "freertos/task.h", "esp_heap_caps.h", "esp_memory_utils.h", "esp_timer.h", "esp_rom_crc.h",
           "driver/uart.h", "esp_partition.h", "soc/ext_mem_defs.h"]
PSRAM_MB = 32
LINKER_SCRIPT = """ENTRY(_start)
MEMORY { iram (rwx) : ORIGIN = 0x40378000, LENGTH = 0x18000 dram (rw) : ORIGIN = 0x3FCA0000, LENGTH = 0x60000 }
SECTIONS {
  .core1 : { *(.core1) } > iram
  .vectors : { *(.vectors.literal) *(.vectors) } > iram
  .text : { *(.literal .literal.*) *(.text .text.*) } > iram
  .data : ALIGN(16) { *(.rodata .rodata.*) *(.data .data.*) *(.sdata*) } > dram
  .bss (NOLOAD) : ALIGN(16) { _bss_start = .; *(.bss .bss.*) *(.sbss*) *(COMMON) . = ALIGN(16); _bss_end = .; . += 0x8000; _stack = .; } > dram
  _heap_start = ALIGN(16); _heap_end = ORIGIN(dram) + LENGTH(dram);
}"""

# What QEMU 9.2.2 does wrong. These macros have the names of the instructions, _ is the instruction itself. The firmware ends with code 84 if a newer
# QEMU does one of them right: then its macro has to go.
# ee.ldxq.32 loads the word before (espressif/qemu issue 162). ee.vadds and ee.vsubs stop one above the lowest value, at -127, the chip at -128 (TRM
# 1.8.76): they are done lane by lane, below the stack, where nothing else writes as long as there are no interrupts
# wur.accx_1 does not see the sign of the 40 bits: a negative sum that comes back from memory is a large one, and the next ee.vmulas makes the limit
# of it. The sum is written with 2^39 added, multiplications take that away again: 64 times 8 of -2^15*(2^15-1), and 8 of -2^15*2^6
# 32 bits: if the result has another sign than both operands (of a difference: the second one inverted), it is the limit on the side of the first one
QEMU_FIXES = r"""__asm__(".macro ee.ldxq.32 qu,qs,as,sel4,sel8\n addi \\as,\\as,4\n"
  " _ee.ldxq.32 \\qu,\\qs,\\as,\\sel4,\\sel8\n addi \\as,\\as,-4\n .endm\n"
  ".macro wur.accx_1 as\n addi a1,a1,-128\n s32i a2,a1,32\n s32i a3,a1,36\n mov a2,\\as\n bbsi a2,7,1f\n _wur.accx_1 a2\n j 3f\n"
  " 1: ee.vst.128.ip q0,a1,16\n ee.vst.128.ip q1,a1,-16\n movi a3,128\n xor a2,a2,a3\n _wur.accx_1 a2\n"
  " movi a2,-1\n slli a2,a2,15\n s16i a2,a1,40\n addi a2,a2,-1\n s16i a2,a1,42\n movi a2,64\n s16i a2,a1,44\n addi a3,a1,40\n"
  " ee.vldbc.16.ip q0,a3,2\n ee.vldbc.16.ip q1,a3,2\n 2: ee.vmulas.s16.accx q0,q1\n addi a2,a2,-1\n bnez a2,2b\n"
  " ee.vldbc.16.ip q1,a3,0\n ee.vmulas.s16.accx q0,q1\n ee.vld.128.ip q0,a1,16\n ee.vld.128.ip q1,a1,-16\n"
  " 3: l32i a2,a1,32\n l32i a3,a1,36\n addi a1,a1,64\n addi a1,a1,64\n .endm\n"
  ".macro tg_lane op,at,ld,st,bits\n \\ld a2,a1,\\at\n \\ld a3,a1,\\at+16\n sext a2,a2,\\bits\n sext a3,a3,\\bits\n"
  " \\op a2,a2,a3\n clamps a2,a2,\\bits\n \\st a2,a1,\\at\n .endm\n"
  ".macro tg_sat op,step,ld,st,bits,qa,qx,qy\n addi a1,a1,-128\n s32i a2,a1,32\n s32i a3,a1,36\n"
  " ee.vst.128.ip \\qx,a1,16\n ee.vst.128.ip \\qy,a1,-16\n .set at,0\n .rept 16/\\step\n tg_lane \\op,at,\\ld,\\st,\\bits\n"
  " .set at,at+\\step\n .endr\n l32i a2,a1,32\n l32i a3,a1,36\n ee.vld.128.ip \\qa,a1,0\n addi a1,a1,64\n addi a1,a1,64\n .endm\n"
  ".macro ee.vadds.s8 qa,qx,qy\n tg_sat add,1,l8ui,s8i,7,\\qa,\\qx,\\qy\n .endm\n"
  ".macro ee.vsubs.s8 qa,qx,qy\n tg_sat sub,1,l8ui,s8i,7,\\qa,\\qx,\\qy\n .endm\n"
  ".macro ee.vadds.s16 qa,qx,qy\n tg_sat add,2,l16ui,s16i,15,\\qa,\\qx,\\qy\n .endm\n"
  ".macro ee.vsubs.s16 qa,qx,qy\n tg_sat sub,2,l16ui,s16i,15,\\qa,\\qx,\\qy\n .endm\n"
  ".macro tg_lane32 op,at\n l32i a2,a1,\\at\n l32i a3,a1,\\at+16\n \\op a4,a2,a3\n .ifc \\op,sub\n neg a3,a3\n addi a3,a3,-1\n .endif\n"
  " xor a3,a3,a4\n xor a5,a4,a2\n and a5,a5,a3\n movi a3,-1\n srli a3,a3,1\n srai a2,a2,31\n xor a2,a2,a3\n movltz a4,a2,a5\n"
  " s32i a4,a1,\\at\n .endm\n"
  ".macro tg_sat32 op,qa,qx,qy\n addi a1,a1,-128\n s32i a2,a1,32\n s32i a3,a1,36\n s32i a4,a1,40\n s32i a5,a1,44\n"
  " ee.vst.128.ip \\qx,a1,16\n ee.vst.128.ip \\qy,a1,-16\n .set at,0\n .rept 4\n tg_lane32 \\op,at\n .set at,at+4\n .endr\n"
  " l32i a2,a1,32\n l32i a3,a1,36\n l32i a4,a1,40\n l32i a5,a1,44\n ee.vld.128.ip \\qa,a1,0\n addi a1,a1,64\n addi a1,a1,64\n .endm\n"
  ".macro ee.vadds.s32 qa,qx,qy\n tg_sat32 add,\\qa,\\qx,\\qy\n .endm\n"
  ".macro ee.vsubs.s32 qa,qx,qy\n tg_sat32 sub,\\qa,\\qx,\\qy\n .endm\n"
  ".macro tg_sat_ld op,qu,as,qa,qx,qy\n \\op \\qa,\\qx,\\qy\n ee.vld.128.ip \\qu,\\as,16\n .endm\n"
  ".macro ee.vadds.s8.ld.incp qu,as,qa,qx,qy\n tg_sat_ld ee.vadds.s8,\\qu,\\as,\\qa,\\qx,\\qy\n .endm\n"
  ".macro ee.vadds.s16.ld.incp qu,as,qa,qx,qy\n tg_sat_ld ee.vadds.s16,\\qu,\\as,\\qa,\\qx,\\qy\n .endm\n"
  ".macro ee.vsubs.s8.ld.incp qu,as,qa,qx,qy\n tg_sat_ld ee.vsubs.s8,\\qu,\\as,\\qa,\\qx,\\qy\n .endm\n"
  ".macro ee.vsubs.s16.ld.incp qu,as,qa,qx,qy\n tg_sat_ld ee.vsubs.s16,\\qu,\\as,\\qa,\\qx,\\qy\n .endm\n"
  ".macro ee.vadds.s32.ld.incp qu,as,qa,qx,qy\n tg_sat_ld ee.vadds.s32,\\qu,\\as,\\qa,\\qx,\\qy\n .endm\n"
  ".macro ee.vsubs.s32.ld.incp qu,as,qa,qx,qy\n tg_sat_ld ee.vsubs.s32,\\qu,\\as,\\qa,\\qx,\\qy\n .endm");
"""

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
  # the limit is one for a chip. An emulator that shares a slow machine with others needs more for the same kernel
  sock.settimeout(4 * Compiled.wait_timeout_ms / 1000)
  err = tempfile.TemporaryFile()  # not a pipe: nobody reads it while QEMU runs, and QEMU waits when a pipe is full
  with uart:
    # the second core would take exceptions in its empty ROM without an end: a whole CPU of the host, and its instructions would be counted for the
    # first one. It starts at the first address of iram and sleeps
    proc = subprocess.Popen([exe, "-M", "esp32s3", "-m", f"{PSRAM_MB}M", "-display", "none", "-monitor", "none", "-semihosting",
                             "-serial", "none", "-kernel", firmware(), "-device", "loader,addr=0x40378000,cpu-num=1"],
                            stdin=uart.fileno(), stdout=uart.fileno(), stderr=err)
  atexit.register(proc.kill)
  def recv(n:int) -> bytes:
    with contextlib.suppress(ConnectionError):
      if (ret:=sock.recv(n)): return ret
    code = proc.wait()
    err.seek(0)
    raise RuntimeError(f"QEMU ended with code {code} (81: break, 82: exception, 83: double exception, 84: see QEMU_FIXES) {err.read().decode()}")
  def send(data:bytes):
    with contextlib.suppress(ConnectionError): sock.sendall(data)  # it has ended: recv says why
  def close():
    sock.close()
    proc.kill()
    proc.wait()
    err.close()
    atexit.unregister(proc.kill)
  return recv, send, close

class QEMUCompiler(ESP32S3Compiler):
  def compile_cached(self, src:str) -> bytes: return super().compile_cached(QEMU_FIXES + src)

class MockRenderer(Renderer):
  def __init__(self, target:Target):
    super().__init__(target)
    # a process with DEV=MOCK can compile for the board too. The results of BEAM are not the same for both, the suffix is in the key of its cache
    if target.interface == "MOCK": self.compiler, self.suffix = QEMUCompiler(), f"MOCK_{self.suffix}"

class MOCKIface(RPCIface):
  def __init__(self, dev:ESP32S3Device|None=None, device_id:int=0): super().__init__(*start_qemu())

# every renderer of the device keeps its name: DEV selects it as on the board, and the processes that compile find the class here
MOCKS = {r.__name__: type(r.__name__, (MockRenderer, r), {"__module__": __name__}) for r in ESP32S3Device.renderers}
globals().update(MOCKS)
ESP32S3Device.ifaces, ESP32S3Device.renderers = [*ESP32S3Device.ifaces, MOCKIface], [*MOCKS.values()]
