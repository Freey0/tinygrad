from __future__ import annotations
import contextlib, functools, os, pathlib, select, shutil, socket, struct, tempfile, threading, zlib
from typing import Callable
from tinygrad.device import Allocator, BufferSpec, BufferStorage, Compiled, Program
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import DEV, cpu_objdump, cpu_profile, round_up, suppress_finalizing, system, unwrap
from tinygrad.renderer import CompileError, Compiler, TinyELF
from tinygrad.renderer.esp32s3 import ESP32S3Renderer
from tinygrad.runtime.autogen import libc
from tinygrad.runtime.support.elf import elf_loader
from tinygrad.runtime.support.memory import TLSFAllocator

RPC_HDR = struct.Struct("<2sBBHI")
CMD_PING, CMD_ALLOC, CMD_FREE, CMD_WRITE, CMD_READ, CMD_EXEC, CMD_RESET, CMD_TELEMETRY = range(1, 9)
RPC_VERSION = 2
# a program runs from 64 KB of the internal memory, or from flash: that is slower, but large. Both have a second address for instructions, so far away
CODE_BYTES, FLASH_BLOCK = 65536, 65536
SRAM_TO_CODE, FLASH_TO_CODE = 0x6F0000, 0x42000000 - 0x3C000000

def rpc_pack(cmd:int, payload:bytes=b"", flags:int=0, seq:int=0) -> bytes:
  body = RPC_HDR.pack(b"TG", cmd, flags, seq & 0xFFFF, len(payload)) + payload
  return body + struct.pack("<I", zlib.crc32(body))

def rpc_read(read_fn:Callable[[int], bytes]) -> tuple[int, int, int, bytes]:
  def rd(n:int) -> bytes:
    buf = b""
    while len(buf) < n:
      chunk = read_fn(n - len(buf))
      if not chunk: raise TimeoutError(f"ESP32S3 RPC short read ({len(buf)}/{n})")
      buf += chunk
    return buf
  sync = b""
  while sync != b"TG": sync = (sync + rd(1))[-2:]
  hdr = sync + rd(RPC_HDR.size - 2)
  _, cmd, flags, seq, length = RPC_HDR.unpack(hdr)
  payload = rd(length)
  if zlib.crc32(hdr + payload) != struct.unpack("<I", rd(4))[0]: raise RuntimeError("ESP32S3 RPC CRC mismatch")
  return cmd, flags, seq, payload

# macOS has two names for one port: cu.usbmodem101 and tty.usbmodem101
def lock_name(port:str) -> str: return f"esp32s3_{pathlib.Path(port).name.split('.')[-1]}.lock"

def _open_serial(port:str, baud:int, timeout:float=Compiled.wait_timeout_ms/1000):
  import termios as T
  fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
  try:
    attrs = T.tcgetattr(fd)
    attrs[0] = attrs[1] = attrs[3] = 0
    attrs[2] = (attrs[2] & ~(T.CSIZE | T.PARENB | T.CSTOPB)) | T.CS8 | T.CREAD | T.CLOCAL
    attrs[6][T.VMIN], attrs[6][T.VTIME] = 0, 0
    if (bc:=getattr(T, f"B{baud}", None)) is not None: attrs[4] = attrs[5] = bc
    T.tcsetattr(fd, T.TCSANOW, attrs)
    T.tcflush(fd, T.TCIOFLUSH)
  except BaseException:
    os.close(fd)
    raise
  def read(n:int) -> bytes: return os.read(fd, n) if select.select([fd], [], [], timeout)[0] else b""
  def write(data:bytes):
    mv = memoryview(data)
    while mv:
      if not select.select([], [fd], [], timeout)[1]: raise TimeoutError("ESP32S3 serial write timeout")
      mv = mv[os.write(fd, mv):]
  return read, write, lambda: os.close(fd)

def _open_tcp(addr:str, timeout:float=Compiled.wait_timeout_ms/1000):
  host, port = addr.rsplit(":", 1)
  sock = socket.create_connection((host, int(port)), timeout=2)  # a host that is not there says nothing. A kernel can take longer to answer
  sock.settimeout(timeout)
  sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
  return sock.recv, sock.sendall, sock.close

class RPCIface:
  """extra/esp32s3/rpc_firmware at the other end of a connection"""
  count = 1
  def __init__(self, recv:Callable[[int], bytes], send:Callable[[bytes], None], close:Callable[[], None]):
    self._recv, self._send, self.device_fini = recv, send, close
    self._seq, self._lock = 0, threading.Lock()

  def call(self, cmd:int, payload:bytes=b"") -> bytes:
    with self._lock:
      seq, self._seq = self._seq, (self._seq + 1) & 0xFFFF
      self._send(rpc_pack(cmd, payload, 0, seq))
      rcmd = rseq = -1
      # a command that took longer than we wait, maybe one of an earlier program, is still answered: that is not for us
      while (rcmd, rseq) != (cmd, seq): rcmd, rflags, rseq, rpayload = rpc_read(self._recv)
      if rflags: raise RuntimeError(f"ESP32S3 RPC error {rflags} on cmd 0x{cmd:02x}: {rpayload.decode('utf-8', 'replace')}")
      return rpayload

  def ping(self) -> tuple[int, ...]: return struct.unpack("<6I", self.call(CMD_PING))
  def reset(self) -> None: self.call(CMD_RESET)
  # since the last time: bytes of the stack that were in use at most and that were left, the least that was free in the internal memory and in PSRAM.
  # After it, nothing is in the caches
  def telemetry(self) -> tuple[int, ...]: return struct.unpack("<4I", self.call(CMD_TELEMETRY))
  def alloc(self, sz:int, psram:bool=False, align:int=64) -> int:
    # PSRAM has a cache with lines of 64 bytes: a model whose tensors start in the middle of one is up to 7% slower
    return struct.unpack("<I", self.call(CMD_ALLOC, struct.pack("<3I", sz, align, psram)))[0]
  def free(self, addr:int) -> None: self.call(CMD_FREE, struct.pack("<I", addr))

  def write(self, addr:int, data:bytes|memoryview) -> None:
    mv = memoryview(data).cast("B")
    for p in range(0, len(mv), 4096): self.call(CMD_WRITE, struct.pack("<I", addr + p) + mv[p:p+4096].tobytes())

  def read(self, addr:int, sz:int) -> bytes:
    return b"".join(self.call(CMD_READ, struct.pack("<2I", addr + p, min(4096, sz - p))) for p in range(0, sz, 4096))

@functools.cache
def _xtensa_gcc() -> str|None:
  return shutil.which("xtensa-esp32s3-elf-gcc") or next((str(p) for p in sorted(
    pathlib.Path.home().glob(".espressif/tools/xtensa-esp-elf/*/xtensa-esp-elf/bin/xtensa-esp32s3-elf-gcc"), reverse=True)), None)

# the sections of a program. A kernel has .text, that is loaded to IRAM, and .data. A whole model (extra/esp32s3/export_esp32s3.py) says that its
# weights are in .flash or .psram, its buffers in .arena: PSRAM too, but there is nothing to write. elf_loader has no place for a section without
# content, so there is always a word in .data
_SECTIONS = {".text": "*(.literal*) *(.text.entry) *(.text*)", ".data": "*(.rodata*) *(.data*) *(.bss*) *(COMMON) LONG(0)",
             ".flash": "*(.flash)", ".psram": "*(.psram)", ".arena": "*(.arena)"}

def xtensa_relocate(elf:bytes, addrs:dict[str, int]) -> tuple[int, dict[str, bytes]]:
  """The address of the entry, and the sections as they are at addrs. The compiler links each section at 0"""
  assert all(a % 4 == 0 for a in addrs.values()), f"Xtensa sections must be 4-byte aligned: {addrs}"
  image, sections, relocs = elf_loader(elf, link_syms={"": 1})  # the linker leaves relocations without a symbol, they do nothing
  found, out = sorted((s.header.sh_addr, s.header.sh_size, s.name) for s in sections if s.name in addrs and s.header.sh_size), bytearray(image)
  for at, to, r_type, _ in relocs:
    if r_type not in (1, 64): continue  # R_XTENSA_32 and R_XTENSA_32_ABS. The others are inside of .text, the linker has done them
    name = next(n for start, _, n in reversed(found) if start <= to)
    out[at:at+4] = struct.pack("<I", (struct.unpack_from("<I", out, at)[0] + addrs[name]) & 0xFFFFFFFF)
  return addrs[".text"] + libc.Elf32_Ehdr.from_buffer_copy(elf).e_entry, {n: bytes(out[start:start+size]) for start, size, n in found}

class ESP32S3Compiler(Compiler):
  def __init__(self, only_c:bool=False):
    # only_c: the C of a kernel is its program, an export puts it into the file of a model. gcc only runs to show the machine code
    super().__init__(None if only_c else "compile_esp32s3_elf")
    self.only_c = only_c
  def compile(self, src:str) -> bytes: return src.encode() if self.only_c else self.link(src)
  def link(self, src:str, flags:str="") -> bytes:
    if (cc:=_xtensa_gcc()) is None: raise CompileError("xtensa-esp32s3-elf-gcc not found")
    with tempfile.TemporaryDirectory() as td:
      pathlib.Path(f"{td}/k.ld").write_text("ENTRY(__tiny_entry)\nSECTIONS { " + " ".join(
        f"{n} 0 : {{ {inputs} }}" for n, inputs in _SECTIONS.items()) +
        " /DISCARD/ : { *(.comment) *(.xtensa.info) *(.xt.*) } }\n")
      # without the limit of growth for the whole file, or in a large model the inner loops call the helpers
      cmd = (f"{cc} -x c -O2 --param=inline-unit-growth=1000 -ffreestanding -nostdlib -mlongcalls -T{td}/k.ld "
             f"-Wl,--gc-sections,--emit-relocs,--no-check-sections {flags} - -x none -lgcc -lc -o {td}/k.elf")
      try: system(cmd, input=src.encode())
      except RuntimeError as e:
        if "literal target out of range" not in str(e): raise
        # all literals are in front of the code, and an instruction reaches them only in the 256 KB before it: in larger code they are in between
        system(f"{cmd} -mauto-litpools", input=src.encode())
      return pathlib.Path(f"{td}/k.elf").read_bytes()

  def disassemble(self, lib:bytes):
    # nothing calls this kernel, gcc and the linker would leave it out
    if self.only_c: lib = self.link(lib.decode(), "-fkeep-static-functions -Wl,--no-gc-sections")
    cpu_objdump(lib, unwrap(_xtensa_gcc()).removesuffix("gcc") + "objdump")

class ESP32S3Allocator(Allocator['ESP32S3Device']):
  def _alloc(self, size:int, options:BufferSpec):
    return BufferStorage(self.dev.iface.alloc(size, psram=size > self.dev.sram_max))
  @suppress_finalizing
  def _free(self, storage:BufferStorage, options:BufferSpec): self.dev.iface.free(storage.buf)
  def _copyin(self, dest:int, src:memoryview):
    with cpu_profile(f"TINY -> {self.dev.device}", f"{self.dev.device}:COPY"): self.dev.iface.write(dest, src)
  def _copyout(self, dest:memoryview, src:int):
    with cpu_profile(f"{self.dev.device} -> TINY", f"{self.dev.device}:COPY"): dest.cast("B")[:] = self.dev.iface.read(src, dest.nbytes)
  def _offset(self, buf:int, size:int, offset:int): return buf + offset

class ESP32S3Program(Program['ESP32S3Device']):
  def __init__(self, dev:ESP32S3Device, obj:TinyELF, links:dict[str, ESP32S3Program]):
    self.dev, self.name, self.lib, self.profile_key, self.entry = dev, obj.name, obj.lib, obj.profile_key, 0
    self.packer = struct.Struct("<2I" + "".join(f"{unwrap(dt.fmt)}{4-dt.itemsize}x" if a is AddrSpace.ALU else "I" for _, a, dt, _ in obj.signature))
    self.sizes = {**dict.fromkeys(_SECTIONS, 0), **{s.name: s.header.sh_size for s in elf_loader(obj.lib, link_syms={"": 1})[1]}}

  def _load(self):
    dev, iface, sz = self.dev, self.dev.iface, self.sizes
    # flash is the only place for constants that are to stay there
    flash = bool(sz[".flash"] or sz[".text"] > CODE_BYTES or dev.flash_code)
    code, to_code = (dev.flash, FLASH_TO_CODE) if flash else (dev.sram, SRAM_TO_CODE)
    text_off = round_up(sz[".flash"], 64)  # what is in flash already is not written again: the constants stay where they are if only the code changes
    need, at = round_up(text_off + sz[".text"], code.block_size), None
    while at is None:
      try: at = code.alloc(need)
      except MemoryError:
        if (old:=next((p for p, x in dev.loaded.items() if x[0] is code), None)) is None:
          raise RuntimeError(f"ESP32S3 program of {need} B is too large for {code.size} B of {'flash' if flash else 'SRAM'}") from None
        dev.unload(old)
    dev.loaded[self] = (code, at, bufs:=list[int]())
    psram, arena_off = 0, round_up(sz[".psram"], 64)
    try:
      if sz[".psram"] or sz[".arena"]: bufs.append(psram:=iface.alloc(arena_off + sz[".arena"], psram=True))
      bufs.append(data:=iface.alloc(sz[".data"], psram=flash and sz[".data"] > dev.sram_max))
      self.entry, secs = xtensa_relocate(self.lib, {".text": at + text_off + to_code, ".flash": at, ".data": data, ".psram": psram,
                                                    ".arena": psram + arena_off})
      if sz[".psram"]: iface.write(psram, secs[".psram"])
      iface.write(data, secs[".data"])
      iface.write(at, secs.get(".flash", b"").ljust(text_off, b"\0") + secs[".text"])
    except BaseException:
      with contextlib.suppress(Exception): dev.unload(self)
      raise

  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), wait:bool=False, **kw) -> float|None:
    if (entry:=self.dev.loaded.pop(self, None)) is None: self._load()
    else: self.dev.loaded[self] = entry
    with cpu_profile(self.name, self.dev.device, profile_key=self.profile_key) as prof:
      us = struct.unpack("<Q", self.dev.iface.call(CMD_EXEC, self.packer.pack(self.entry, global_size[0], *args)))[0]
    prof.en = prof.st + us  # what the board measured, without the way there and back
    return us / 1e6 if wait else None

class SERIALIface(RPCIface):
  def __init__(self, dev:ESP32S3Device, device_id:int):
    from tinygrad.runtime.support.system import System  # not at the top: there is no fcntl on Windows
    port = DEV.target("ESP32S3").get("port")
    with contextlib.ExitStack() as stack:
      stack.callback(os.close, System.flock_acquire(lock_name(port)))
      recv, send, close = _open_serial(port, 921600)
      stack.callback(close)
      super().__init__(recv, send, stack.pop_all().close)  # the lock is kept until the port is closed

class TCPIface(RPCIface):
  def __init__(self, dev:ESP32S3Device, device_id:int):
    super().__init__(*_open_tcp(DEV.target("ESP32S3").get("addr")))

class ESP32S3Device(Compiled):
  ifaces = [SERIALIface, TCPIface]
  renderers = [ESP32S3Renderer]
  def __init__(self, device:str="", iface:RPCIface|None=None):
    # flash=1: every program runs from flash. sram_max: a larger buffer is in PSRAM, the chip has 512 KB of internal memory
    self.flash_code, self.sram_max = (t:=DEV.target("ESP32S3")).get("flash", 0), t.get("sram_max", 512 << 10)
    self.iface: RPCIface = iface or self._select_iface(device)
    try:
      self.iface.reset()
      version, _, _, flash, flash_size, _ = self.iface.ping()
      if version != RPC_VERSION: raise RuntimeError(f"the board has firmware {version}, not {RPC_VERSION}: flash extra/esp32s3/rpc_firmware again")
      # a block of 64 KB of the internal memory can be read by one bus at a time: the code has one for itself, or it waits for the data
      self.sram = TLSFAllocator(CODE_BYTES, self.iface.alloc(CODE_BYTES, align=CODE_BYTES))
      self.flash = TLSFAllocator(flash_size, flash, block_size=FLASH_BLOCK)
    except BaseException:
      self.iface.device_fini()
      raise
    self.loaded: dict[ESP32S3Program, tuple[TLSFAllocator, int, list[int]]] = {}  # the memory of the code, its address, buffers for the data
    super().__init__(device, ESP32S3Allocator(self), ESP32S3Program, arch="xtensa-lx7-pie")

  def unload(self, prg:ESP32S3Program):
    code, at, bufs = self.loaded.pop(prg)
    code.free(at)
    for addr in bufs: self.iface.free(addr)

  def synchronize(self, timeout:int|None=None): pass

if DEV.target("ESP32S3").interface == "MOCK": import test.mockgpu.esp32s3.qemu  # noqa: E402,F401  # pylint: disable=unused-import
