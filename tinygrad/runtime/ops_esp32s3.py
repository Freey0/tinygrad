import contextlib, functools, os, pathlib, select, shutil, socket, struct, subprocess, tempfile, threading, zlib
from typing import Callable
from tinygrad.device import Allocator, BufferSpec, BufferStorage, Compiled, Program
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import DEV, getenv, round_up, unwrap
from tinygrad.renderer import CompileError, Compiler, TinyELF
from tinygrad.renderer.esp32s3 import ESP32S3Renderer
from tinygrad.runtime.autogen import libc
from tinygrad.runtime.support.elf import elf_loader
from tinygrad.runtime.support.memory import TLSFAllocator

RPC_HDR = struct.Struct("<2sBBHI")
CMD_PING, CMD_ALLOC, CMD_FREE, CMD_WRITE, CMD_READ, CMD_EXEC, CMD_RESET = range(1, 8)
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

def _open_serial(port:str, baud:int, timeout:float=10.0):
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

def _open_tcp(addr:str, timeout:float=10.0):
  host, port = addr.rsplit(":", 1)
  sock = socket.create_connection((host, int(port)), timeout=timeout)
  sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
  return sock.recv, sock.sendall, sock.close

class ESP32S3RPCClient:
  def __init__(self, r:Callable[[int], bytes], w:Callable[[bytes], None], close:Callable[[], None]=lambda: None):
    self._r, self._w, self.close = r, w, close
    self._seq, self._lock = 0, threading.Lock()

  def call(self, cmd:int, payload:bytes=b"") -> bytes:
    with self._lock:
      seq, self._seq = self._seq, (self._seq + 1) & 0xFFFF
      self._w(rpc_pack(cmd, payload, 0, seq))
      rcmd, rflags, rseq, rpayload = rpc_read(self._r)
      if (rcmd, rseq) != (cmd, seq): raise RuntimeError(f"ESP32S3 RPC framing mismatch: cmd={rcmd}/{cmd} seq={rseq}/{seq}")
      if rflags: raise RuntimeError(f"ESP32S3 RPC error {rflags} on cmd 0x{cmd:02x}: {rpayload.decode('utf-8', 'replace')}")
      return rpayload

  def ping(self) -> tuple[int, ...]: return struct.unpack("<6I", self.call(CMD_PING))
  def reset(self) -> None: self.call(CMD_RESET)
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

def _run(cmd:list[str], src:str|None=None) -> bytes:
  p = subprocess.run(cmd, input=None if src is None else src.encode(), capture_output=True)
  if p.returncode: raise CompileError(f"ESP32S3 {pathlib.Path(cmd[0]).name} failed:\n{p.stderr.decode()}")
  return pathlib.Path(cmd[-1]).read_bytes()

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
  def __init__(self): super().__init__("compile_esp32s3_elf")

  def compile(self, src:str) -> bytes:
    if (cc:=_xtensa_gcc()) is None: raise CompileError("xtensa-esp32s3-elf-gcc not found")
    with tempfile.TemporaryDirectory() as td:
      pathlib.Path(f"{td}/k.ld").write_text("ENTRY(__tiny_entry)\nSECTIONS { " + " ".join(
        f"{n} 0 : {{ {inputs} }}" for n, inputs in _SECTIONS.items()) +
        " /DISCARD/ : { *(.comment) *(.xtensa.info) *(.xt.*) } }\n")
      # without the limit of growth for the whole file, or in a large model the inner loops call the helpers
      return _run([cc, "-x", "c", "-O2", "--param=inline-unit-growth=1000", "-ffreestanding", "-nostdlib", "-mlongcalls", "-DTINYGRAD_ESP32S3_ENTRY",
                   f"-T{td}/k.ld", "-Wl,--gc-sections,--emit-relocs,--no-check-sections", "-", "-x", "none", "-lgcc", "-lc",
                   "-o", f"{td}/k.elf"], src)

class ESP32S3RPCAllocator(Allocator['ESP32S3Device']):
  def _alloc(self, sz:int, options:BufferSpec):
    return BufferStorage(unwrap(self.dev.rpc).alloc(sz, self.dev.psram or bool(self.dev.sram_max and sz > self.dev.sram_max)))
  def _free(self, s:BufferStorage, options:BufferSpec):
    if self.dev.rpc is not None: self.dev.rpc.free(s.buf)
  def _copyin(self, dest:int, src:memoryview): unwrap(self.dev.rpc).write(dest, src)
  def _copyout(self, dest:memoryview, src:int): dest.cast("B")[:] = unwrap(self.dev.rpc).read(src, dest.nbytes)
  def _offset(self, buf:int, size:int, offset:int): return buf + offset

class ESP32S3RPCProgram(Program['ESP32S3Device']):
  def __init__(self, dev:'ESP32S3Device', obj:TinyELF, links:dict[str, Program['ESP32S3Device']]):
    self.dev, self.signature, self.lib, self.entry = dev, obj.signature, obj.lib, 0
    self.sizes = {**dict.fromkeys(_SECTIONS, 0), **{s.name: s.header.sh_size for s in elf_loader(obj.lib, link_syms={"": 1})[1]}}

  def _load(self):
    dev, rpc, sz = self.dev, unwrap(self.dev.rpc), self.sizes
    # flash is the only place for constants that are to stay there
    flash = bool(sz[".flash"] or sz[".text"] > CODE_BYTES or getenv("ESP32S3_FLASH", 0))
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
      if sz[".psram"] or sz[".arena"]: bufs.append(psram:=rpc.alloc(arena_off + sz[".arena"], psram=True))
      bufs.append(data:=rpc.alloc(sz[".data"], psram=flash and dev.psram))
      self.entry, secs = xtensa_relocate(self.lib, {".text": at + text_off + to_code, ".flash": at, ".data": data, ".psram": psram,
                                                    ".arena": psram + arena_off})
      if sz[".psram"]: rpc.write(psram, secs[".psram"])
      rpc.write(data, secs[".data"])
      rpc.write(at, secs.get(".flash", b"").ljust(text_off, b"\0") + secs[".text"])
    except BaseException:
      with contextlib.suppress(Exception): dev.unload(self)
      raise

  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), wait:bool=False, **kw) -> float|None:
    if (entry:=self.dev.loaded.pop(self, None)) is None: self._load()
    else: self.dev.loaded[self] = entry
    kargs = [struct.unpack("<I", struct.pack(f"<{unwrap(dt.fmt)}", x).ljust(4, b"\0")[:4])[0] if a is AddrSpace.ALU else x
             for x, (_, a, dt, _) in zip(args, self.signature)]
    us = struct.unpack("<Q", unwrap(self.dev.rpc).call(CMD_EXEC, struct.pack(f"<2I{len(kargs)}I", self.entry, global_size[0], *kargs)))[0]
    return us / 1e6 if wait else None

class SERIALIface:
  count = 1
  def __init__(self, dev:'ESP32S3Device', device_id:int):
    port, addr = os.environ.get("ESP32S3_PORT", ""), os.environ.get("ESP32S3_ADDR", "")
    if not (port or addr): raise RuntimeError("ESP32S3 requires DEV=MOCK+ESP32S3 (QEMU) or ESP32S3_PORT=/dev/... / ESP32S3_ADDR=host:port")
    if not port: self.transport = _open_tcp(addr)
    else:
      from tinygrad.runtime.support.system import System  # not at the top: there is no fcntl on Windows
      with contextlib.ExitStack() as stack:
        stack.callback(os.close, System.flock_acquire(lock_name(port)))
        read, write, close = _open_serial(port, 921600)
        stack.callback(close)
        self.transport = read, write, stack.pop_all().close  # the lock is kept until the port is closed

class TCPIface:
  count = 1
  def __init__(self, dev:'ESP32S3Device', device_id:int):
    if not (addr:=os.environ.get("ESP32S3_ADDR", "")): raise RuntimeError("set ESP32S3_ADDR=host:port")
    self.transport = _open_tcp(addr)

class MOCKIface:
  count = 1
  def __init__(self, dev:'ESP32S3Device', device_id:int):
    from test.mockgpu.esp32s3.qemu import start_qemu
    self.transport = start_qemu()

class ESP32S3Device(Compiled):
  ifaces = [SERIALIface, TCPIface, MOCKIface]
  renderers = [ESP32S3Renderer]
  def __init__(self, device:str=""):
    self.iface = self._select_iface(device)
    self.rpc: ESP32S3RPCClient|None = ESP32S3RPCClient(*self.iface.transport)
    try:
      self.rpc.reset()
      version, _, _, flash, flash_size, _ = self.rpc.ping()
      if version != RPC_VERSION: raise RuntimeError(f"the board has firmware {version}, not {RPC_VERSION}: flash extra/esp32s3/rpc_firmware again")
      # a block of 64 KB of the internal memory can be read by one bus at a time: the code has one for itself, or it waits for the data
      self.sram = TLSFAllocator(CODE_BYTES, self.rpc.alloc(CODE_BYTES, align=CODE_BYTES))
      self.flash = TLSFAllocator(flash_size, flash, block_size=FLASH_BLOCK)
    except BaseException:
      self.rpc.close()
      self.rpc = None
      raise
    self.loaded: dict[ESP32S3RPCProgram, tuple[TLSFAllocator, int, list[int]]] = {}  # the memory of the code, its address, buffers for the data
    self.psram, self.sram_max = bool(getenv("ESP32S3_PSRAM", 0)), getenv("ESP32S3_SRAM_MAX", 0)
    t = DEV.target("ESP32S3")
    cores = max(1, min(2, t.get("cores", getenv("ESP32S3_CORES", 2))))
    super().__init__(device, ESP32S3RPCAllocator(self), ESP32S3RPCProgram, arch="xtensa-lx7-pie" if cores == 2 else f"xtensa-lx7-pie,{cores}c")

  def unload(self, prg:ESP32S3RPCProgram):
    code, at, bufs = self.loaded.pop(prg)
    code.free(at)
    for addr in bufs: unwrap(self.rpc).free(addr)

  def synchronize(self, timeout:int|None=None): pass

  def finalize(self):
    super().finalize()
    if self.rpc is None: return
    rpc, self.rpc = self.rpc, None
    with contextlib.suppress(Exception): rpc.reset()
    rpc.close()
