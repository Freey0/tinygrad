import contextlib, ctypes, functools, os, pathlib, select, shutil, socket, struct, subprocess, tempfile, threading, time, zlib
from typing import Callable, NamedTuple
from tinygrad.device import Allocator, BufferSpec, BufferStorage, Compiled, HostAllocator, Program
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import DEV, getenv, round_up, unwrap
from tinygrad.renderer import CompileError, Compiler, TinyELF
from tinygrad.renderer.esp32s3 import ESP32S3Renderer

RPC_HDR = struct.Struct("<2sBBHI")
CMD_PING, CMD_ALLOC, CMD_FREE, CMD_WRITE, CMD_READ, CMD_EXEC, CMD_RESET = range(1, 8)
CAP_DATA, CAP_EXEC, CAP_PSRAM = 0, 1, 2
ESP32S3Buf = NamedTuple("ESP32S3Buf", [("ref", int), ("addr", int), ("offset", int)])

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

def _open_serial(port:str, baud:int, timeout:float=10.0):
  import termios as T
  fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
  attrs = T.tcgetattr(fd)
  attrs[0] = attrs[1] = attrs[3] = 0
  attrs[2] = (attrs[2] & ~(T.CSIZE | T.PARENB | T.CSTOPB)) | T.CS8 | T.CREAD | T.CLOCAL
  attrs[6][T.VMIN], attrs[6][T.VTIME] = 0, 0
  if (bc:=getattr(T, f"B{baud}", None)) is not None: attrs[4] = attrs[5] = bc
  T.tcsetattr(fd, T.TCSANOW, attrs)
  T.tcflush(fd, T.TCIOFLUSH)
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
  def alloc(self, sz:int, caps:int=CAP_DATA) -> tuple[int, int]: return struct.unpack("<2I", self.call(CMD_ALLOC, struct.pack("<2I", sz, caps)))
  def free(self, bid:int) -> None: self.call(CMD_FREE, struct.pack("<I", bid))

  def write(self, bid:int, off:int, data:bytes|memoryview) -> None:
    mv = memoryview(data).cast("B")
    for p in range(0, len(mv), 4096): self.call(CMD_WRITE, struct.pack("<2I", bid, off + p) + mv[p:p+4096].tobytes())

  def read(self, bid:int, off:int, sz:int) -> bytes:
    return b"".join(self.call(CMD_READ, struct.pack("<3I", bid, off + p, min(4096, sz - p))) for p in range(0, sz, 4096))

@functools.cache
def _xtensa_gcc() -> str|None:
  return shutil.which("xtensa-esp32s3-elf-gcc") or next((str(p) for p in sorted(
    pathlib.Path.home().glob(".espressif/tools/xtensa-esp-elf/*/xtensa-esp-elf/bin/xtensa-esp32s3-elf-gcc"), reverse=True)), None)

def _run(cmd:list[str], src:str|None=None) -> bytes:
  p = subprocess.run(cmd, input=None if src is None else src.encode(), capture_output=True)
  if p.returncode: raise CompileError(f"ESP32S3 {pathlib.Path(cmd[0]).name} failed:\n{p.stderr.decode()}")
  return pathlib.Path(cmd[-1]).read_bytes()

@functools.lru_cache(maxsize=64)
def _xtensa_flat(obj:bytes, addr:int) -> tuple[bytes, int]:
  gcc = unwrap(_xtensa_gcc())
  with tempfile.TemporaryDirectory() as td:
    pathlib.Path(f"{td}/k.o").write_bytes(obj)
    pathlib.Path(f"{td}/k.ld").write_text(f"ENTRY(__tiny_entry)\nSECTIONS {{ . = 0x{addr:08x}; .text : {{ *(.literal*) *(.text.entry) *(.text*) "
                                          "*(.rodata*) } /DISCARD/ : { *(.comment) *(.xtensa.info) *(.xt.*) } }\n")
    elf = _run([gcc, "-nostdlib", f"-T{td}/k.ld", "-Wl,--gc-sections", f"{td}/k.o", "-lgcc", "-o", f"{td}/k.elf"])
    entry_off = struct.unpack_from("<I", elf, 24)[0] - addr
    return _run([gcc.rsplit("gcc", 1)[0] + "objcopy", "-O", "binary", f"{td}/k.elf", f"{td}/k.bin"]), entry_off

class ESP32S3Compiler(Compiler):
  def __init__(self, board:bool):
    self.board = board
    super().__init__(f"compile_esp32s3_{'xtensa' if board else 'host'}")

  def compile(self, src:str) -> bytes:
    cc = _xtensa_gcc() if self.board else next(filter(None, map(shutil.which, ("clang", "cc", "gcc"))), None)
    if cc is None: raise CompileError("xtensa-esp32s3-elf-gcc not found" if self.board else "no host C compiler")
    flags = ("-c -ffreestanding -nostdlib -mlongcalls -DTINYGRAD_ESP32S3_ENTRY" if self.board else "-fPIC -shared -Wall -Wno-unused-variable").split()
    with tempfile.TemporaryDirectory() as td: return _run([cc, "-x", "c", "-O2", *flags, "-", "-o", f"{td}/k.{'o' if self.board else 'so'}"], src)

class ESP32S3SimProgram(Program['ESP32S3Device']):
  def __init__(self, dev:'ESP32S3Device', obj:TinyELF, links:dict[str, Program['ESP32S3Device']]):
    with tempfile.NamedTemporaryFile(suffix=".so") as f:
      pathlib.Path(f.name).write_bytes(obj.lib)
      self.fxn = getattr(ctypes.CDLL(f.name), obj.name)
    ct = {t._type_: t for t in getattr(ctypes, "_SimpleCData").__subclasses__()}
    self.fxn.argtypes = [ct[unwrap(dt.fmt)] if a is AddrSpace.ALU else ctypes.c_void_p for _, a, dt, _ in obj.signature]

  def __call__(self, *args, wait:bool=False, **kw) -> float|None:
    if not wait:
      self.fxn(*args)
      return None
    st = time.perf_counter()
    self.fxn(*args)
    return time.perf_counter() - st

class ESP32S3RPCAllocator(Allocator['ESP32S3Device']):
  def _alloc(self, sz:int, options:BufferSpec):
    caps = CAP_PSRAM if self.dev.data_caps == CAP_PSRAM or (self.dev.sram_max and sz > self.dev.sram_max) else self.dev.data_caps
    return BufferStorage(ESP32S3Buf(*unwrap(self.dev.rpc).alloc(max(round_up(sz, 16), 16), caps), 0))
  def _free(self, s:BufferStorage, options:BufferSpec):
    if self.dev.rpc is not None: self.dev.rpc.free(s.buf.ref)
  def _copyin(self, dest:ESP32S3Buf, src:memoryview): unwrap(self.dev.rpc).write(dest.ref, dest.offset, src)
  def _copyout(self, dest:memoryview, src:ESP32S3Buf): dest.cast("B")[:] = unwrap(self.dev.rpc).read(src.ref, src.offset, dest.nbytes)
  def _offset(self, buf:ESP32S3Buf, size:int, offset:int): return buf._replace(addr=buf.addr + offset, offset=buf.offset + offset)

class ESP32S3RPCProgram(Program['ESP32S3Device']):
  def __init__(self, dev:'ESP32S3Device', obj:TinyELF, links:dict[str, Program['ESP32S3Device']]):
    self.dev, self.signature, self.lib = dev, obj.signature, obj.lib

  def _load(self):
    rpc, loaded, probe = unwrap(self.dev.rpc), self.dev.loaded, self.dev.exec_addr
    try:
      blob, self.entry_off = _xtensa_flat(self.lib, probe)
      while True:
        try: self.code_id, self.dev.exec_addr = rpc.alloc(round_up(len(blob) + 256, 16), CAP_EXEC)
        except RuntimeError:
          # the code memory is full: the program that ran the longest ago leaves it, and is loaded again when it runs
          if not loaded: raise
          rpc.free(loaded.pop(next(iter(loaded))))
        else: break
      if self.dev.exec_addr != probe: blob, self.entry_off = _xtensa_flat(self.lib, self.dev.exec_addr)
      rpc.write(self.code_id, 0, blob)
    except CompileError as e: raise RuntimeError(str(e)) from e

  def __call__(self, *args, wait:bool=False, **kw) -> float|None:
    if self.dev.loaded.pop(self, None) is None: self._load()
    self.dev.loaded[self] = self.code_id
    kargs = [struct.unpack("<I", struct.pack(f"<{unwrap(dt.fmt)}", x).ljust(4, b"\0")[:4])[0] if a is AddrSpace.ALU else x.addr
             for x, (_, a, dt, _) in zip(args, self.signature)]
    resp = unwrap(self.dev.rpc).call(CMD_EXEC, struct.pack(f"<4I{len(kargs)}I", self.code_id, self.entry_off, len(kargs), 0, *kargs))
    st, us = struct.unpack("<iQ", resp)
    if st != 0: raise RuntimeError(f"ESP32S3 kernel exec failed: {st}")
    return (us / 1e6) if wait else None

class ESP32S3Device(Compiled):
  renderers = [ESP32S3Renderer]
  def __init__(self, device:str=""):
    self.rpc: ESP32S3RPCClient|None = None
    if DEV.target("ESP32S3").interface:
      port, addr = os.environ.get("ESP32S3_PORT", ""), os.environ.get("ESP32S3_ADDR", "")
      if not (port or addr): raise RuntimeError("SERIAL+ESP32S3 requires ESP32S3_PORT=/dev/... or ESP32S3_ADDR=host:port")
      self.rpc = ESP32S3RPCClient(*(_open_tcp(addr) if addr else _open_serial(port, 921600)))
      self.rpc.ping()
      self.rpc.reset()
      self.exec_addr, self.loaded = 0x40380000, dict[ESP32S3RPCProgram, int]()
      self.data_caps = CAP_PSRAM if getenv("ESP32S3_PSRAM", 0) else CAP_DATA
      self.sram_max = getenv("ESP32S3_SRAM_MAX", 0)
    super().__init__(device, ESP32S3RPCAllocator(self) if self.rpc else HostAllocator(self),
                     ESP32S3RPCProgram if self.rpc else ESP32S3SimProgram, arch="xtensa-lx7-pie")

  def synchronize(self, timeout:int|None=None): pass

  def finalize(self):
    super().finalize()
    if self.rpc is None: return
    rpc, self.rpc = self.rpc, None
    with contextlib.suppress(Exception): rpc.reset()
    rpc.close()

if DEV.target("ESP32S3").interface == "MOCK": import test.mockgpu.esp32s3.qemu  # noqa: F401  # pylint: disable=unused-import
