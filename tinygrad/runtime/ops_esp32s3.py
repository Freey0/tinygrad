from __future__ import annotations
import contextlib, ctypes, functools, os, pathlib, select, shutil, socket, struct, subprocess, tempfile, threading, time, zlib
from typing import Any, Callable, NamedTuple
from tinygrad.device import Allocator, BufferSpec, BufferStorage, Compiled, HostAllocator, Program
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import DEBUG, DEV, Target, getenv, round_up, unwrap
from tinygrad.renderer import CompileError, Compiler, TinyELF
from tinygrad.renderer.cstyle import ESP32S3Renderer

# RPC frame (extra/esp32s3/rpc_firmware): 'TG' | cmd(u8) | flags(u8, nonzero is an error) | seq(u16) | len(u32) | payload | crc32(u32), LE
RPC_HDR, RPC_CHUNK = struct.Struct("<2sBBHI"), 4096
CMD_PING, CMD_ALLOC, CMD_FREE, CMD_WRITE, CMD_READ, CMD_EXEC, CMD_RESET = range(1, 8)
CAP_DATA, CAP_EXEC, CAP_PSRAM, ARCH_ESP32S3, ARCH_HOST_MOCK = 0, 1, 2, 1, 0xFF
FMT_TO_CT: dict[str, Any] = {"?": ctypes.c_bool, "b": ctypes.c_int8, "B": ctypes.c_uint8, "h": ctypes.c_int16,
                             "H": ctypes.c_uint16, "i": ctypes.c_int32, "I": ctypes.c_uint32, "f": ctypes.c_float}

def rpc_pack(cmd:int, payload:bytes=b"", flags:int=0, seq:int=0) -> bytes:
  body = RPC_HDR.pack(b"TG", cmd, flags, seq & 0xFFFF, len(payload)) + payload
  return body + struct.pack("<I", zlib.crc32(body))

def rpc_read(read_fn:Callable[[int], bytes]) -> tuple[int, int, int, bytes]:
  def read(n:int) -> bytes:
    buf = b""
    while len(buf) < n:
      if not (c:=read_fn(n - len(buf))): raise TimeoutError(f"ESP32S3 RPC short read ({len(buf)}/{n})")
      buf += c
    return buf
  sync = b""
  while sync != b"TG": sync = (sync + read(1))[-2:]  # skips the boot log and line noise before a frame
  _, cmd, flags, seq, length = RPC_HDR.unpack(hdr:=sync + read(RPC_HDR.size - 2))
  payload = read(length)
  if (exp:=struct.unpack("<I", read(4))[0]) != (got:=zlib.crc32(hdr + payload)):
    raise RuntimeError(f"ESP32S3 RPC CRC mismatch: expected 0x{exp:08x}, got 0x{got:08x}")
  return cmd, flags, seq, payload

def _open_serial(port:str, baud:int, timeout:float=10.0) -> tuple[Callable[[int], bytes], Callable[[bytes], None], Callable[[], None]]:
  import termios
  fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
  a = termios.tcgetattr(fd)  # raw 8N1
  a[0] = a[1] = a[3] = a[6][termios.VMIN] = a[6][termios.VTIME] = 0
  a[2] = (a[2] & ~(termios.CSIZE | termios.PARENB | termios.CSTOPB)) | termios.CS8 | termios.CREAD | termios.CLOCAL
  if (bc:=getattr(termios, f"B{baud}", None)) is not None: a[4] = a[5] = bc
  termios.tcsetattr(fd, termios.TCSANOW, a)
  termios.tcflush(fd, termios.TCIOFLUSH)
  def write(d:bytes):
    mv = memoryview(d)
    while mv:
      if not select.select([], [fd], [], timeout)[1]: raise TimeoutError("ESP32S3 serial write timeout")
      mv = mv[os.write(fd, mv):]
  return (lambda n: os.read(fd, n) if select.select([fd], [], [], timeout)[0] else b""), write, (lambda: os.close(fd))

def _open_tcp(addr:str, timeout:float=10.0) -> tuple[Callable[[int], bytes], Callable[[bytes], None], Callable[[], None]]:
  host, port = addr.rsplit(":", 1)
  sock = socket.create_connection((host, int(port)), timeout=timeout)
  sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
  return sock.recv, sock.sendall, sock.close

class ESP32S3RPCClient:
  def __init__(self, read_fn:Callable[[int], bytes], write_fn:Callable[[bytes], None], close_fn:Callable[[], None]=lambda: None):
    self._read, self._write, self.close, self._seq, self._lock = read_fn, write_fn, close_fn, 0, threading.Lock()
  def call(self, cmd:int, payload:bytes=b"") -> bytes:
    with self._lock:
      seq, self._seq = self._seq, (self._seq + 1) & 0xFFFF
      self._write(rpc_pack(cmd, payload, 0, seq))
      rcmd, rflags, rseq, rpayload = rpc_read(self._read)
      if (rcmd, rseq) != (cmd, seq): raise RuntimeError(f"ESP32S3 RPC framing mismatch: cmd={rcmd}/{cmd} seq={rseq}/{seq}")
      if rflags: raise RuntimeError(f"ESP32S3 RPC error {rflags} on cmd 0x{cmd:02x}: {rpayload.decode('utf-8', 'replace')}")
      return rpayload
  # ping: (version, free SRAM, free PSRAM, IRAM pool, arch, MHz)
  def ping(self) -> tuple[int, ...]: return struct.unpack("<IIIIII", self.call(CMD_PING))
  def reset(self) -> None: self.call(CMD_RESET)
  def alloc(self, size:int, caps:int=CAP_DATA) -> tuple[int, int]: return struct.unpack("<II", self.call(CMD_ALLOC, struct.pack("<II", size, caps)))
  def free(self, bid:int) -> None: self.call(CMD_FREE, struct.pack("<I", bid))
  def write(self, bid:int, offset:int, data:bytes|memoryview) -> None:
    mv = memoryview(data).cast("B")
    for p in range(0, len(mv), RPC_CHUNK): self.call(CMD_WRITE, struct.pack("<II", bid, offset + p) + mv[p:p+RPC_CHUNK].tobytes())
  def read(self, bid:int, offset:int, size:int) -> bytes:
    return b"".join(self.call(CMD_READ, struct.pack("<III", bid, offset + p, min(RPC_CHUNK, size - p))) for p in range(0, size, RPC_CHUNK))
  def exec_kernel(self, code_id:int, args:list[int], buf_mask:int) -> float:
    st, us = struct.unpack("<iQ", self.call(CMD_EXEC, struct.pack(f"<IIII{len(args)}I", code_id, 0, len(args), buf_mask, *args)))
    if st != 0: raise RuntimeError(f"ESP32S3 kernel exec failed: {st}")
    return us / 1e6

# ***** Compilers *****

def _find_cc(env_var:str, *names:str) -> str|None:  # also finds ESP-IDF's newest Xtensa toolchain
  esp = [str(p) for n in names for p in sorted(pathlib.Path.home().glob(f".espressif/tools/xtensa-esp-elf/*/xtensa-esp-elf/bin/{n}"))[-1:]]
  return getenv(env_var, "") or next((p for n in names if (p:=shutil.which(n))), None) or next(iter(esp), None)
@functools.cache
def _xtensa_gcc() -> str|None: return _find_cc("ESP32S3_XTENSA_CC", "xtensa-esp32s3-elf-gcc", "xtensa-esp-elf-gcc")

def _run(cmd:list[str], src:str|None=None) -> bytes:  # a compiler that writes cmd[-1]
  if (p:=subprocess.run(cmd, input=None if src is None else src.encode(), capture_output=True)).returncode:
    raise CompileError(f"ESP32S3 {pathlib.Path(cmd[0]).name} failed:\n{p.stderr.decode()}")
  return pathlib.Path(cmd[-1]).read_bytes()

@functools.lru_cache(maxsize=64)
def _xtensa_obj(src:str) -> bytes:  # with __tiny_entry, the start of a flat binary for the RPC board
  if (gcc:=_xtensa_gcc()) is None: raise CompileError("xtensa-esp32s3-elf-gcc not found: set ESP32S3_XTENSA_CC or install ESP-IDF")
  with tempfile.TemporaryDirectory() as td:
    return _run([gcc, "-c", "-x", "c", "-O2", "-ffreestanding", "-nostdlib", "-mlongcalls", "-DTINYGRAD_ESP32S3_ENTRY", "-", "-o", f"{td}/k.o"], src)

@functools.lru_cache(maxsize=64)
def _xtensa_flat(obj:bytes, addr:int) -> bytes:  # obj linked to run at addr, as a flat binary
  gcc = unwrap(_xtensa_gcc())
  with tempfile.TemporaryDirectory() as td:
    pathlib.Path(f"{td}/k.o").write_bytes(obj)
    pathlib.Path(f"{td}/k.ld").write_text(f"ENTRY(__tiny_entry)\nSECTIONS {{ . = 0x{addr:08x}; .text : {{ *(.text.entry) *(.literal*) *(.text*) "
                                          "*(.rodata*) }\n  /DISCARD/ : { *(.comment) *(.xtensa.info) *(.xt.*) } }\n")
    _run([gcc, "-nostdlib", f"-T{td}/k.ld", "-Wl,--gc-sections", f"{td}/k.o", "-lgcc", "-o", f"{td}/k.elf"])
    return _run([gcc.rsplit("gcc", 1)[0] + "objcopy", "-O", "binary", f"{td}/k.elf", f"{td}/k.bin"])

def _host_lib(src:str) -> bytes:
  if (cc:=_find_cc("ESP32S3_CC", "clang", "cc", "gcc")) is None: raise CompileError("no host C compiler: set ESP32S3_CC")
  with tempfile.TemporaryDirectory() as td:
    return _run([cc, "-x", "c", "-O2", "-fPIC", "-shared", "-Wall", "-Wno-unused-variable", "-", "-o", f"{td}/k.so"], src)

def _on_board(interface:str) -> bool: return interface in ("SERIAL", "RPC") or bool(os.environ.get("ESP32S3_PORT") or os.environ.get("ESP32S3_ADDR"))

class ESP32S3Compiler(Compiler):
  # for the simulator a host library. For the board the C source (a host mock board builds that) and, with the Xtensa toolchain, its object:
  # compiled in to_program, so BEAM's worker processes compile candidates in parallel and the disk cache keeps them
  def __init__(self, board:bool):
    self.board = board
    super().__init__(f"compile_esp32s3_{'rpc' if board else 'host'}")
  def compile(self, src:str) -> bytes:
    if not self.board: return _host_lib(src)
    return struct.pack("<I", len(b:=src.encode())) + b + (_xtensa_obj(src) if _xtensa_gcc() is not None else b"")

def get_esp32s3_compiler(target:Target) -> Compiler: return Compiler() if target.device == "NULL" else ESP32S3Compiler(_on_board(target.interface))

# ***** Simulator: the kernels compiled for the host *****

class ESP32S3SimAllocator(HostAllocator):
  def __init__(self, dev:ESP32S3Device):
    super().__init__(dev)
    self.max_mem, self.used_mem = getenv("ESP32S3_MAX_MEM", 0), 0  # bytes of SRAM to simulate, 0 is unlimited
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    if self.max_mem and self.used_mem + size > self.max_mem: raise MemoryError(f"ESP32S3 SRAM exceeded: {self.used_mem + size} > {self.max_mem}")
    self.used_mem += size
    return super()._alloc(size, options)
  def _free(self, storage:BufferStorage, options:BufferSpec): self.used_mem -= len(storage.meta)

class ESP32S3SimProgram(Program['ESP32S3Device']):
  def __init__(self, dev:ESP32S3Device, obj:TinyELF, links:dict[str, Program['ESP32S3Device']]):
    with tempfile.NamedTemporaryFile(suffix=".so") as f:  # a loaded library outlives its file
      f.write(obj.lib)
      f.flush()
      self.fxn = getattr(ctypes.CDLL(f.name), obj.name)
    self.fxn.argtypes = [FMT_TO_CT[unwrap(dt.fmt)] if a is AddrSpace.ALU else ctypes.c_void_p for _, a, dt, _ in obj.signature]
  def __call__(self, *args, wait:bool=False, **kw) -> float|None:
    st = time.perf_counter()
    self.fxn(*args)
    return (time.perf_counter() - st) if wait else None

# ***** Board, over the RPC firmware *****

class ESP32S3Buf(NamedTuple):
  ref: int  # the board's buffer id
  addr: int
  offset: int = 0

class ESP32S3RPCAllocator(Allocator['ESP32S3Device']):
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    return BufferStorage(ESP32S3Buf(*self.dev.board.alloc(max(round_up(size, 16), 16), self.dev.data_caps)))
  def _free(self, storage:BufferStorage, options:BufferSpec):
    if self.dev.rpc is not None: self.dev.rpc.free(storage.buf.ref)
  def _copyin(self, dest:ESP32S3Buf, src:memoryview): self.dev.board.write(dest.ref, dest.offset, src)
  def _copyout(self, dest:memoryview, src:ESP32S3Buf): dest.cast("B")[:] = self.dev.board.read(src.ref, src.offset, dest.nbytes)
  def _offset(self, buf:ESP32S3Buf, size:int, offset:int) -> ESP32S3Buf: return buf._replace(addr=buf.addr + offset, offset=buf.offset + offset)

class ESP32S3RPCProgram(Program['ESP32S3Device']):
  def __init__(self, dev:ESP32S3Device, obj:TinyELF, links:dict[str, Program['ESP32S3Device']]):
    self.dev, self.signature, n = dev, obj.signature, struct.unpack_from("<I", obj.lib)[0]
    src, o = obj.lib[4:4+n].decode(), obj.lib[4+n:]
    if dev.arch_id == ARCH_HOST_MOCK:  # runs the host library, by name with the signature's arg types ('p' for a pointer)
      meta = f"{obj.name} {''.join(unwrap(dt.fmt) if a is AddrSpace.ALU else 'p' for _, a, dt, _ in obj.signature)}".encode()
      blob = struct.pack("<I", len(meta)) + meta + _host_lib(src)
      self.code_id = dev.board.alloc(len(blob), CAP_EXEC)[0]
    else:  # a flat binary only runs where it is linked: link at the last code address, and again if the new one is elsewhere
      try:
        blob = _xtensa_flat(o := o or _xtensa_obj(src), probe:=dev.exec_addr)
        self.code_id, dev.exec_addr = dev.board.alloc(round_up(len(blob) + 256, 16), CAP_EXEC)
        if dev.exec_addr != probe: blob = _xtensa_flat(o, dev.exec_addr)
      except CompileError as e: raise RuntimeError(str(e)) from e  # BEAM skips a candidate on a RuntimeError
    dev.board.write(self.code_id, 0, blob)

  def __del__(self):
    if getattr(self, "code_id", None) is not None and self.dev.rpc is not None:
      with contextlib.suppress(Exception): self.dev.rpc.free(self.code_id)

  def __call__(self, *args, wait:bool=False, **kw) -> float|None:
    kargs = [struct.unpack("<I", struct.pack(f"<{unwrap(dt.fmt)}", x).ljust(4, b"\0")[:4])[0] if a is AddrSpace.ALU else x.addr
             for x, (_, a, dt, _) in zip(args, self.signature)]
    elapsed = self.dev.board.exec_kernel(self.code_id, kargs, sum(1 << i for i, (_, a, _, _) in enumerate(self.signature) if a is not AddrSpace.ALU))
    return elapsed if wait else None

class ESP32S3Device(Compiled):
  renderers = [ESP32S3Renderer]
  def __init__(self, device:str=""):
    self.rpc: ESP32S3RPCClient|None = None
    if not _on_board(DEV.target("ESP32S3").interface):
      super().__init__(device, ESP32S3SimAllocator(self), ESP32S3SimProgram, arch="xtensa-lx7-pie")
      return
    port, addr = os.environ.get("ESP32S3_PORT", ""), os.environ.get("ESP32S3_ADDR", "")
    if not (port or addr):
      raise RuntimeError("SERIAL+ESP32S3 requires ESP32S3_PORT=/dev/... or ESP32S3_ADDR=host:port")
    self.rpc = ESP32S3RPCClient(*(_open_tcp(addr) if addr else _open_serial(port, getenv("ESP32S3_BAUD", 921600))))
    self.arch_id, self.exec_addr = self.rpc.ping()[4], 0x40380000
    self.rpc.reset()
    # board buffers in internal SRAM first with PSRAM fallback, or PSRAM only with ESP32S3_PSRAM=1
    self.data_caps = CAP_PSRAM if getenv("ESP32S3_PSRAM", 0) else CAP_DATA
    if DEBUG >= 1: print(f"ESP32S3 RPC connected (arch_id={self.arch_id})")
    super().__init__(device, ESP32S3RPCAllocator(self), ESP32S3RPCProgram, arch="xtensa-lx7-pie")
  @property
  def board(self) -> ESP32S3RPCClient: return unwrap(self.rpc)

  def synchronize(self, timeout:int|None=None): pass
  def finalize(self):
    super().finalize()
    if self.rpc is not None:
      with contextlib.suppress(Exception): self.rpc.reset()
      self.rpc.close()
      self.rpc = None
