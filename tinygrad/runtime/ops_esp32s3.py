from __future__ import annotations
import ctypes, functools, os, pathlib, select, shutil, socket, struct, subprocess, tempfile, threading, time, zlib
from typing import Any, Callable
from tinygrad.device import Allocator, BufferSpec, BufferStorage, Compiled, Program
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import DEBUG, DEV, OSX, Target, getenv, mv_address, round_up, to_mv, unwrap
from tinygrad.renderer import CompileError, Compiler, TinyELF
from tinygrad.renderer.cstyle import ESP32S3Renderer

# Binary RPC wire protocol: 'TG' | cmd(u8) | flags(u8) | seq(u16 LE) | len(u32 LE) | payload | crc32(u32 LE)
RPC_HDR, RPC_CHUNK = struct.Struct("<2sBBHI"), 4096
CMD_PING, CMD_ALLOC, CMD_FREE, CMD_WRITE, CMD_READ, CMD_EXEC, CMD_RESET = range(1, 8)
CAP_DATA, CAP_EXEC, CAP_PSRAM, ARCH_ESP32S3, ARCH_HOST_MOCK = 0, 1, 2, 1, 0xFF
FMT_TO_CT: dict[str, Any] = {"?": ctypes.c_bool, "b": ctypes.c_int8, "B": ctypes.c_uint8, "h": ctypes.c_int16,
                             "H": ctypes.c_uint16, "i": ctypes.c_int32, "I": ctypes.c_uint32, "f": ctypes.c_float}
XTENSA_CFLAGS = ("-c", "-x", "c", "-O2", "-ffreestanding", "-nostdlib", "-mlongcalls", "-DESP32S3_PIE=1")

def rpc_pack(cmd:int, payload:bytes=b"", flags:int=0, seq:int=0) -> bytes:
  body = RPC_HDR.pack(b"TG", cmd, flags, seq & 0xFFFF, len(payload)) + payload
  return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)

def _read_exact(read_fn:Callable[[int], bytes], n:int) -> bytes:
  buf = bytearray()
  while len(buf) < n:
    if not (c := read_fn(n - len(buf))): raise TimeoutError(f"ESP32S3 RPC short read ({len(buf)}/{n})")
    buf += c
  return bytes(buf)

def rpc_read(read_fn:Callable[[int], bytes]) -> tuple[int, int, int, bytes]:
  b = _read_exact(read_fn, 1)
  while not (b == b"T" and (b := _read_exact(read_fn, 1)) == b"G"):
    if b != b"T": b = _read_exact(read_fn, 1)
  hdr = b"TG" + _read_exact(read_fn, RPC_HDR.size - 2)
  _, cmd, flags, seq, length = RPC_HDR.unpack(hdr)
  payload = _read_exact(read_fn, length) if length else b""
  if (exp := struct.unpack("<I", _read_exact(read_fn, 4))[0]) != (got := zlib.crc32(hdr + payload) & 0xFFFFFFFF):
    raise RuntimeError(f"ESP32S3 RPC CRC mismatch: expected 0x{exp:08x}, got 0x{got:08x}")
  return cmd, flags, seq, payload

def _open_serial(port:str, baud:int, timeout:float=10.0) -> tuple[Callable[[int], bytes], Callable[[bytes], None], Callable[[], None]]:
  try:
    import serial
    s = serial.Serial(port, baudrate=baud, timeout=timeout)
    return (lambda n: bytes(s.read(n))), (lambda d: (s.write(d), s.flush()) and None), s.close
  except ImportError:
    import termios
    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    a = termios.tcgetattr(fd)
    a[0] = a[1] = a[3] = a[6][termios.VMIN] = a[6][termios.VTIME] = 0
    a[2] = (a[2] & ~(termios.CSIZE | termios.PARENB | termios.CSTOPB)) | termios.CS8 | termios.CREAD | termios.CLOCAL
    if (bc := getattr(termios, f"B{baud}", None)) is not None: a[4] = a[5] = bc
    termios.tcsetattr(fd, termios.TCSANOW, a)
    termios.tcflush(fd, termios.TCIOFLUSH)
    def _write(d:bytes):
      mv = memoryview(d)
      while mv:
        if not select.select([], [fd], [], timeout)[1]: raise TimeoutError("ESP32S3 serial write timeout")
        mv = mv[os.write(fd, mv):]
    return (lambda n: os.read(fd, n) if select.select([fd], [], [], timeout)[0] else b""), _write, (lambda: os.close(fd))

def _open_tcp(addr:str, timeout:float=10.0) -> tuple[Callable[[int], bytes], Callable[[bytes], None], Callable[[], None]]:
  host, port = addr.rsplit(":", 1)
  sock = socket.create_connection((host, int(port)), timeout=timeout)
  sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
  sock.settimeout(timeout)
  return sock.recv, sock.sendall, sock.close

class ESP32S3RPCClient:
  def __init__(self, read_fn:Callable[[int], bytes], write_fn:Callable[[bytes], None], close_fn:Callable[[], None]=lambda: None):
    self._read, self._write, self._close, self._seq, self._lock = read_fn, write_fn, close_fn, 0, threading.Lock()
  def call(self, cmd:int, payload:bytes=b"") -> bytes:
    with self._lock:
      seq, self._seq = self._seq, (self._seq + 1) & 0xFFFF
      self._write(rpc_pack(cmd, payload, 0, seq))
      rcmd, rflags, rseq, rpayload = rpc_read(self._read)
      if rcmd != cmd or rseq != seq: raise RuntimeError(f"ESP32S3 RPC framing mismatch: cmd={rcmd}/{cmd} seq={rseq}/{seq}")
      if rflags: raise RuntimeError(f"ESP32S3 RPC error {rflags} on cmd 0x{cmd:02x}: {rpayload.decode('utf-8', 'replace')}")
      return rpayload
  def ping(self) -> tuple[int, ...]: return struct.unpack("<IIIIII", self.call(CMD_PING))
  def reset(self) -> None: self.call(CMD_RESET)
  def alloc(self, size:int, caps:int=CAP_DATA) -> tuple[int, int]: return struct.unpack("<II", self.call(CMD_ALLOC, struct.pack("<II", size, caps)))
  def free(self, bid:int) -> None: self.call(CMD_FREE, struct.pack("<I", bid))
  def write(self, bid:int, offset:int, data:bytes|memoryview) -> None:
    mv = memoryview(data).cast("B")
    for p in range(0, len(mv), RPC_CHUNK): self.call(CMD_WRITE, struct.pack("<II", bid, offset + p) + mv[p:p+RPC_CHUNK].tobytes())
  def read(self, bid:int, offset:int, size:int) -> bytes:
    return b"".join(self.call(CMD_READ, struct.pack("<III", bid, offset + p, min(RPC_CHUNK, size - p))) for p in range(0, size, RPC_CHUNK))
  def exec_kernel(self, code_id:int, entry_off:int, args:list[int], buf_mask:int) -> float:
    st, us = struct.unpack("<iQ", self.call(CMD_EXEC, struct.pack(f"<IIII{len(args)}I", code_id, entry_off, len(args), buf_mask, *args)))
    if st != 0: raise RuntimeError(f"ESP32S3 kernel exec failed: {st}")
    return us / 1e6
  def close(self) -> None: self._close()

# ***** Compilers *****

def _find_cc(env_var:str, candidates:tuple[str, ...]) -> str:
  if cc := getenv(env_var, "") or next((p for c in candidates if (p := shutil.which(c))), None): return cc
  if "XTENSA" in env_var and (esp := pathlib.Path.home() / ".espressif/tools/xtensa-esp-elf").is_dir():
    for c in candidates:
      if found := sorted(esp.glob(f"*/xtensa-esp-elf/bin/{c}")): return str(found[-1])
  raise CompileError(f"compiler not found: set {env_var} or install {'/'.join(candidates)}")

def _run_cc(cmd:list[str], inp:bytes|None, out:pathlib.Path, tag:str) -> bytes:
  if (p := subprocess.run(cmd, input=inp, capture_output=True)).returncode: raise CompileError(f"ESP32S3 {tag} failed:\n{p.stderr.decode()}")
  return out.read_bytes()

@functools.lru_cache(maxsize=64)
def _xtensa_obj(cc:str, src:str, entry:bool=False) -> bytes:
  # entry: with the renderer's __tiny_entry, for a flat binary on the RPC board
  with tempfile.TemporaryDirectory() as td:
    return _run_cc([cc, *XTENSA_CFLAGS, *(("-DTINYGRAD_ESP32S3_ENTRY",) if entry else ()), "-", "-o", str(out := pathlib.Path(td) / "k.o")],
                   src.encode(), out, "xtensa compile")

@functools.lru_cache(maxsize=64)
def _xtensa_link(cc:str, objcopy:str, obj:bytes, addr:int) -> bytes:
  with tempfile.TemporaryDirectory() as td:
    ld, o, elf, flat = (pathlib.Path(td) / n for n in ("iram.ld", "k.o", "k.elf", "k.bin"))
    o.write_bytes(obj)
    ld.write_text(f"ENTRY(__tiny_entry)\nSECTIONS {{ . = 0x{addr:08x}; .text : {{ *(.text.entry) *(.literal*) *(.text*) *(.rodata*) }}\n"
                  "  /DISCARD/ : { *(.comment) *(.xtensa.info) *(.xt.*) } }\n")
    _run_cc([cc, "-nostdlib", f"-T{ld}", "-Wl,--gc-sections", str(o), "-lgcc", "-o", str(elf)], None, elf, "xtensa link")
    return _run_cc([objcopy, "-O", "binary", str(elf), str(flat)], None, flat, "objcopy")

class ESP32S3HostCompiler(Compiler):
  def __init__(self):
    self.cc = _find_cc("ESP32S3_CC", ("clang", "cc", "gcc"))
    super().__init__("compile_esp32s3_host")
  def compile(self, src:str) -> bytes:
    with tempfile.TemporaryDirectory() as td:
      out = pathlib.Path(td) / f"k{'.dylib' if OSX else '.so'}"
      return _run_cc([self.cc, "-x", "c", "-O2", "-fPIC", "-shared", "-Wall", "-Wno-unused-variable", "-", "-o", str(out)],
                     src.encode(), out, "host compile")

class ESP32S3XtensaCompiler(Compiler):
  def __init__(self):
    self.cc = _find_cc("ESP32S3_XTENSA_CC", ("xtensa-esp32s3-elf-gcc", "xtensa-esp-elf-gcc"))
    self.objcopy = self.cc.rsplit("gcc", 1)[0] + "objcopy"
    super().__init__("compile_esp32s3_xtensa")
  def compile(self, src:str) -> bytes: return _xtensa_obj(self.cc, src)

class ESP32S3RPCCompiler(Compiler):
  # lib for the RPC board: the C source (a host-mock board compiles that) and, if the Xtensa toolchain is installed, its object with the entry.
  # This runs in to_program, so BEAM's worker processes compile candidates in parallel, and the disk cache keeps objects across runs.
  def __init__(self):
    try: self.cc: str|None = _find_cc("ESP32S3_XTENSA_CC", ("xtensa-esp32s3-elf-gcc", "xtensa-esp-elf-gcc"))
    except CompileError: self.cc = None
    super().__init__("compile_esp32s3_rpc")
  def compile(self, src:str) -> bytes:
    return struct.pack("<I", len(b := src.encode())) + b + (_xtensa_obj(self.cc, src, entry=True) if self.cc is not None else b"")

def split_rpc_lib(lib:bytes) -> tuple[str, bytes]:
  n = struct.unpack_from("<I", lib)[0]
  return lib[4:4+n].decode(), lib[4+n:]

def get_esp32s3_compiler(target:Target) -> Compiler:
  if target.device == "NULL": return Compiler()
  if target.interface in ("SERIAL", "RPC") or os.environ.get("ESP32S3_PORT") or os.environ.get("ESP32S3_ADDR"): return ESP32S3RPCCompiler()
  return ESP32S3XtensaCompiler() if target.interface == "XTENSA" else ESP32S3HostCompiler()

# ***** Allocators, Programs & Device *****

class ESP32S3Buf:
  def __init__(self, ref:Any, addr:int, size:int, offset:int=0): self.ref, self.addr, self.size, self.offset = ref, addr, size, offset

class ESP32S3SimAllocator(Allocator['ESP32S3Device']):
  def __init__(self, dev:ESP32S3Device):
    super().__init__(dev)
    self.max_mem, self.used_mem = getenv("ESP32S3_MAX_MEM", 0), 0
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    sz = max(round_up(size, 16), 16)
    if self.max_mem > 0 and self.used_mem + sz > self.max_mem: raise MemoryError(f"ESP32S3 SRAM exceeded: {self.used_mem + sz} > {self.max_mem}")
    raw = (ctypes.c_uint8 * (sz + 15))()
    self.used_mem += sz
    return BufferStorage(ESP32S3Buf(raw, (ctypes.addressof(raw) + 15) & ~15, size))
  def _free(self, storage:BufferStorage, options:BufferSpec): self.used_mem = max(0, self.used_mem - max(round_up(storage.buf.size, 16), 16))
  def _as_buffer(self, src:ESP32S3Buf) -> memoryview: return to_mv(src.addr, src.size)
  def _copyin(self, dest:ESP32S3Buf, src:memoryview): ctypes.memmove(dest.addr, mv_address(src), src.nbytes)
  def _copyout(self, dest:memoryview, src:ESP32S3Buf): ctypes.memmove(mv_address(dest), src.addr, dest.nbytes)
  def _offset(self, buf:ESP32S3Buf, size:int, offset:int) -> ESP32S3Buf: return ESP32S3Buf(buf.ref, buf.addr + offset, size, buf.offset + offset)

class ESP32S3SimProgram(Program['ESP32S3Device']):
  def __init__(self, dev:ESP32S3Device, obj:TinyELF, links:dict[str, Program['ESP32S3Device']]):
    self.signature, self._td = obj.signature, tempfile.TemporaryDirectory()
    (p := pathlib.Path(self._td.name) / f"{obj.name}{'.dylib' if OSX else '.so'}").write_bytes(obj.lib)
    self._fn = getattr(ctypes.CDLL(str(p)), obj.name)
    self._fn.restype = None
    self._fn.argtypes = [FMT_TO_CT[unwrap(dt.fmt)] if a is AddrSpace.ALU else ctypes.c_void_p for _, a, dt, _ in obj.signature]
  def __call__(self, *args, wait:bool=False, **kw) -> float|None:
    st = time.perf_counter()
    self._fn(*[x if a is AddrSpace.ALU else ctypes.c_void_p(x.addr) for x, (_, a, _, _) in zip(args, self.signature)])
    return (time.perf_counter() - st) if wait else None

class ESP32S3RPCAllocator(Allocator['ESP32S3Device']):
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    return BufferStorage(ESP32S3Buf(*unwrap(self.dev.rpc).alloc(max(round_up(size, 16), 16), self.dev.data_caps), size))
  def _free(self, storage:BufferStorage, options:BufferSpec):
    if self.dev.rpc is not None: self.dev.rpc.free(storage.buf.ref)
  def _copyin(self, dest:ESP32S3Buf, src:memoryview): unwrap(self.dev.rpc).write(dest.ref, dest.offset, src)
  def _copyout(self, dest:memoryview, src:ESP32S3Buf): dest.cast("B")[:] = unwrap(self.dev.rpc).read(src.ref, src.offset, dest.nbytes)
  def _offset(self, buf:ESP32S3Buf, size:int, offset:int) -> ESP32S3Buf: return ESP32S3Buf(buf.ref, buf.addr + offset, size, buf.offset + offset)

class ESP32S3RPCProgram(Program['ESP32S3Device']):
  def __init__(self, dev:ESP32S3Device, obj:TinyELF, links:dict[str, Program['ESP32S3Device']]):
    (src, o), self.dev, self.signature, self.code_id, rpc = split_rpc_lib(obj.lib), dev, obj.signature, 0, unwrap(dev.rpc)
    if dev.arch_id == ARCH_HOST_MOCK:
      meta = (struct.pack("<I", len(obj.name)) + obj.name.encode() + struct.pack("<I", len(obj.signature))
              + b"".join(struct.pack("<BB", int(a is AddrSpace.ALU), ord(unwrap(dt.fmt))) for _, a, dt, _ in obj.signature))
      blob = struct.pack("<I", len(meta)) + meta + ESP32S3HostCompiler().compile(src)
      self.code_id, _ = rpc.alloc(len(blob), CAP_EXEC)
      rpc.write(self.code_id, 0, blob)
    else:
      cc = dev._xtensa_cc = dev._xtensa_cc or ESP32S3XtensaCompiler()
      try:
        o = o or _xtensa_obj(cc.cc, src, entry=True)
        flat = _xtensa_link(cc.cc, cc.objcopy, o, probe := dev._last_exec_addr)
      except CompileError as e: raise RuntimeError(str(e)) from e
      self.code_id, addr = rpc.alloc(round_up(len(flat) + 256, 16), CAP_EXEC)
      dev._last_exec_addr = addr
      rpc.write(self.code_id, 0, flat if addr == probe else _xtensa_link(cc.cc, cc.objcopy, o, addr))

  def __del__(self):
    if getattr(self, "code_id", 0) and self.dev.rpc is not None:
      try: self.dev.rpc.free(self.code_id)
      except Exception: pass
      self.code_id = 0

  def __call__(self, *args, wait:bool=False, **kw) -> float|None:
    kargs = [struct.unpack("<I", struct.pack(f"<{unwrap(dt.fmt)}", x).ljust(4, b"\0")[:4])[0] if a is AddrSpace.ALU else x.addr
             for x, (_, a, dt, _) in zip(args, self.signature)]
    mask = sum(1 << i for i, (_, a, _, _) in enumerate(self.signature) if a is not AddrSpace.ALU)
    elapsed = unwrap(self.dev.rpc).exec_kernel(self.code_id, 0, kargs, mask)
    return elapsed if wait else None

class ESP32S3Device(Compiled):
  renderers = [ESP32S3Renderer]
  def __init__(self, device:str=""):
    self.rpc: ESP32S3RPCClient|None = None
    self._xtensa_cc: ESP32S3XtensaCompiler|None = None
    self._last_exec_addr, self.arch_id = 0x40380000, ARCH_ESP32S3
    # board buffers: internal SRAM first with PSRAM fallback, or PSRAM only with ESP32S3_PSRAM=1
    self.data_caps = CAP_PSRAM if getenv("ESP32S3_PSRAM", 0) else CAP_DATA
    port, addr = os.environ.get("ESP32S3_PORT", ""), os.environ.get("ESP32S3_ADDR", "")
    if DEV.target("ESP32S3").interface in ("SERIAL", "RPC") or port or addr:
      if not (addr or port): raise RuntimeError("SERIAL+ESP32S3 requires ESP32S3_PORT=/dev/... or ESP32S3_ADDR=host:port")
      self.rpc = ESP32S3RPCClient(*(_open_tcp(addr) if addr else _open_serial(port, getenv("ESP32S3_BAUD", 921600))))
      self.arch_id = self.rpc.ping()[4]
      self.rpc.reset()
      if DEBUG >= 1: print(f"ESP32S3 RPC connected (arch_id={self.arch_id})")
      super().__init__(device, ESP32S3RPCAllocator(self), ESP32S3RPCProgram, arch="xtensa-lx7-pie")
    else: super().__init__(device, ESP32S3SimAllocator(self), ESP32S3SimProgram, arch="xtensa-lx7-pie")

  def synchronize(self, timeout:int|None=None): pass
  def finalize(self):
    super().finalize()
    if self.rpc is not None:
      try: self.rpc.reset()
      except Exception: pass
      self.rpc.close()
      self.rpc = None
