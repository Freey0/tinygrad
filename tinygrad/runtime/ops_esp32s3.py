import contextlib, functools, os, pathlib, select, shutil, socket, struct, subprocess, tempfile, threading, zlib
from typing import Callable, NamedTuple
from tinygrad.device import Allocator, BufferSpec, BufferStorage, Compiled, Program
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

def _elf32_sections(elf:bytes, nobits:bool=False) -> tuple[int, dict[str, bytes]]:
  e_entry, _, e_shoff = struct.unpack_from("<III", elf, 24)
  e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", elf, 46)
  shs = [struct.unpack_from("<10I", elf, e_shoff + i * e_shentsize) for i in range(e_shnum)]
  strtab = shs[e_shstrndx][4]
  secs: dict[str, bytes] = {}
  for sh_name, sh_type, _, _, sh_off, sh_size, *_ in shs:
    if sh_size and (sh_type == 1 or (nobits and sh_type == 8)):
      name = elf[strtab + sh_name:elf.index(b"\0", strtab + sh_name)].decode()
      secs[name] = elf[sh_off:sh_off + sh_size] if sh_type == 1 else b"\0" * sh_size
  return e_entry, secs

@functools.lru_cache(maxsize=64)
def xtensa_link(obj:bytes, text_addr:int, data_addr:int=0) -> tuple[bytes, int, bytes]:
  """Link an Xtensa .o at text_addr (and optional DRAM data_addr for .rodata/.data/.bss) without objcopy."""
  gcc = unwrap(_xtensa_gcc())
  data_sec = (f". = 0x{data_addr:08x}; " if data_addr else ". = ALIGN(16); ") + ".data : { *(.rodata*) *(.data*) *(.bss*) *(COMMON) }"
  with tempfile.TemporaryDirectory() as td:
    pathlib.Path(f"{td}/k.o").write_bytes(obj)
    pathlib.Path(f"{td}/k.ld").write_text(f"ENTRY(__tiny_entry)\nSECTIONS {{ . = 0x{text_addr:08x}; .text : {{ *(.literal*) *(.text.entry) "
                                          f"*(.text*) }} {data_sec} /DISCARD/ : {{ *(.comment) *(.xtensa.info) *(.xt.*) }} }}\n")
    elf = _run([gcc, "-nostdlib", f"-T{td}/k.ld", "-Wl,--gc-sections", f"{td}/k.o", "-lgcc", "-o", f"{td}/k.elf"])
  entry, secs = _elf32_sections(elf, nobits=True)
  return secs.get(".text", b""), entry - text_addr, secs.get(".data", b"")

class ESP32S3Compiler(Compiler):
  def __init__(self): super().__init__("compile_esp32s3_xtensa")

  def compile(self, src:str) -> bytes:
    if (cc:=_xtensa_gcc()) is None: raise CompileError("xtensa-esp32s3-elf-gcc not found")
    with tempfile.TemporaryDirectory() as td:
      return _run([cc, "-x", "c", "-O2", "-c", "-ffreestanding", "-nostdlib", "-mlongcalls", "-DTINYGRAD_ESP32S3_ENTRY", "-", "-o", f"{td}/k.o"], src)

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
    self.entry_off = 0

  def _load(self):
    rpc, loaded = unwrap(self.dev.rpc), self.dev.loaded
    est = min(self.dev.iram_size, round_up(sum(len(v) for v in _elf32_sections(self.lib)[1].values()) + 2048, 16))
    try:
      while True:
        off, gap = self.dev._iram_gap(est)
        if off is None:
          if not loaded: raise RuntimeError(f"ESP32S3 kernel too large for {self.dev.iram_size} B IRAM pool")
          _, _, old_ro = loaded.pop(next(iter(loaded)))
          if old_ro is not None: rpc.free(old_ro)
          continue
        text, entry_off, rodata = xtensa_link(self.lib, self.dev.iram_base + off)
        ro_id: int|None = None
        try:
          if rodata:
            # Keep .rodata/.data/.bss in DRAM so non-32-bit loads/stores never hit IRAM
            ro_sz = max(round_up(len(rodata), 16), 16)
            ro_id, ro_addr = rpc.alloc(ro_sz, CAP_DATA)
            text, entry_off, rodata = xtensa_link(self.lib, self.dev.iram_base + off, ro_addr)
            if len(rodata) > ro_sz: raise RuntimeError(f"ESP32S3 .data grew after relocation ({len(rodata)} > {ro_sz})")
            rpc.write(ro_id, 0, rodata)
          need = max(round_up(len(text), 16), 16)
          if need <= gap:
            rpc.write(self.dev.iram_id, off, text)
            self.entry_off = off + entry_off
            loaded[self] = (off, need, ro_id)
            return
        except BaseException:
          if ro_id is not None:
            with contextlib.suppress(Exception): rpc.free(ro_id)
          raise
        if ro_id is not None: rpc.free(ro_id)
        est = need
    except CompileError as e: raise RuntimeError(str(e)) from e

  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), wait:bool=False, **kw) -> float|None:
    if (entry:=self.dev.loaded.pop(self, None)) is None: self._load()
    else: self.dev.loaded[self] = entry
    kargs = [struct.unpack("<I", struct.pack(f"<{unwrap(dt.fmt)}", x).ljust(4, b"\0")[:4])[0] if a is AddrSpace.ALU else x.addr
             for x, (_, a, dt, _) in zip(args, self.signature)]
    resp = unwrap(self.dev.rpc).call(CMD_EXEC, struct.pack(f"<4I{len(kargs)}I", self.dev.iram_id, self.entry_off, len(kargs), global_size[0], *kargs))
    st, us = struct.unpack("<iQ", resp)
    if st != 0: raise RuntimeError(f"ESP32S3 kernel exec failed: {st}")
    return (us / 1e6) if wait else None

class SERIALIface:
  count = 1
  def __init__(self, dev:'ESP32S3Device', device_id:int):
    port, addr = os.environ.get("ESP32S3_PORT", ""), os.environ.get("ESP32S3_ADDR", "")
    if not (port or addr): raise RuntimeError("ESP32S3 requires DEV=MOCK+ESP32S3 (QEMU) or ESP32S3_PORT=/dev/... / ESP32S3_ADDR=host:port")
    self.transport = _open_serial(port, 921600) if port else _open_tcp(addr)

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
      _, _, _, self.iram_size, _, _ = self.rpc.ping()
      self.iram_id, self.iram_base = self.rpc.alloc(self.iram_size, CAP_EXEC)
    except BaseException:
      self.rpc.close()
      self.rpc = None
      raise
    self.loaded: dict[ESP32S3RPCProgram, tuple[int, int, int|None]] = {}
    self.data_caps = CAP_PSRAM if getenv("ESP32S3_PSRAM", 0) else CAP_DATA
    self.sram_max = getenv("ESP32S3_SRAM_MAX", 0)
    t = DEV.target("ESP32S3")
    cores = max(1, min(2, t.get("cores", getenv("ESP32S3_CORES", 2))))
    super().__init__(device, ESP32S3RPCAllocator(self), ESP32S3RPCProgram, arch="xtensa-lx7-pie" if cores == 2 else f"xtensa-lx7-pie,{cores}c")

  def _iram_gap(self, need:int) -> tuple[int|None, int]:
    """First-fit free interval [off, off+gap) in the host-managed IRAM pool with gap >= need."""
    occ = sorted((off, off + sz) for off, sz, _ in self.loaded.values())
    cur = 0
    for lo, hi in [*occ, (self.iram_size, self.iram_size)]:
      if lo - cur >= need: return cur, lo - cur
      cur = max(cur, hi)
    return None, 0

  def synchronize(self, timeout:int|None=None): pass

  def finalize(self):
    super().finalize()
    if self.rpc is None: return
    rpc, self.rpc = self.rpc, None
    with contextlib.suppress(Exception): rpc.reset()
    rpc.close()
