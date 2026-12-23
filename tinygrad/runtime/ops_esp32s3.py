import contextlib, functools, os, pathlib, select, shutil, socket, struct, subprocess, tempfile, threading, zlib
from typing import Callable, NamedTuple
from tinygrad.device import Allocator, BufferSpec, BufferStorage, Compiled, Program
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import DEV, getenv, round_up, unwrap
from tinygrad.renderer import CompileError, Compiler, TinyELF
from tinygrad.renderer.esp32s3 import ESP32S3Renderer

RPC_HDR = struct.Struct("<2sBBHI")
CMD_PING, CMD_ALLOC, CMD_FREE, CMD_WRITE, CMD_READ, CMD_EXEC, CMD_RESET = range(1, 8)
CAP_DATA, CAP_EXEC, CAP_PSRAM, CAP_FLASH = 0, 1, 2, 3
FLASH_BLOCK = 65536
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

# where the sections of a program are linked, far from each other. A kernel has .text, that is loaded to IRAM, and .data. A whole model
# (extra/esp32s3/export_esp32s3.py) says that its weights are in .flash or .psram, its buffers in .noinit: PSRAM too, but there is nothing to write
_SECTIONS = {".text": 0x40000000, ".flash": 0x3C000000, ".data": 0x3F000000, ".psram": 0x3D000000, ".noinit": 0x3E000000}
_FLASH_DATA = 0x3C000000 - 0x42000000  # flash is mapped twice: for instructions, and this far away for data

def _elf32_shs(elf:bytes) -> tuple[int, list[tuple[int, ...]], dict[str, int]]:
  e_entry, _, e_shoff = struct.unpack_from("<III", elf, 24)
  e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", elf, 46)
  shs = [struct.unpack_from("<10I", elf, e_shoff + i * e_shentsize) for i in range(e_shnum)]
  strtab = shs[e_shstrndx][4]
  names = {elf[strtab + sh[0]:elf.index(b"\0", strtab + sh[0])].decode(): i for i, sh in enumerate(shs) if sh[0]}
  return e_entry, shs, names

def _elf32_sizes(elf:bytes) -> dict[str, int]:
  _, shs, names = _elf32_shs(elf)
  return {n: shs[names[n]][5] if n in names else 0 for n in _SECTIONS}

def xtensa_relocate(elf:bytes, addrs:dict[str, int]) -> tuple[int, dict[str, bytes]]:
  """Relocate a pre-linked --emit-relocs Xtensa ELF to addrs in pure Python (zero subprocesses): the offset of the entry in .text, and the sections"""
  assert all(a % 4 == 0 for a in addrs.values()), f"Xtensa sections must be 4-byte aligned: {addrs}"
  e_entry, shs, names = _elf32_shs(elf)
  assert ".text" in names, "ESP32S3 ELF missing .text section"
  out = {names[n]: bytearray(elf[shs[names[n]][4]:shs[names[n]][4] + shs[names[n]][5]] if shs[names[n]][1] == 1 else b"")
         for n in addrs if n in names}
  delta = {i: addrs[n] - shs[i][3] for n, i in names.items() if i in out}
  for _, sh_type, _, _, sh_off, sh_size, sh_link, sh_info, _, sh_entsize in shs:
    if sh_type != 4 or sh_info not in out: continue  # SHT_RELA
    buf, base = out[sh_info], shs[sh_info][3]
    sym_off, sym_ent = shs[sh_link][4], shs[sh_link][9] or 16
    for pos in range(sh_off, sh_off + sh_size, sh_entsize or 12):
      r_offset, r_info, _ = struct.unpack_from("<IIi", elf, pos)
      r_sym, r_type = r_info >> 8, r_info & 0xFF
      if r_type == 0: continue  # R_XTENSA_NONE
      st_shndx = struct.unpack_from("<H", elf, sym_off + r_sym * sym_ent + 14)[0]
      if r_type in (17, 18, 19, 20):  # R_XTENSA_DIFF8/16/32 and PC-relative R_XTENSA_SLOT0_OP (l32r/call/j/br)
        if st_shndx != sh_info: raise RuntimeError(f"ESP32S3 cross-section PC-rel reloc type={r_type} ({st_shndx} != {sh_info})")
      elif r_type in (1, 64):  # R_XTENSA_32 / R_XTENSA_32_ABS
        if st_shndx not in delta: raise RuntimeError(f"ESP32S3 reloc target in unexpected section {st_shndx}")
        off = r_offset - base
        struct.pack_into("<I", buf, off, (struct.unpack_from("<I", buf, off)[0] + delta[st_shndx]) & 0xFFFFFFFF)
      else:
        raise RuntimeError(f"ESP32S3 unsupported Xtensa relocation type {r_type}")
  return e_entry - shs[names[".text"]][3], {n: bytes(out[names[n]]) if n in names else b"" for n in addrs}

class ESP32S3Compiler(Compiler):
  def __init__(self): super().__init__("compile_esp32s3_xtensa_elf_sections")

  def compile(self, src:str) -> bytes:
    if (cc:=_xtensa_gcc()) is None: raise CompileError("xtensa-esp32s3-elf-gcc not found")
    inputs = {".text": "*(.literal*) *(.text.entry) *(.text*)", ".data": "*(.rodata*) *(.data*) *(.bss*) *(COMMON)"}
    with tempfile.TemporaryDirectory() as td:
      pathlib.Path(f"{td}/k.ld").write_text("ENTRY(__tiny_entry)\nSECTIONS { " + " ".join(
        f". = 0x{at:08x}; {n} {'(NOLOAD) ' if n == '.noinit' else ''}: {{ {inputs.get(n, f'*({n})')} }}" for n, at in _SECTIONS.items()) +
        " /DISCARD/ : { *(.comment) *(.xtensa.info) *(.xt.*) } }\n")
      # without the limit of growth for the whole file, or in a large model the inner loops call the helpers
      return _run([cc, "-x", "c", "-O2", "--param=inline-unit-growth=1000", "-ffreestanding", "-nostdlib", "-mlongcalls", "-DTINYGRAD_ESP32S3_ENTRY",
                   f"-T{td}/k.ld", "-Wl,--gc-sections,--emit-relocs", "-", "-x", "none", "-lgcc", "-lc", "-o", f"{td}/k.elf"], src)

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
    self.mem, self.entry_off = 0, 0

  def _load(self):
    dev, rpc, loaded, sz = self.dev, unwrap(self.dev.rpc), self.dev.loaded, _elf32_sizes(self.lib)
    # flash is slower, but large, and the only place for constants that are to stay there
    cap = CAP_FLASH if sz[".flash"] or sz[".text"] > dev.iram_size or getenv("ESP32S3_FLASH", 0) else CAP_EXEC
    self.mem, base, size = dev.code_memory(cap)
    text_off = round_up(sz[".flash"], 64)  # what is in flash already is not written again: the constants stay where they are if only the code changes
    need = round_up(max(text_off + sz[".text"], 1), FLASH_BLOCK if cap == CAP_FLASH else 16)
    while (off:=dev._code_gap(cap, need, size)[0]) is None:
      if (old:=next((p for p, x in loaded.items() if x[0] == cap), None)) is None:
        raise RuntimeError(f"ESP32S3 program of {need} B is too large for {size} B of {'flash' if cap == CAP_FLASH else 'IRAM'}")
      for bid in loaded.pop(old)[3]: rpc.free(bid)
    ids:list[int] = []
    def alloc(size:int, caps:int) -> int:
      if not size: return 0
      bid, addr = rpc.alloc(round_up(size, 16), caps)
      ids.append(bid)
      return addr
    try:
      psram = alloc(round_up(sz[".psram"], 64) + sz[".noinit"], CAP_PSRAM)
      data = alloc(sz[".data"], CAP_DATA if cap == CAP_EXEC else dev.data_caps)
      self.entry_off, secs = xtensa_relocate(self.lib, {".text": base + off + text_off, ".flash": base + off + _FLASH_DATA, ".data": data,
                                                        ".psram": psram, ".noinit": psram + round_up(sz[".psram"], 64)})
      self.entry_off += off + text_off
      if secs[".psram"]: rpc.write(ids[0], 0, secs[".psram"])
      if sz[".data"]: rpc.write(ids[-1], 0, secs[".data"].ljust(sz[".data"], b"\0"))
      rpc.write(self.mem, off, secs[".flash"].ljust(text_off, b"\0") + secs[".text"])
      loaded[self] = (cap, off, need, ids)
    except BaseException:
      for bid in ids:
        with contextlib.suppress(Exception): rpc.free(bid)
      raise

  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), wait:bool=False, **kw) -> float|None:
    if (entry:=self.dev.loaded.pop(self, None)) is None: self._load()
    else: self.dev.loaded[self] = entry
    kargs = [struct.unpack("<I", struct.pack(f"<{unwrap(dt.fmt)}", x).ljust(4, b"\0")[:4])[0] if a is AddrSpace.ALU else x.addr
             for x, (_, a, dt, _) in zip(args, self.signature)]
    resp = unwrap(self.dev.rpc).call(CMD_EXEC, struct.pack(f"<4I{len(kargs)}I", self.mem, self.entry_off, len(kargs), global_size[0], *kargs))
    st, us = struct.unpack("<iQ", resp)
    if st != 0: raise RuntimeError(f"ESP32S3 kernel exec failed: {st}")
    return (us / 1e6) if wait else None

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
      _, _, _, self.iram_size, _, _ = self.rpc.ping()
      self.iram_id, self.iram_base = self.rpc.alloc(self.iram_size, CAP_EXEC)
    except BaseException:
      self.rpc.close()
      self.rpc = None
      raise
    self.flash: tuple[int, int, int]|None = None
    self.loaded: dict[ESP32S3RPCProgram, tuple[int, int, int, list[int]]] = {}  # the memory that it runs from, offset, size, buffers for its data
    self.data_caps = CAP_PSRAM if getenv("ESP32S3_PSRAM", 0) else CAP_DATA
    self.sram_max = getenv("ESP32S3_SRAM_MAX", 0)
    t = DEV.target("ESP32S3")
    cores = max(1, min(2, t.get("cores", getenv("ESP32S3_CORES", 2))))
    super().__init__(device, ESP32S3RPCAllocator(self), ESP32S3RPCProgram, arch="xtensa-lx7-pie" if cores == 2 else f"xtensa-lx7-pie,{cores}c")

  def code_memory(self, cap:int) -> tuple[int, int, int]:
    """The buffer that programs run from: id, address, size"""
    if cap == CAP_EXEC: return self.iram_id, self.iram_base, self.iram_size
    if self.flash is None:
      if len(ret:=unwrap(self.rpc).call(CMD_ALLOC, struct.pack("<2I", 0, CAP_FLASH))) != 12:
        raise RuntimeError("the firmware on the board can not run programs from flash: flash extra/esp32s3/rpc_firmware again")
      self.flash = struct.unpack("<3I", ret)
    return self.flash

  def _code_gap(self, cap:int, need:int, size:int) -> tuple[int|None, int]:
    """First-fit free interval [off, off+gap) in the host-managed memory for programs with gap >= need."""
    occ = sorted((off, off + sz) for c, off, sz, _ in self.loaded.values() if c == cap)
    cur = 0
    for lo, hi in [*occ, (size, size)]:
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
