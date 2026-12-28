import functools, pathlib, shutil, tempfile
from tinygrad.helpers import cpu_objdump, system, unwrap
from tinygrad.renderer import CompileError, Compiler

@functools.cache
def _xtensa_gcc() -> str|None:
  return shutil.which("xtensa-esp32s3-elf-gcc") or next((str(p) for p in sorted(
    pathlib.Path.home().glob(".espressif/tools/xtensa-esp-elf/*/xtensa-esp-elf/bin/xtensa-esp32s3-elf-gcc"), reverse=True)), None)

# the sections of a program. A kernel has .text, that is loaded to IRAM, and .data. A whole model (extra/esp32s3/export_esp32s3.py) says that its
# weights are in .flash or .psram, its buffers in .arena: PSRAM too, but there is nothing to write. elf_loader has no place for a section without
# content, so there is always a word in .data
_SECTIONS = {".text": "*(.literal*) *(.text.entry) *(.text*)", ".data": "*(.rodata*) *(.data*) *(.bss*) *(COMMON) LONG(0)",
             ".flash": "*(.flash)", ".psram": "*(.psram)", ".arena": "*(.arena)"}

# for the C of a kernel and of an exported model. No limit of growth for the whole file, or in a large model the inner loops call the helpers. No
# garbage collection below 4 GB: in files of more than 20 MB, gcc 13 and 14 collect what they still use, and crash
CFLAGS = "-O2 -fno-tree-loop-distribute-patterns --param=inline-unit-growth=1000 --param=ggc-min-heapsize=4194304"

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
      cmd = (f"{cc} -x c {CFLAGS} -ffreestanding -nostdlib -mlongcalls -T{td}/k.ld "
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
