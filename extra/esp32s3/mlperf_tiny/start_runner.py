"""start_runner.py PORT main.py ARGS..: starts the official runner as it is. It looks for a chip by the numbers of its USB port: QEMU has none, and
two boards have the same. So the only port that it finds is this one"""
import pathlib, runpy, sys, types
from serial.tools import list_ports

port, main = sys.argv[1:3]
list_ports.comports = lambda *_: [types.SimpleNamespace(device=port, vid=0x303A, pid=0x1001, description="ESP32-S3")]
sys.argv, sys.path[0] = sys.argv[2:], str(pathlib.Path(main).parent)
runpy.run_path(main, run_name="__main__")
