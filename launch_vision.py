"""Launch the installed project without a browser or system-wide installation."""
from pathlib import Path
import json
import os
import sys

ROOT=Path(__file__).resolve().parent
cfg=ROOT/"vision-desktop.json"
c=json.loads(cfg.read_text(encoding="utf-8"))
paths=[str(ROOT/p) for p in c["python_paths"]]
sys.path[:0]=paths
os.environ["PYTHONPATH"]=os.pathsep.join(paths)
from vision_common.desktop import main
sys.argv=[sys.argv[0],"--config",str(cfg),*sys.argv[1:]]
main()
