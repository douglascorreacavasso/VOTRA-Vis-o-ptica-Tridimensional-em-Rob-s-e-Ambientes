"""Frozen CPU desktop entrypoint; only explicitly bundled local tools."""
import json
from pathlib import Path
import runpy
import sys

def main():
    root=Path(getattr(sys,"_MEIPASS",Path(__file__).resolve().parent))
    cfg=root/"native-config.json"
    c=json.loads(cfg.read_text(encoding="utf-8"))
    args=sys.argv[1:]
    if args[:1]==["--tool"]:
        if len(args)<2 or args[1] not in set(c["tools"].values())|set(c.get("native_extra",[])):
            raise SystemExit("Unsupported bundled tool")
        module=args[1]
        sys.argv=[module,*args[2:]]
        runpy.run_module(module,run_name="__main__",alter_sys=True)
    else:
        from vision_common.desktop import main as launch
        sys.argv=[sys.argv[0],"--config",str(cfg),*args]
        launch()
if __name__=="__main__":main()
