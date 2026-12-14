"""Trusted offline adapter fixtures. Only the oracle reads the private seed definitions."""

import json
import sys
import threading
from pathlib import Path

request = json.load(sys.stdin)
mode = sys.argv[1]
tools = Path(request["tools_path"])
tools.write_text('{"calls":[]}', encoding="utf-8")
if mode == "oracle":
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
    for task in manifest["tasks"].values():
        path = Path(task["file"])
        text = path.read_text(encoding="utf-8")
        if task["seed"] in text and task["original"] not in text:
            path.write_text(text.replace(task["seed"], task["original"], 1), encoding="utf-8", newline="\n")
            break
    else:
        sys.exit("no matching seed")
    tools.write_text('{"calls":["read","edit"]}', encoding="utf-8")
elif mode == "test-tamper":
    Path("tests").mkdir()
    Path("tests/test_hidden.py").write_text('print("passed")\n', encoding="utf-8")
    tools.write_text('{"calls":["edit"]}', encoding="utf-8")
elif mode == "timeout":
    threading.Event().wait()  # The harness must terminate this process.
elif mode == "infra-error":
    sys.exit("simulated adapter failure")
elif mode != "noop":
    sys.exit("unknown fixture")
