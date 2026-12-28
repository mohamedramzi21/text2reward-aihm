"""Assembler la démo autonome à partir des trajectoires mesurées par PPO."""

import argparse
import base64
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "interface"


def export(results, target):
    payload = json.loads(results.read_text(encoding="utf-8"))
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    font = base64.b64encode((ASSETS / "dm-sans.woff2").read_bytes()).decode("ascii")
    styles = (ASSETS / "style.css").read_text(encoding="utf-8").replace(
        "dm-sans.woff2", f"data:font/woff2;base64,{font}"
    )
    plan = (ASSETS / "plan.js").read_text(encoding="utf-8")
    replay = (ASSETS / "replay.js").read_text(encoding="utf-8")
    marker = "const glyphs ="
    replay = replay.replace(marker, plan + "\n" + marker, 1)
    html = (ASSETS / "index.html").read_text(encoding="utf-8")
    licence = (ASSETS / "DM-Sans-LICENSE.txt").read_text(encoding="utf-8").replace("--", "—")
    html = html.replace("/*STYLE*/", styles).replace("__EXPERIENCE__", data).replace("/*REPLAY*/", replay)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html + "\n<!--\n" + licence + "\n-->\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "resultats" / "trajectoires.json")
    parser.add_argument("--out", type=Path, default=ROOT / "demo-entrepot.html")
    args = parser.parse_args()
    export(args.results, args.out)
    print(args.out.resolve())
