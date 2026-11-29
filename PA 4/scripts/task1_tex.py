"""Append finished Task 1 conditions' scalar metrics to Local Reports/extra/data.tex (once per condition)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
cond = ROOT / "results" / "task1" / "conditions"
out = ROOT.parent / "Local Reports" / "extra" / "data.tex"
done_f = ROOT / "results" / "task1" / ".tex_done"
done = set(done_f.read_text().split()) if done_f.exists() else set()
esc = lambda s: str(s).replace("\\", "").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
def flat(d, p=""):
    for k, v in d.items():
        if isinstance(v, dict): yield from flat(v, f"{p}{k}.")
        elif isinstance(v, bool) or isinstance(v, (int, float, str)): yield f"{p}{k}", v
stage = sys.argv[1] if len(sys.argv) > 1 else ""
new = [d for d in sorted(cond.glob("*")) if (d / "metrics.json").exists() and d.name not in done]
with open(out, "a") as f:
    for d in new:
        m = json.load(open(d / "metrics.json"))
        f.write(f"\n% ---- Task 1 condition {d.name} (stage {stage})\n\\paragraph{{Task 1: {esc(d.name)}}}\n\\begin{{tabular}}{{ll}}\n")
        for k, v in flat(m):
            f.write(f"{esc(k)} & {esc(round(v, 5) if isinstance(v, float) else v)} \\\\\n")
        f.write("\\end{tabular}\n")
        done.add(d.name)
done_f.write_text("\n".join(sorted(done)))
print(f"appended {len(new)} conditions")
