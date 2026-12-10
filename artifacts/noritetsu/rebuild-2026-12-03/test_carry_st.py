"""Synthetic check of carry_aliases (temp folder, no data): a gone station goes to a live station
on its own line before a nearer one on another line, then same name, nearest, neighbour."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, r"C:\Users\anita\projects\maps\noritetsu")
import build_model as bm  # noqa: E402

d = Path(tempfile.mkdtemp(dir=Path(__file__).parent))
prev_st = {
    "old7": {"n": "La Courneuve - 8 mai 1945", "x": 2.41077, "y": 48.92076, "l": ["L7"]},
    "plain": {"n": "Somewhere", "x": 2.5, "y": 48.9, "l": ["T9"]},
    "far": {"n": "Far", "x": 2.6, "y": 48.9, "l": ["T5"]},
    "f2": {"n": "Far2", "x": 2.61, "y": 48.9, "l": ["T5"]},
}
prev_lines = [{"id": "T5", "sections": [["far", "f2", 0.7, 0]], "display": ["far", "f2"]},
              {"id": "T5b", "sections": [["f2", "live5", 0.9, 0]], "display": ["f2", "live5"]}]
(d / "stations.json").write_text(json.dumps({"stations": prev_st}), encoding="utf-8")
(d / "aliases.json").write_text(json.dumps({"stations": {}, "lines": {}}), encoding="utf-8")
(d / "lines.json").write_text(json.dumps({"lines": prev_lines}), encoding="utf-8")
st = {
    "metro": {"n": "La Courneuve - 8 Mai 1945", "x": 2.41046, "y": 48.92087, "l": ["L7"]},
    "tram": {"n": "La Courneuve 8 Mai 1945", "x": 2.41077, "y": 48.92068, "l": ["T1"]},
    "nearplain": {"n": "Other", "x": 2.5005, "y": 48.9, "l": ["T2"]},
    "live5": {"n": "Live five", "x": 2.63, "y": 48.9, "l": ["T5b"]},
}
logs = []
al = bm.carry_aliases(d, st, {}, logs.append)
print("\n".join(logs))
want = {"old7": "metro", "plain": "nearplain", "far": "live5", "f2": "live5"}
print(al)
print("OK" if al == want else f"FAIL want {want}")
