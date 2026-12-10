"""Synthetic check of carry_line_aliases (temp folder, no data)."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, r"C:\Users\anita\projects\maps\noritetsu")
import build_model as bm  # noqa: E402

d = Path(tempfile.mkdtemp(dir=Path(__file__).parent))
prev_lines = [
    {"id": "m1", "name": "Tram 1", "src": "osm", "km": 5, "service": False,
     "sections": [["a", "b", 1, 0], ["b", "c", 1, 1], ["c", "d", 1, 2]]},
    {"id": "m2", "name": "Tram 2", "src": "osm", "km": 3, "service": False,
     "sections": [["x", "y", 1, 3]]},
    {"id": "keep", "name": "Kept", "src": "osm", "km": 3, "service": False,
     "sections": [["p", "q", 1, 4]]},
    {"id": "gone", "name": "Nothing shared", "src": "osm", "km": 3, "service": False,
     "sections": [["u", "v", 1, 5]]},
]
(d / "lines.json").write_text(json.dumps({"lines": prev_lines}), encoding="utf-8")
# an older alias: m0 -> m2 (m2 now gone too); twin -> m1
(d / "aliases.json").write_text(json.dumps({"stations": {}, "lines": {"m0": "m2", "old1": "m1"}}),
                                encoding="utf-8")
new = [
    {"id": "m9", "name": "Tram 1", "km": 5, "service": False,
     "sections": [["a", "b", 1], ["b", "c", 1], ["c", "D2", 1]]},
    {"id": "m8", "name": "Tram 2", "km": 3, "service": False, "sections": [["x", "y", 1]]},
    {"id": "keep", "name": "Kept", "km": 3, "service": False, "sections": [["p", "q", 1]]},
    {"id": "other", "name": "Other", "km": 9, "service": False, "sections": [["b", "c", 1]]},
]
logs = []
al = bm.carry_line_aliases(d, new, {"twin": "m9"}, {"d": "D2"}, logs.append)
print("\n".join(logs))
want = {"twin": "m9", "m1": "m9", "m2": "m8", "m0": "m8", "old1": "m9"}
print(al)
print("OK" if al == want else f"FAIL want {want}")
