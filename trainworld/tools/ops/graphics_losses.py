"""Count graphics losses per 1,000 plays across all devices. Pass the folder of daily counts."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def main(folder: Path) -> None:
    crashes = json.loads((folder / "crashes.json").read_text(encoding="utf-8"))
    playtime = json.loads((folder / "playtime.json").read_text(encoding="utf-8"))
    plays = Counter()
    for day in playtime["days"].values():
        for build, value in (day.get("builds") or {}).items():
            plays[build] += value.get("plays", 0) if isinstance(value, dict) else value

    counts = defaultdict(Counter)
    big = Counter()
    for day in crashes.get("days", crashes).values():
        for key, number in day.items():
            device, build, line = key.split("|", 2)
            if not line.startswith("graphics context"):
                continue
            phase = "start" if "start" in line else "running"
            # A step belongs to a save and cannot tell us whether this browser lost graphics before.
            mark = next((word for word in ("first", "again") if word in line), "unmarked")
            counts[build, device, phase][mark] += number
            if ", big" in line:
                big[build, device, phase] += number

    for build in sorted(set(plays) | {key[0] for key in counts}):
        print(f"{build}  {plays[build]} plays (all devices)")
        for device in ("computer", "phone"):
            for phase in ("running", "start"):
                rows = counts[build, device, phase]
                total = sum(rows.values())
                rate = f"{1000 * total / plays[build]:.2f}" if plays[build] else "n/a"
                print(f"  {device:8} {phase:7} {total:5}  first {rows['first']}  again {rows['again']}  "
                      f"unmarked {rows['unmarked']}  big {big[build, device, phase]}  per 1000 plays {rate}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
