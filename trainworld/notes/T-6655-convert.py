"""Preview with --check <queue-copy.json>. Run without arguments once landed and paused."""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rebuildq  # noqa: E402
import tasks  # noqa: E402


def convert(data, st, view):
    changed = 0
    dropped, missing = [], []
    for job in data.get("jobs", []):
        text = job.get("hold")
        if not isinstance(text, str):
            continue
        tokens = re.findall(r"\b(?:T-[0-9]+|a-[0-9-]+|v[0-9.]+)\b", text)
        ids = list(dict.fromkeys(t for t in tokens if tasks.wait_item(t, view)[0] != "phrase"))
        if ids:
            job["hold"] = dict(until=ids, why=text)
            changed += 1
        elif (job["id"] == "t4876-ank-tr" and job.get("folded_into") == "t4562-ankara"
              and text.startswith("rides t4562-ankara,")):
            del job["hold"]
            dropped.append(f"{job['id']} hold (folded_into {job['folded_into']})")
        else:
            missing.append(job["id"])
    if missing:
        raise SystemExit("Refused, no wait id in hold for " + ", ".join(missing))
    return changed, dropped


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, metavar="QUEUE_COPY")
    args = parser.parse_args()
    if args.check:
        root = tasks.Root(str(Path(__file__).resolve().parents[1]))
        view = tasks.ends_of(root, queue_rows=[], heads={})
        count, dropped = convert(rebuildq.shared_lock.read_json(args.check), None, view)
        print(f"Would convert {count} holds")
    else:
        count, dropped = rebuildq.change(convert, edit=True)
        print(f"Converted {count} holds")
    for item in dropped:
        print("Would drop" if args.check else "Dropped", item)
