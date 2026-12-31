"""Compare riders on the same networks built from two data freezes. Run in the main maps tree."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops"))
import snap8800  # noqa: E402
import freeze  # noqa: E402
import shared_lock  # noqa: E402
import win_pin  # noqa: E402

ART = freeze.MAPS / "artifacts/trainworld"
BENCH = freeze.ROOT / "tools/perf_bench.mjs"


class Save(NamedTuple):
    key: str
    path: Path
    title: str


def pick_saves(old, new, extras, limit):
    before, after = (freeze.game_entries(p, ("registry.json",))["registry.json"] for p in (old, new))
    countries = {reg[z]["country"] for z in freeze.changed_zones(old, new)
                 for reg in (before, after) if z in reg and reg[z].get("country")}
    starts = {p.stem: p for p in sorted((old / "packs/real").glob("*.save"))}
    import realconfig
    networks = {z: before.get(z) or realconfig.entry(z) for z in starts}
    eligible = [z for z in starts if networks[z].get("country") in countries]
    eligible.sort(key=lambda z: -starts[z].stat().st_size)

    def real(z):
        # The bench reserves its own names.
        return Save(f"real-{z}", starts[z], f"{networks[z]['name']} (real start)")

    candidates = [real(z) for z in eligible]
    selected = candidates[:limit]
    for item in extras:
        key, eq, path = item.partition("=")
        if eq:
            save = Save(key, Path(path).resolve(), key)
            if not save.path.is_file():
                sys.exit(f"missing save {save.path}")
        elif key in starts:
            save = real(key)
            if save in selected:
                continue
        else:
            sys.exit(f"no real start {key} in {old.name}")
        if any(s.key == save.key for s in selected):
            sys.exit(f"duplicate save key {save.key}")
        selected.append(save)
    if selected:
        result = subprocess.run(["node", BENCH, "check-keys", *(s.key for s in selected)],
                                creationflags=snap8800.CREATE_NO_WINDOW)
        if result.returncode:
            sys.exit("save key check failed before building")
    return selected, [s.title for s in candidates[limit:] if s not in selected]


def remove_dist(dist):
    if dist.exists():
        shutil.rmtree(dist)


def build_both(old, new, dists, cleanup):
    lock = freeze.ROOT / "data/work/snapbuild.lock"
    owner = snap8800.take_lock(lock)
    if owner:
        sys.exit(f"{lock} held by pid {owner.get('pid')}")
    with ExitStack() as stack:
        stack.callback(lock.unlink, missing_ok=True)
        granted, claimed = snap8800.claim_cores(name="riders")
        if not granted:
            sys.exit("no cores for riders builds")
        if claimed:
            stack.callback(snap8800.release_cores, "riders")
            win_pin.pin_self()
            win_pin.tie()
            stack.callback(win_pin.untie)
        for key, value in snap8800.build_env(granted).items():
            if os.environ.get(key) == value:
                continue
            if key in os.environ:
                stack.callback(os.environ.__setitem__, key, os.environ[key])
            else:
                stack.callback(os.environ.pop, key, None)
            os.environ[key] = value
        commits = set()
        for path, dist in zip((old, new), dists):
            if cleanup is not None:
                cleanup.callback(remove_dist, dist)
            # Interrupts must unwind freeze.build's finally before we release .tw-snap.
            freeze.build(path, freeze.MAPS / ".tw-snap", dist, for_check=True)
            info = json.loads((dist / "frozen.json").read_text(encoding="utf-8"))
            commits.add(info["commit"])
        if len(commits) != 1 or not all(commits):
            sys.exit("cannot confirm the same .tw-snap commit for both builds")
        return commits.pop()


def run_bench(dist, saves):
    label = f"riders-{dist.parents[1].name}-{dist.parent.name}"
    items = ",".join(f"{s.key}={s.path}" for s in saves)
    subprocess.run(["node", BENCH, "run", dist, "--label", label, "--saves", items, "--no-ledger"],
                   check=True, creationflags=snap8800.CREATE_NO_WINDOW)
    runs = ART / "perfbench/runs"
    return {s.key: json.loads((runs / f"{label}-{s.key}-1.json").read_text(encoding="utf-8")) for s in saves}


def compare(old, new):
    failures = []
    for side, rec in (("Old", old), ("New", new)):
        if rec.get("failed"):
            failures.append(f"{side} failed: {rec['failed']}")
        elif None in rec["riders"].values():
            failures.append(f"{side} failed: trip total not read")
    if failures:
        return failures
    a, b = old["riders"], new["riders"]
    x, y = a["railTripsPerDay"], b["railTripsPerDay"]

    def percent(u, v):
        if u is None or v is None:
            return ""
        return f"{(v - u) / u:+.1%}" if u else "from zero" if v else "same"

    def count(n):
        return "not read" if n is None else f"{n:,}"

    lines = [f"rail trips a day {x:,} -> {y:,} ({percent(x, y)})"]
    both, single, unread = [], [], []
    for key in sorted(a["byId"].keys() | b["byId"].keys()):
        name, u = a["byId"].get(key, ("", 0))
        other, v = b["byId"].get(key, ("", 0))
        if u is None or v is None:
            unread.append((None, name or other, u, v))
        elif u != v:
            (both if u and v else single).append((abs(v - u), name or other, u, v))
    for heading, rows in (("Lines that moved most", sorted(both, reverse=True)[:10]),
                          ("Not running in one of the two", sorted(single, reverse=True)),
                          ("Missing line counts", unread)):
        if not rows:
            continue
        lines.extend(["", f"### {heading}", "", "| line | riders a day | change |", "|---|---:|---:|"])
        for _, name, u, v in rows:
            star = r" \*" if freeze.movement(u, v)[1] else ""
            name = " ".join(name.splitlines()).replace("|", r"\|")
            lines.append(f"| {name}{star} | {count(u)} -> {count(v)} | {percent(u, v)} |")
        if rows is not unread:
            lines.extend(["", rf"\* moved more than {freeze.MOVED_BAR:.0%}"])
    return lines


def write_md(old, new, baseline, warning, commit, minutes, saves, skipped, before, after):
    lines = [f"# Riders on real networks: {new.name} against {baseline}", "",
             f"Old freeze {old.name} · New freeze {new.name} · .tw-snap {commit} · {minutes:.1f} minutes"]
    if warning:
        lines.extend(["", f"**Warning** {warning}"])
    for path in (old, new):
        carried = freeze.read_manifest(path).get("carried")
        if carried:
            lines.extend(["", f"Carried in {path.name}, absent from the build: {', '.join(sorted(carried))}"])
    if skipped:
        lines.extend(["", f"Not run: {', '.join(skipped)}"])
    for s in saves:
        lines.extend(["", f"## {s.title}", "", *compare(before[s.key], after[s.key])])
    report = ART / "review" / f"riders-{new.name}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stamp", nargs="?")
    parser.add_argument("--against")
    parser.add_argument("--saves", type=lambda s: s.split(","), default=[])
    parser.add_argument("--max", type=int, default=6)
    parser.add_argument("--keep-dists", action="store_true")
    args = parser.parse_args(argv)
    if args.max < 0:
        parser.error("--max must be at least zero")
    new = freeze.pick(freeze.ROOT, args.stamp)
    channels, published, warning = freeze.published()
    old = freeze.pick(freeze.ROOT, args.against) if args.against else published
    if not old:
        sys.exit(f"{warning}. Supply --against <stamp>")
    if old == new:
        sys.exit(f"same freeze {new.name} twice. Supply a different --against <stamp>")
    if old != published:
        warning = ""
    if warning:
        print(warning, file=sys.stderr)
    baseline = next((f"{name} {prefix}" for name, (prefix, path) in channels.items() if path == old), old.name)
    saves, skipped = pick_saves(old, new, args.saves, args.max)
    if not saves:
        print("No saves to run. Nothing built.")
        return
    start = time.monotonic()
    dists = [ART / "riders" / new.name / side / "dist" for side in ("old", "new")]
    # A second check of this stamp would overwrite the first one's dists and bench records.
    with shared_lock.held(f"riders-{new.name}", "comparing riders"), ExitStack() as cleanup:
        commit = build_both(old, new, dists, None if args.keep_dists else cleanup)

        def fingerprints():
            return [hashlib.sha256(s.path.read_bytes()).digest() for s in saves]

        original = fingerprints()
        before, after = (run_bench(d, saves) for d in dists)
        if fingerprints() != original:
            sys.exit("save changed during comparison")
        print(write_md(old, new, baseline, warning, commit, (time.monotonic() - start) / 60,
                       saves, skipped, before, after))


if __name__ == "__main__":
    main()
