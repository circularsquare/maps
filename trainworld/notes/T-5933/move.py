"""One-off T-5933 data move: move data/work/res9 and pair files to data/built/res9 and data/built/pairs.

    python -I trainworld/notes/T-5933/move.py [--dry] [--root <trainworld dir>]   # counts only, read-only
    python -I trainworld/notes/T-5933/move.py --go                                # run by rebuildq t5933-move

Deleted when T-5933 closes.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

TW = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TW / "pipeline"))
import built_dirs  # noqa: E402


def _dir_stats(d):
    if not d.is_dir():
        return 0, 0
    n, b = 0, 0
    for p in d.rglob("*"):
        if p.is_file():
            n += 1
            b += p.stat().st_size
    return n, b


def _pair_files(work):
    if not work.is_dir():
        return []
    seen, out = set(), []
    for pat in built_dirs.PAIR_GLOBS:
        if pat == "pair_files.index.json":
            continue
        for p in sorted(work.glob(pat)):
            if p.is_file() and p not in seen:
                seen.add(p)
                out.append(p)
    idx = work / "pair_files.index.json"
    if idx.is_file():
        out.append(idx)  # always last so a partial move keeps the guard armed
    return out


def _plan_tree(base):
    work = base / "data/work"
    res9_src, res9_dst = work / "res9", base / built_dirs.RES9
    pairs_dst = base / built_dirs.PAIRS
    pairs = _pair_files(work)
    retired_src = work / "retired"
    retired_dst = pairs_dst / "retired"
    return res9_src, res9_dst, pairs, pairs_dst, retired_src, retired_dst


def _check_collisions(src_dir, dst_dir):
    bad = []
    if src_dir.is_dir() and dst_dir.exists():
        for p in src_dir.rglob("*"):
            if p.is_file():
                q = dst_dir / p.relative_to(src_dir)
                if q.exists():
                    bad.append(str(q))
    return bad


def _move_dir(src, dst):
    if not src.is_dir():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.rename(src, dst)
        return
    for p in sorted(src.rglob("*")):
        if p.is_file():
            q = dst / p.relative_to(src)
            q.parent.mkdir(parents=True, exist_ok=True)
            os.rename(p, q)
    for d in sorted((x for x in src.rglob("*") if x.is_dir()), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()
    if not any(src.iterdir()):
        src.rmdir()


def _move_pairs(files, dst):
    if not files:
        return
    dst.mkdir(parents=True, exist_ok=True)
    for p in files:
        os.rename(p, dst / p.name)


def _summarize(label, res9_src, pairs, retired_src):
    rn, rb = _dir_stats(res9_src)
    pn, pb = len(pairs), sum(p.stat().st_size for p in pairs)
    tn, tb = _dir_stats(retired_src)
    print(f"{label}: res9 {rn} files ({rb / 1e6:.1f} MB), pairs {pn} files ({pb / 1e6:.1f} MB)"
          + (f", retired {tn} files ({tb / 1e6:.1f} MB)" if tn else ""), flush=True)
    return rn + pn + tn


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--go", action="store_true", help="perform the move (requires REBUILDQ_JOB)")
    ap.add_argument("--dry", action="store_true", help="print counts only, write nothing (default)")
    ap.add_argument("--root", default=str(TW), help="trainworld tree root (default: this tree)")
    a = ap.parse_args(argv)
    if a.go and a.dry:
        sys.exit("pass --go or --dry, not both")
    if a.go and not os.environ.get("REBUILDQ_JOB"):
        sys.exit("refusing --go without REBUILDQ_JOB (must run under the rebuildq packs lock)")

    root = Path(a.root).resolve()
    live = _plan_tree(root)
    solve_dir = root / "data/built/solve"
    passed_stages, drop_stages = [], []
    if solve_dir.is_dir():
        for d in sorted(solve_dir.iterdir()):
            if not (d.is_dir() and (d / "tree").is_dir()):
                continue
            try:
                state = json.loads((d / "stage.json").read_text(encoding="utf-8")).get("state")
            except (OSError, ValueError, AttributeError):
                state = None
            if state == "passed":
                passed_stages.append(d)
            elif state in ("staged", "solved"):
                drop_stages.append(d)
    backups = []
    work = root / "data/work"
    if work.is_dir():
        for sd in sorted(work.glob("pre-*/*")):
            if sd.is_dir():
                plan = _plan_tree(sd)
                if plan[0].is_dir() or plan[2] or plan[4].is_dir():
                    backups.append((sd, plan))

    print(f"root: {root} ({'GO' if a.go else 'DRY'})", flush=True)
    print("before:", flush=True)
    _summarize("  live", live[0], live[2], live[4])
    print(f"  live solve stages with tree/ to drop (staged/solved): {len(drop_stages)}"
          + (f" ({', '.join(d.name for d in drop_stages)})" if drop_stages else ""), flush=True)
    for sd, plan in backups:
        _summarize(f"  backup {sd.relative_to(work)}", plan[0], plan[2], plan[4])

    if passed_stages:
        sys.exit("refusing to move: passed solve stage(s) still have tree/ ("
                 + ", ".join(d.name for d in passed_stages)
                 + "); let world_run finish its swap first")

    collisions = []
    for plan in (live, *(p for _, p in backups)):
        res9_src, res9_dst, pairs, pairs_dst, retired_src, retired_dst = plan
        collisions += _check_collisions(res9_src, res9_dst)
        collisions += [str(pairs_dst / p.name) for p in pairs if (pairs_dst / p.name).exists()]
        collisions += _check_collisions(retired_src, retired_dst)
    if collisions:
        sys.exit(f"destination already exists ({len(collisions)} files): " + ", ".join(collisions[:10]))

    if not a.go:
        return

    _move_dir(live[0], live[1])
    _move_dir(live[4], live[5])
    _move_pairs(live[2], live[3])
    for d in drop_stages:
        shutil.rmtree(d)
    for _, plan in backups:
        _move_dir(plan[0], plan[1])
        _move_dir(plan[4], plan[5])
        _move_pairs(plan[2], plan[3])

    print("after:", flush=True)
    rn, rb = _dir_stats(live[1])
    pn, pb = _dir_stats(live[3])
    print(f"  live data/built/res9: {rn} files ({rb / 1e6:.1f} MB)", flush=True)
    print(f"  live data/built/pairs: {pn} files ({pb / 1e6:.1f} MB)", flush=True)
    left = _summarize("  live data/work remaining", *_plan_tree(root)[0:1], _plan_tree(root)[2], _plan_tree(root)[4])
    if left:
        sys.exit(f"{left} files still in data/work after move")


if __name__ == "__main__":
    main()
