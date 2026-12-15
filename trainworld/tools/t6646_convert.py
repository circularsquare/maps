"""One-shot L5 queue conversion. Check first, then --apply on paused main only."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import progress
import rebuildq
import shared_lock
import twpaths

WORLD = "trainworld/pipeline/world_run.py"
DROP = {"t2106-ph", "t2106-ph-plan"}
TREE = twpaths.tree()
read = shared_lock.read_json


def origins(job, rows, path, names):
    moves = read(TREE.parent / path)
    if not moves.keys() <= set(names.split(",")):
        raise SystemExit(f"{path}: origin outside the job")
    if job["id"] != "t4366-origins":
        for cid, xy in moves.items():
            if rows[cid]["origin"] != xy:
                raise SystemExit(f"{cid}: origin still needs a plan edit")
        print(f"{job['id']}: origins verified in the plan: {len(moves)}")
        return
    for cid, xy in moves.items():
        spec = f"trainworld/notes/T-4366/{cid}.json"
        edit = read(TREE.parent / spec)
        if edit["set"] != {cid: {"origin": xy}} or edit["iso"] not in rows[cid]["units"]:
            raise SystemExit(f"{spec}: wrong centre or country")
        jid = f"t4366-{cid}-plan"
        yield dict(id=jid, task=job["task"], what=edit["why"], cores=1, writes=["plan"],
                   hold=job["hold"], after=job.get("after", []),
                   cmd=["{py}", "-I", "trainworld/notes/T-3688/kit/plan_edit.py", spec, "--go"])
        job["after"] = [jid]
        print(f"{jid}: verified {cid} origin, added held plan edit")


def convert(queue, state, plan):
    rows = {r["id"]: r for r in plan["metros"]}
    done = {jid for jid, rec in state["jobs"].items() if rec.get("status") == "done"}
    jobs = []
    converted = dropped = 0
    for job in queue["jobs"]:
        jid, cmd = job["id"], job["cmd"]
        if jid in done or jid in DROP:
            dropped += 1
            continue
        job["after"] = [a for a in job.get("after", []) if a not in done]
        if not job["after"]:
            del job["after"]
        if job.get("again_after") in done:
            del job["again_after"]
        if jid in ("t1933-us", "t4876-seo"):
            names = ",".join(job.pop("rows"))
            if names != cmd[cmd.index("--ids") + 1]:
                raise SystemExit(f"{jid}: chain and rows disagree")
            job["backup"] = False
            job["note"] += "\nHand-built rows now configured in the world plan. See notes/T-4876.md."
            job["cmd"] = ["{py}", "-I", WORLD, "rebuild", job["task"], names, "--jobs", "{cores}"]
        elif jid == "t4065-pull":
            if cmd[2:5] != [WORLD, "step", "light_pass"]:
                raise SystemExit(f"{jid}: expected light_pass")
            job["cmd"] = [cmd[0], "trainworld/pipeline/light_pass.py", *cmd[5:]]
        elif cmd[2:4] == [WORLD, "run"]:
            opts = rebuildq.world_run.parse(cmd[4:])
            if set(opts) - {"rows", "rebuild", "jobs", "port", "origins", "no_join"}:
                raise SystemExit(f"{jid}: unexpected flags")
            if "origins" in opts:
                jobs.extend(origins(job, rows, opts["origins"], opts["rows"]))
            # The task owning the queue entry can differ from the tag used to resume a build.
            tag = opts.get("rebuild", job["task"])
            kind = "build" if opts.get("no_join") else "rebuild"
            job["cmd"] = [*cmd[:3], kind, tag, opts["rows"], "--jobs", opts["jobs"]]
        elif jid == "t6263-id-nocut":
            names = cmd[cmd.index("--ids") + 1]
            job["cmd"] = [*cmd[:3], "solve", job["task"], names, "--jobs", "{cores}"]
            job["what"] = job["what"].replace(" (join --reseam, --merged-solve, no rebuild)", "")
        else:
            if WORLD in cmd or "trainworld/tools/chain.py" in cmd:
                raise SystemExit(f"{jid}: unexpected command")
            jobs.append(job)
            continue
        converted += 1
        jobs.append(job)
    print(f"{converted} converted, {dropped} dropped ({dropped - len(DROP)} done and {sorted(DROP)}), "
          f"{sum(bool(j.get('hold')) for j in jobs)} held")
    return dict(queue, jobs=jobs)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--apply", action="store_true")
    apply = parser.parse_args().apply
    if apply and (not twpaths.is_main(TREE) or twpaths.worker_run()):
        raise SystemExit("apply only on main")
    main_tw = twpaths.maps() / "trainworld"
    folder = main_tw / "data/work/rebuildq"
    path = TREE / "notes/rebuildq.json"
    original = path.read_bytes()
    queue, state = json.loads(original), read(folder / "state.json")
    if any(r.get("status") == "running" for r in state["jobs"].values()):
        raise SystemExit("wait for running jobs")
    plan = main_tw / "pipeline/world_plan.json"
    plan_bytes = plan.read_bytes()
    candidate = convert(queue, state, json.loads(plan_bytes))
    text = json.dumps(candidate, indent=2, ensure_ascii=False) + "\n"
    # Check failed entries too. The live state would hide them from the unfinished-job checks.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "trainworld"
        (root / "pipeline").mkdir(parents=True)
        (root / "pipeline/world_plan.json").write_bytes(plan_bytes)
        (root / "app/src/game").mkdir(parents=True)
        for rel in ("app/src/game/registry.json", "app/src/game/realms.json"):
            shutil.copyfile(TREE / rel, root / rel)
        (root / "data/work/rebuildq").mkdir(parents=True)
        (root / "data/work/rebuildq/state.json").write_text('{"jobs": {}}', encoding="utf-8")
        (root / "notes").mkdir()
        (root / "notes/rebuildq.json").write_text(text, encoding="utf-8")
        with patch.object(twpaths, "main", return_value=root), patch.object(twpaths, "maps", return_value=TREE.parent), \
                progress.Progress(f"checking {len(candidate['jobs'])} jobs"):
            if rebuildq.check():
                raise SystemExit(1)
    if apply:
        if (not (folder / "STOP").is_file() or read(folder / "state.json") != state
                or path.read_bytes() != original or plan.read_bytes() != plan_bytes):
            raise SystemExit("runner not paused or inputs changed")
        shared_lock.write_atomic(path, text)
        print("converted queue installed")


if __name__ == "__main__":
    main()
