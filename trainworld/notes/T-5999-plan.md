# T-5999 plan: Japan's other 40 packs take the new curve without rebuilding

## What the player will see

Nothing new until the job runs and the next publish ships it. Then Japan's 41 packs carry curve B (power 1.0, 10 km, no flat end), with no cut at prefecture lines. This is the same figure change the drafted 15-hour jp-all would have made, in about 2 h. This landing adds the script only; the queue job is added after it.

## Simplest model

- **The invariant.** A finished pack's gravity is always pack_gravity's solve of its own zones with the curve its config holds now. A curve change reaches a finished pack by re-solving it, never by rebuilding it.
- **Where the curve comes from.** The config: `build_city.CITIES[id]` `decay_pow`/`decay_km`, which is `DECAY_JP` for all 41 Japanese packs (`_japan_metro`, `_japan_zone`). No copy of 1.0/10 goes in the queue command.
- **How pack_gravity runs today.** Only through `simbin.run(ROOT, "pack_gravity", [...])`, which is `cargo run --release --features demand` with the manifest from `TW_SIM_DIR`. rebuildq sets `TW_SIM_DIR` to its frozen sim copy for every job ("sim/ frozen at ..."), so the job builds from the frozen sim with nothing added. The callers are build_city.add_gravity (from cells) and coarse_zones.py (res-9 packs; it refuses merged ones). No pipeline form runs `--keep-zones` today: T-1091 ran it by hand.
- **Home for step 1: a new `pipeline/regravity.py <id> ... [--threads N] [--packs DIR]`, about 40 lines.** For each id:
  - refuse an id with no fixed curve in its config (a borrowed or fitted curve is worked out at build time and can't be reproduced here);
  - `simbin.run(ROOT, "pack_gravity", [<packs>/<id>.json, <packs>/<id>.json, "--keep-zones", "--decay-pow", P, "--decay-km", K, "--threads", N])`;
  - then `read_pack.check_gravity(*load_pack(id, packs))`.
  - The loop runs inside `shared_lock.held("packs", "regravity", ROOT)`, the world run's packs lock. The join step then takes the lock itself. That is how rebuildq's `"locks": "own"` is meant to work.
  - Why not the other homes:
    - a `world_run.py step` only runs a script by name, so it would still need this script;
    - chain.py only sequences commands;
    - coarse_zones refuses merged packs and does a different job.
- **No staging folder.** pack_gravity already writes each pack through `.part` files and renames: the `.bin` first, then the `.json` (`bin/pack_gravity.rs`, after it reads the result back), which is `packio.write`'s order and the pipeline's one convention. A staging folder would still end in the same two renames, so it would add nothing.
- **If it crashes.** At worst one pack has its new `.bin` and old `.json`. rebuildq's default backup (`data/packs` hard-linked into `data/work/pre-T-5999/` before the job) holds the old pair, and renames leave those links untouched. Recovery: put that pack back from the backup, then run the job again; it gives the same result.
- **Readers of the header that might need a refresh: none.**
  - read_pack.check_gravity is the check itself and runs after each pack.
  - coarse_zones runs only at build time on res-9 packs; `--keep-zones` keeps any 4 km blocks.
  - everyday_rates' `everyday` block, merge_cells' merge and the routes are other header keys and arrays. `pack::with_gravity` replaces only `gravity` and the zone arrays, and `--keep-zones` keeps the zones, so the routes still fit.
  - joint_gravity, far_end and seams read the new curve, as the T-5548 table expects.
  - The market files are remade by the join's market step.
  - Gate verdicts (`gate_sha`) are kept for plan rows only. These are hand packs, and the join's own re-gate (`pack_gate --joint --since`) judges what the solve writes. So no separate gate is needed.

## One landing, about 40 min

From `agent_tokens.py stats`: Tooling has a median of 12 min. This is a 40-line script plus one builder run on one pack, and the task says about 45.

- `pipeline/regravity.py` as above. Its docstring names the rule it serves: a curve or flat-end change reaches finished packs.
- A `docs/code-map.md` line, and one sentence in `docs/demand-worldwide.md`'s T-1091 entry on how a curve change reaches finished packs.

## Files, tests, done

- `--files`: trainworld/pipeline/regravity.py, trainworld/docs/code-map.md, trainworld/docs/demand-worldwide.md
- Tests: no unit test. The script is a loop around pack_gravity, and check_gravity is its check.
- Done command a worker may run (checked with `worker_allowlist.py`: allowed for both runners):
  - `venv\Scripts\python.exe -m py_compile trainworld/pipeline/regravity.py`
  - then `venv\Scripts\python.exe -m ruff check trainworld/pipeline/regravity.py`
  - then `node trainworld/checks/gates.mjs --change feature`.
- At landing, the builder runs `regravity.py osh --packs <scratch copy of osh's pack>`. A worker may not run it: it writes packs and is not a read-only form.
  - Pass: the header has `decay_pow` 1.0 and `decay_km` 10, no `decay_flat_km`, the same zone count, the border factor unchanged, and check_gravity passes.
  - This is T-5548's header-check method on one more pack.

## The queue entry, added after landing (replaces the drafted jp-all in notes/T-5548/rebuildq-jobs.json)

```json
{"id": "jp-all", "task": "T-5999", "kind": "rebuild", "after": ["jp-test"],
 "what": "Japan's other 40 packs re-solved alone on their own zones with Japan's commute curve (T-5548 B), then the joint solve of all 41 with no cut, the market and a freeze: ships B, no cut and tyo's Izu Islands and Bonins together",
 "cmd": ["{py}", "-I", "trainworld/tools/chain.py",
  "{py}", "-I", "trainworld/pipeline/regravity.py", "spk", "fuk", "ngo", "osa", "hij", "sdj", "aom", "iwt", "akt", "ygt", "fks", "tcg", "gnm", "nig", "tym", "isk", "fki", "yns", "ngn", "szo", "shg", "wky", "ttr", "smn", "oky", "ymg", "tks", "kgw", "ehm", "kch", "sag", "ngs", "kmm", "oit", "mzk", "kgs", "oka", "kmk", "tkc", "osh", "--threads", "{cores}",
  "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "join", "--reseam", "--ids", "tyo,spk,fuk,ngo,osa,hij,sdj,aom,iwt,akt,ygt,fks,tcg,gnm,nig,tym,isk,fki,yns,ngn,szo,shg,wky,ttr,smn,oky,ymg,tks,kgw,ehm,kch,sag,ngs,kmm,oit,mzk,kgs,oka,kmk,tkc,osh", "--jobs", "{cores}"],
 "cores": 4, "min": 2, "writes": ["packs", "registry"], "locks": "own", "when": "night", "need_gb": 4, "est_min": 120,
 "note": "T-5548 'A cheaper jp-all'; check data/packs/<id>.json gravity decay_pow 1.0, decay_km 10, no decay_flat_km for all 41; a crash mid-regravity: restore from data/work/pre-T-5999/ and rerun"}
```

- Then run `rebuildq.py check`, which is the orchestrator's (refused to workers).
- Time: re-solving one pack takes seconds, the frozen-sim release build a few minutes if stale, and the JP join about 75-90 min with the market. Total about 2 h on 4 cores.
- No `hold`: her 12-09 yes covers the rest of Japan.

## Plan check

- simpler exists: the staging folder the brief asked for. pack_gravity already renames, and the job's backup covers the one remaining window. Otherwise VERDICT: simplest (one script on the existing pack_gravity path, the curve read from the config).
- Edit time ok: a pipeline script only; nothing a player waits on.
- Derived state: none. The header's curve is pack_gravity's output from the config, written by the one solver.
- Visible: as asked (B and no cut across Japan once the job runs and ships).
- Gaps:
  - The job holds no packs lock between regravity's end and the join's start (a few seconds). This matches the precedent jobs `t1933-us` and `t4876-seo`.
  - `curves/t314_loo.py` will read B as Japan's "own" curve. This was already noted in T-5548 and does not change here.

## Decisions (world data orch 13, 12-09)
1. No staging folder: pack_gravity's .part-then-rename writes plus the job's pre-T-5999 backup are enough.
2. The queue job runs `when: any` (her 12-09: world data uses its 6 cores by day too).
3. Land with `--change feature`.
