# realsave: every line "not running: edges [], stops []" (diag, 12-13)

Read-only. Nothing built or run. Logs: artifacts/trainworld/scratch/t6434/out/auto_chg.log (t6434 tree exe, 21:46,
tree head c070c7008 = master up to 8a5ee44f2) and out-master/auto_chg.log (main target exe, 21:55, includes a404df26b).
Both fail alike, so a404df26b (21:41) is not the cause.

## Premise
realsave sets 23 lines (all `set_line` ok), but after `TrackWorld::new` / `reload` every line has
`svc.lines[id].running == false`, and realsave's diagnostic (realsave.rs:696-698) lists no unbuilt edge or stop.

## What sets running false with nothing listed
- service/build.rs:403-454 `build_line`: `running = net.line_constructed(l)`; `ls.running` stays false also when the
  cycle input or either run fails to build (`ls.ok` false).
- net/paths.rs:148 `line_constructed` = every path entry built (`entry_built`, compile.rs:288, also no planned rec)
  AND `back_built(l)` AND every stop built AND `stop_platforms_built`.
- realsave's diagnostic checks only `edge_ok && edge_built` and `node_ok && station_built`, so it is blind to
  `back_built`, planned recs and blueprint platforms.
- paths.rs:218 `back_built`: `line_runs_once(l) || line_back[l].is_some_and(built)`. A two-way line with
  `line_back == None` is never constructed. Since 27c774175 (12-08, T-5665) there is no derived fallback.
- realsave writes every line with `back: None` and `legacy_ends: vec![]` (realsave.rs:348, :466), and the network
  has no crossovers (T-6340-diag2: "fresh networks with no automatic crossovers").
- world/load.rs:61-108: `keep_backs` stores a partner return only if `check_route_with` passes, and the writer pass
  stores one only when `line_gap(...)` is none, or `CycleInput::on_track` routes a cycle whose path and stops equal the
  saved ones (load.rs:96-104, rule from 5c270fc9b 12-08, T-5671).
- invariants.rs:138-155 `gap_with_ends`: the turn from the outward path onto the partner track at an end is a gap
  unless a crossover joins them (`steps_on`) or the end is in `legacy_ends`. With no crossovers and no legacy ends,
  every two-way line gets a gap at both ends: no return is kept, `back_built` is false, so the line is not running.
  This fits all 23 lines failing with nothing listed. (Guess, strong. Not run.)

## Which commit
No realsave run that ran lines was logged after 11-29. The 41 real packs in data/packs/real are dated 11-29 13:04,
the last good logs are t3935 (11-21), and a search of logs from the last 6 days finds only the two failing ones.
So the window is 11-29 to 12-13, not just today. Today's commits listed in the report (T-6431, T-6439, T-6433,
T-6437, T-6449, T-6438) are unlikely: they touch drawing, push and lengthening, not the return check.
- Most likely: 5579a239e (12-06, T-5414 "strict full-cycle track routing with Option A pre-v0.5 load mend"), together
  with 5c270fc9b (12-08, "Lines keep only stored returns ... a line loaded with no return gets one from the line
  writer only when its saved path and stops stay as they were") and 27c774175 (12-08, back_built reads only the
  stored return). Strict routing makes a crossover-less turnback a gap. Old saves are covered by the pre-v0.5 mend
  and, since f1fc40b25 (12-12), by `legacy_ends`. realsave writes at the current save level, so neither runs for it.
- realsave.rs was only edited for new fields in that window (fe2f9bc38, f1fc40b25, ff5c5ffdc) and never taught to lay
  turnbacks or set legacy ends.

## Game
- Shipped real-network starts: not through this path. The packs are 11-29 bytes with no level in the header, so a new
  game loads them at level 0 and the old-save mend runs (T-6335, c074a2932). The T-6330/T-6336 probes measure that
  path (about 1,714 of 1,838 lines running). Players do not see this bug today.
- Any rebuilt pack would be affected. Since T-6335 the pack writers stamp the current save level, so a pack rebuilt
  with today's realsave loads with no mend and 0 lines running (the gamesave already says "fleet 0 cars"). Do not ship
  the T-6434 Chengdu rebuild until this is fixed.

## Smallest check
1. On master, one temporary eprintln at realsave.rs:698 printing, per line: `w.svc.lines[id].ok`,
   `w.net.line_back[id].is_some()`, `w.net.line_constructed(id)`, and
   `w.net.line_gap(w.net.line_runs(id), w.net.line_path(id), &w.net.back_path(id).unwrap_or_default(), &[])`.
   Then one realsave build on Chengdu (chg). Expected if right: ok=true, back=None, gap at (0, last) for each line.
   Note: both out dirs' inputs were overwritten by realauto's second "drop all 23" pass (chg_real_geom.json now has
   0 lines), so first re-run net, geom and corridors (or realauto with no drop list) into a fresh REALNET_OUT.
2. To date it: build realsave at 5579a239e^ and at 5579a239e on the same chg inputs, expecting lines to run before and
   0 after. Older realsave may not read today's corridor JSON, so check 1 comes first.
- Fix direction (guess): realsave gives each two-way line `legacy_ends` at its two end stations (as the old-save mend
  does, f1fc40b25), or lays turnback crossovers through the game's shared placement (mend.rs, 9e505dfcf), then
  reloads. Also make the realsave diagnostic print the back and gap state, so this can't hide again.
