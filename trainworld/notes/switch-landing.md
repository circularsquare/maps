# Landing the switch (tree t7790)

Written 2026-12-27 03:00 from code, logs and notes; nothing here was run. **[?]** = not confirmed in the code. "est." = a guess; other times are from logs.
"The switch" is the new rule for long trips, at home and abroad (T-7790, T-7933, T-7939, T-7940, T-7955, T-7796), plus holidays shown as a purpose of their own (T-7842). Code and world data change together:
between the merge (step 6) and the sync (step 10), master's code meets master's old data and **the market (all long trips) can't open** in a page run from master. 8800 is not affected (section 3).

Run everything from `C:/Users/anita/projects/maps` in Bash. `PY` = `venv/Scripts/python.exe`, `T` = `C:/Users/anita/projects/maps/.tw-trees/t7790`, `R` = `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7600/rows` (its `report.md` has the proofs).
No forced git commands: they are refused here, and so is getting round a refusal. A step that gives something else than its "go on": stop and tell the orchestrator.
Who: the landing agent may commit only through `finish`. Steps marked **(orch)** are the orchestrator's; worker allowlists also refuse `git checkout` and `git revert`.

## 1. Before

**The tree.** All of these, else don't start:
- T-7842 landing 3 is finished (12-27 03:00: review PASS, full run 1,765, 501 pipeline tests, held saves 0 failures; its note says so). A copy of the tree's state: artifacts/trainworld/scratch/t7842/landing3.
- **Solve work** (notes/T-7600-plan.md, "Done when" 5: New York, Tokyo, Saudi Arabia, `demand_mem.exe` with `TW_GAME_JSON=$T/trainworld/app/src/game`). No result found. Over 15% more served zone pairs in any set: stop and ask. That note says rows/5-final; use the tree's own files (6-abroad).
- **The home refit** (notes/T-7600-joint.md step 5, numbers L and W). No record found. The orchestrator says whether it is done or not needed. If it moves L or W, the rows, the border numbers and every expected hash below change.
- The counts of section 6 "T-7842" are **dropped** (orchestrator, 12-27): the third weight was counted on the players' build on 12-26 (+0.86 G typical, +56 G big, accepted), and landing 2's old numbers equal the bit in the tree. No "without" build is made.

**Nobody else.** From step 5 to step 10 no other landing and no world-data work. T-7929 is in (362a8556b); T-7970, T-7989, T-7981 and T-7336 land before step 1 or wait until after step 10.
A merge window (`node trainworld/checks/agent-tree.mjs hold t7790 "the switch" --minutes 120`) holds others back only until this tree lands, and the sync refuses while one is open. So after step 6 only the orchestrator's word holds them.
World queue empty: `PY trainworld/tools/rebuildq.py status`, then `pause` if a runner is on (don't kill it). World data has said it holds from the orchestrator's word and runs nothing 04:00-08:00.

**Other trees while the market is shut** (steps 6 to 10, about 20 min):
- Trees not rebased keep old code with old rows and go on working. They ignore the new `hol` numbers in the zone files. (Master's sim and workers have no reader of `hol`; market_check does, see step 2.)
- Breaks: any tree made or rebased in that time, and any page, smoke or figures run from the main tree. t7989 measures on master: no main-tree page from it then. The `twdemand` page on 8800 runs main-tree code and may fail **[?]**.
- After step 10 every open tree rebases to get code and rows together.

**The last build before the switch** (any time before step 5; orch). Commit = master just before step 6, freeze = **20261226-170549** (matches master's rows, 4,944 zones, publishable).
1. `PY -I trainworld/pipeline/freeze.py keep 20261226-170549 "last before the long trips switch"`. Done 02:58.
2. `PY trainworld/tools/ops/snap8800.py <commit> 20261226-170549 --log <scratch>/snap-before.log`: 3 min if that WASM is stored, about 15 if not. This is also what 8800 shows during the landing. Refuses a commit whose sim hasn't passed the full Rust tests.
3. `PY -I trainworld/pipeline/freeze.py build 20261226-170549 --check --tree C:/Users/anita/projects/maps/.tw-snap --out C:/Users/anita/projects/maps/artifacts/trainworld/riders/20261226-170549-before-switch/dist`: a few min (est.), about 480 MB (packs are hard links; 115 GB free). A check build, can't be published. Keep it until T-7581 landing 19 has compared trips against it. **Done 09:09, from bd0f8786b.**

**The state to save.** The 47 old zone files: `$R/hol-old` (same bytes and times as data/packs now and as the freeze; checked on two). Old rows and registry: `$R/0-before`, and the freeze's `game/` folder.
Copy to `<scratch>/switch-undo/`: `trainworld/tools/fitboard/fit.json` (has uncommitted changes, so git doesn't have it) and `trainworld/data/work/market_rows.json` and `market_rows.inputs.json`.

## 2. The steps

**1. Backup is good.** `PY trainworld/tools/handoff.py status --world`: go on when the backup line says "last good 04:00 today". It took 9 min on 12-26, 15 on 12-25. Drive's sign-in lapsed 12-26, so a disk-only copy is expected: also look that `C:/Users/anita/backups/trainworld/status.json` has today's `when`.

**2. New zone files in.** `python $R/work/holswap.py put-new`, seconds. Writes 47 `.market.json` in data/packs (17 countries). Go on: "hol-new same bytes and times: 47 of 47", exit 0. Stop: "neither old nor new, not touched" (someone changed one). From here master's `market_check.py` fails for these 47 until step 6: expected.

**3. Measure the 17 countries now, not while the market is shut.** `OMP_NUM_THREADS=6 PY trainworld/pipeline/fit_board.py refresh` (no -I: it can't run with it), in the background with a log, after `python cores.py claim 6 fit-refresh --pid <pid> "fit board for the switch"`.
Writes fit.json. Without this, step 9's freeze does it with the market shut. On 12-26 16 of the 17 took 63 min (2 cores, by world data's word); on 6 cores about 25-30 min (est.; memory grows with the threads). Go on: `RESULT {"fit_held": [...]}` naming no country that wasn't held before. A hold doesn't stop the sync, but it stops a publish.
These figures come from the old code, as after any sim change today; nothing measures them again on its own.

**4. Tree up to date** (beside step 3). `node trainworld/checks/agent-tree.mjs rebase t7790`; master's sim/ has moved (T-7973, T-7929), so then the tree's WASM (3 min) and, inside the tree, `C:/Users/anita/projects/maps/venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (2-3 min and the build; over 1,768 tests).
Then on the new rows, still in the tree: t1148, t1177, `longtrip_fit.py --check`, `checks/market_check.py`, one game run. Expected results: section 6. Go on: all pass and `sha256sum` of the tree's registry.json and market-rows.json start 9b0245bb and ca050999.

**5. Old game files back in the tree (orch).** The tree's branch has the new registry.json and market-rows.json committed, and `finish` refuses any landing that changes them: they reach master only through a freeze and a sync. (`agent-tree.mjs restore` puts back the branch's copy, the new one, so it doesn't help.)
`git -C $T checkout master -- trainworld/app/src/game/registry.json trainworld/app/src/game/market-rows.json`, seconds. The new ones stay in `$R/6-abroad`. After this the tree's own market can't open either.
Then `node trainworld/checks/agent-tree.mjs finish t7790 ... --dry-run` with step 6's arguments. Go on: no "refused: a landing may not edit world game files", no blockers.

**6. Land.** **The market is shut from here.**
`TW_REGISTRY=$R/6-abroad/registry.json TW_ROWS=$R/6-abroad/market-rows.json node trainworld/checks/agent-tree.mjs finish t7790 "<sentence>" --task T-7790,T-7933,T-7939,T-7940,T-7955,T-7796,T-7842 --outcome "<outcome>" --change feature --keep-tree --log <scratch>/finish.log`
The two variables give the Rust tests the new rows if finish has to run them again. 10-15 min, most of it checks **before** the merge; recent sim landings took 5.5 to 7. Go on: "[2/5] landed tw/t7790 on master", then the main tree's WASM rebuilt (3-6 min).
Expected: a warning that the corridor file was not made (old rows, new code). Stop: anything before "[2/5]" (master is untouched). WASM rebuild failed after it: `node trainworld/checks/agent-tree.mjs wasm`.

**7. Rows on master.** `PY -I trainworld/pipeline/market_zones.py --rows`, start it as soon as "[2/5]" shows (it is Python and doesn't need the WASM). 10-12 min (603 and 740 s in the tree; the plan's "8 min" is too low). Writes registry.json, market-rows.json and two files in data/work.
Go on: `sha256sum trainworld/app/src/game/registry.json trainworld/app/src/game/market-rows.json` start 9b0245bb and ca050999, or `cmp` with `$R/6-abroad` is silent. Stop: any difference, or "market packs naming a place no zone holds".

**8. Corridor file.** `node trainworld/tools/corridor_file.mjs --strict --need-drives`, 10-14 s, after **both** 6's WASM and 7. Writes app/src/game/market-corridors.bin. Go on: "corridor file: ... KB", exit 0.
It is a cache keyed by the rows and the sim, in no freeze, sync or git; a stale one only makes loads slower. The one from 02:23 on 12-27 came from T-7973's landing (every main-tree WASM rebuild makes it), so it doesn't matter for the order.

**9. Freeze.** `PY -I trainworld/pipeline/freeze.py --label "long trips switch (T-7790)"`, 1-3 min after step 3 (or an hour if 3 was skipped). Hard links into data/frozen. Go on: "froze 29193 pack files and 9 game files of 4944 zones". A "not publishable" with its reason: note it for the orchestrator, go on.

**10. Sync (orch).** `PY -I trainworld/pipeline/run_commit.py sync "long trips switch (T-7790)"`, seconds. Commits the two files to master from the new freeze. Go on: "synced <hash>", then the same with `--dry` says "nothing to sync". Stop: PROBLEM or exit 2. **The market is open again.**

**11.** 8800 (section 3), the checks (section 6), `rebuildq.py run` again if it was paused, tell world data and the builders (rebase now). The tree goes with `agent-tree.mjs remove t7790` only when all of section 6 is right.

## 3. 8800
- It serves a finished build, `.tw-snap/trainworld/app/dist`. Its zone files are hard links to the freeze's, and every tool here replaces files, never writes into them. So steps 2 to 10 **don't break it**: it shows the pre-switch game the whole time. Don't restart or stop `serve.py`.
- After step 10: `PY trainworld/tools/ops/snap8800.py <sync commit> --log <scratch>/snap-after.log`, 3-15 min. It finds the freeze that matches. **Never build the landing commit of step 6**: its rows are the old ones, so 8800 would get a game whose market can't open.

## 4. Going back
- **After 2 or 3**: `python $R/work/holswap.py put-old` (47 of 47), copy the saved fit.json back.
- **After 4 or 5**: nothing on master changed. The tree's new files: `cp $R/6-abroad/*.json $T/trainworld/app/src/game/`. A stopped `finish` leaves the work in the tree.
- **After 6 to 9, before the sync (orch)**: `git revert --no-edit <landing commit>` in the main tree (if git says files would be overwritten, stop: other sessions have uncommitted files there); `node trainworld/checks/agent-tree.mjs wasm`; copy registry.json and market-rows.json from `trainworld/data/frozen/20261226-170549/game/` into trainworld/app/src/game; `holswap.py put-old`; the saved fit.json and two data/work files back; step 8 again. About 10 min (est.).
  If step 9 ran, its freeze is now the newest passing one and the next sync would take it: freeze again before anyone syncs. The seven tasks reopen and their changelog items are hidden. The old sim has passed its full tests already, so master stays green.
- **After the sync (orch)**: all of the above, then a **new** freeze and a sync from it, then snap8800 on that sync commit. About 30 min (est.), market shut for about 15 of it. `sync --freeze 20261226-170549` alone isn't enough: the next plain sync would bring the new rows back.
- Always all parts together. Landing it again later starts in a tree with a revert of the revert, since master already has the first landing in its history.

## 5. When
- Nothing writes data/packs after 03:45; the backup is at 04:00. Start step 2 when the backup is good, about **04:15**.
- Total about **2.5 to 3 h** (est.): steps 2-5 about 60-75 min, 6 about 15, 7-10 about 15, after-checks 45-60. **Market shut about 20 min**; about 80 if step 3 is skipped. Done about 07:15, inside world data's 04:00-08:00. A late start needs a longer hold: at least 3 h from step 2.
- World data has answered (02:48): no zone file written since 12-26 23:49; `hol-old` stays until the switch has proved itself. Ask again just before step 2 that both still hold.

## 6. Checks after (main tree, after step 10)
- **Held saves**: finish doesn't start this check for this diff (nothing in how saves load changes), so by hand: `node trainworld/checks/held-saves.mjs --landing`. Known, accepted: polska-day-15922 line 24 (41 to 22 stops, pinned).
- **Smoke**: `TW_CORES=4 node trainworld/checks/smoke.mjs`, 10-11 min, 35 of 35. The real save's 12,221,130 trips will change: write down the new number. Known: bubble colour time limit on a first opening (T-7919), slow start menu on a cold Vite.
- **Market**: `PY -I trainworld/checks/market_check.py`: 4,944 packs, 0 problems. `node trainworld/checks/t1148-market-rule.mjs`: 3 PASS (worst car 0.0022 min, plane share 3.2e-7, trips 5.9e-8). `node trainworld/checks/t1177-cross-everyday.mjs`: PASS. `PY -I trainworld/pipeline/longtrip_fit.py --check`: 1,631 lines, no FAIL.
- **Figures**: trips abroad 13,813,724 a day (was 19,248,940). Weekday, both ways: Cairo-Tokyo 72 (was 6,148), Dhaka-China 1,624 (was 39,522), North-South Korea 3,895, Finland-Russia 5,063. Beijing-Shanghai 16,753 a weekday (was 25,615); average day 24.2 thousand by the script and 19.6 in the game's panel, which leaves out the busier touristy weekends (known: T-7967, T-7968). India-Bangladesh 5.5 times real: accepted.
- **T-7842, before step 5, in the players' WASM build**: `node artifacts/trainworld/scratch/t7842/count-figures.mjs $T <label> artifacts/trainworld/scratch/t7842/<typical|big>-net.json <wasm>` for the switch without and with T-7842, then `python artifacts/trainworld/scratch/landing/figrest.py <label> <label>` **[?]**. 48 s typical, 18 min big. Every old number equal, only `lean` longer by three blocks; about +0.86 G instructions typical, +56 G big. Clearly more: stop.
  The "without" build is missing: `scratch/t7790/wasm-demand-switch` looks like the agents' build (4.59 MB). It must be built from `scratch/t7842/switch/switch.diff` on `base.txt`.
- **Player saves**: landing.md's before/after `agent_cargo.py figures --player typical --rounds 3 --lines <csv>`, then `big`. The "before" is made on master before step 6. Lines move here by design: report them, don't judge by 1%.
- `gtmdview` is broken until T-6730 landing G: known.

## 7. Tasks and changelog
Close: T-7790, T-7933, T-7939, T-7940, T-7955, T-7796, T-7842. Items from the tree's changelog/next.json, all area demand; nothing in master's list says the same thing:
- t7790-1: "long trips inside a country now follow one rule everywhere. spread-out countries like Australia and Canada get more of the longest trips, and pairs like Beijing and Shanghai get fewer". Still true after T-7955 raised that pair: 16,753 a weekday against 25,615 live.
- t7790-2, **hidden, must stay hidden** (false against the live game): "people in richer regions now make more of their country's faraway trips and people in poorer regions make fewer"
- t7790-3, shown as reworded: "holiday places like Orlando, Okinawa and Hawaii get more visitors from the rest of their country"
- t7790-4: "trips between countries now follow how much people really travel between them. expect fewer trips between far countries like egypt and japan, and more on pairs like the us and mexico"
- t7790-5: "border multipliers in a sandbox can go above 1"
- t7790-6: "added Holidays to the purpose dropdown and charts in yellow, split off from Long trips, so you can see where resort towns are"
- T-7955 has none.

Later: **T-7840** (holiday visitors arrive at the hotels inside a zone; its plan uses `Rule.rt`, which the switch removed, so the plan needs a fix first), **T-6730 landing G** (tools follow the new rule, about 20 min), T-7581 landing 19 (compares against the kept build), T-7920 (was waiting for this tree). T-6730, T-7600, T-6846 and T-7797 stay open for what is left of them.

## 8. Corrections from the landing agent's reading (12-27 03:10; they win over the text above)
1. **Players' figures.** "Before": `agent_cargo.py figures --player typical --rounds 3 --lines <csv>` on master, any time before step 6; "after": the same with `--tree t7790` once step 4 is done and before step 5, while the tree still has the new rows. Then `big`, if its time allows: a "before" for it is made first and timed.
2. **Step 6 starts only when step 3 has ended.** It writes fit.json at the very end and reads master's files while it runs; stopped early, all of it is lost.
3. **Step 5's dry run gets step 6's two variables too** (TW_REGISTRY and TW_ROWS, full paths). It is the real test of the tree with the old rows.
4. The dry run and the finish each ask Neon about all seven tasks. A refusal the second time comes before the merge: master is untouched, stop and report.
5. The smoke runs with `TW_CORES_WANT=4`, not `TW_CORES=4`, which skips the core ledger.
6. Step 3's core claim needs a running job's pid: start the job, then claim at once.
7. Step 4 takes 8 to 11 minutes more on a busy computer.
8. The landing agent opens the merge window just before step 5, for 120 minutes. The world queue is empty with its runner off (world data, 02:48): only look, nothing to pause.
9. Variables don't carry over between commands: write full paths.
10. **The two open questions are answered** (domestic session, 03:13; T-7600-joint.md step 5, T-7600-plan.md "Done when" 5). The home refit was forgotten and isn't needed: L would fall 1.7%, W rise 0.6%, the fit no better. L and W stay, so every hash here stays. Solve work: New York and Japan run in the tree from 03:12; **Saudi Arabia runs after step 2** (Mecca is one of the 47), beside step 3, and before step 5. Stop above 1.40 MB of served pairs (master 1.22).
11. Correction 1 is wrong in one point: `agent_cargo.py figures` always reads master's rows, `--tree` or not. So the players' "after" figures are made on master after step 10, not in the tree.
12. The players' "before" for typical is made on master: 7,635,699.9241 rail trips a day, loads hash e32fdff39045da8e (artifacts/trainworld/scratch/switch-figures/before-typical.csv). This run leaves the long trips out by design, so the "after" must come out nearly the same: a clear change means local trips moved, stop and report. The big save is skipped (half an hour, same reason). How the long trips change is read from the smoke's save (12,221,130 rail trips a day before) and section 6's market figures.
13. **Not tonight (03:21).** The solve work of point 10 hasn't run: the builder's permissions refuse demand_mem.exe, and nobody runs it for the builder without Anita's OK (a-2026-12-27-7). The exe is built in the tree (sim/target/agent/demand_mem.exe, 03:20) and reads the tree's game files, so all three runs come before the rebase of step 4; New York and Japan can run at any time, Saudi Arabia after step 2. With her OK: the three runs, then this note from step 1, in the daytime: the hold is asked of world data anew, nothing writes data/packs from 03:45 until the 04:00 backup is done, and T-7927 may have landed (its LineInspector.tsx overlaps, other functions).
14. T-7927 is on master (acd0f53be, smoke 35 of 35): step 4's rebase meets it in LineInspector.tsx (t7790: `stretchLooks` and the demand import; T-7927: TrainLength, TrainType, RailLineInspector; keep both). The typical "before" figures are made again just before step 6, about 5 minutes.
15. 12-27 05:07: the automatic clean up removed t7790's `sim/target` (0.9 GB), and demand_mem.exe with it; the code is untouched (36 changed files, registry.json 9b0245bb, market-rows.json ca050999). After Anita's yes, build it again first (notes/T-7600-plan.md "Done when" 5), before the three runs and before any rebase.
16. **Before the switch goes to master** T-7995's builder must have made the runs under today's rules that T-8004 compares with (seven saves; asked 07:49 on 12-27): check that artifacts/trainworld/scratch/t7995/before-switch/ has seven JSONs (scripts in trainworld/notes/T-7995-tools/). They can't be made afterwards.
17. **12-27 08:34, world data holds already** (nothing written since 02:48, master's registry and rows unchanged, its queue off; it starts nothing until told the switch is in; the hold may be longer than 3 hours). Only market-corridors.bin is newer: every WASM rebuild of the main tree makes it. **Step 1's backup line will not say "last good 04:00 today"**: it says FAILED at the Drive step, because the Google sign-in lapsed. The copy on this computer went through first, and hol-old covers the 47 files, so "failed at Drive, no disk error" is good enough. Tell world data when it begins and when it is over.
18. **Solve work, all three done (12-27 08:57; Anita's yes 08:28).** Served zone pairs, master to switch: New York 0.03 to 0.03 MB, Japan 1.76 to 1.86 MB (+6%, limit 15%); solve 1.0 to 0.9 s and 12.3 to 11.8 s; Japan's longer trips by rail 54,516 to 66,946 a day. **Saudi Arabia is done (08:57)**: 1.22 to 1.24 MB, all three periods 126 to 132 s on a busier computer, longer trips by rail 142,792 to 169,633 a day; so all three are fine. It ran after step 2 as `venv/Scripts/python.exe artifacts/trainworld/scratch/orchestrator/orch15/solve7790.py riy > artifacts/trainworld/scratch/t7600/s3/final/solve-riy-switch.log 2>&1` (about 5 minutes; stop above 1.40 MB of served zone pairs, master 1.22). It runs `figures --tree t7790` on the tree's own rows; the exe is no longer in the tree's sim/target but in .tw-trees/_build, so point 15's rebuild isn't needed.
