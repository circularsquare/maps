# T-8239 plan — Shortening an Exact end loop keeps both platforms

**Ask Anita before building.** Track 6 says “Anything you pick (a platform, a track, a station's size and side, a waypoint) stays as you picked it through later edits.” (`trainworld/GOALS.md:23`.) Keeping both Mid platforms across the two laps is possible in the stop list. Keeping both visits **in each lap** would make a train stop at Mid twice in succession. The existing Exact test requires the latter visits to survive. The distinction matters here.

**Ask Anita:** When Mid becomes the end, should one direction around the loop use Mid’s outward platform and the other its homeward platform, so both platforms stay in use but each train stops at Mid only once?

The plan below assumes yes. This is my proposed interpretation of the task, not an answer I found from Anita.

One landing after T-8232 and the work it lands with. Gemini Neon, **65–85 minutes**. Read-only review against master `d523be0df` and `.tw-trees/t8232` HEAD `c29265b65`, including its working files. Nothing edited or tested.

Evidence: `trainworld/TASKS.md:318–323`, `.tw-trees/t8232/trainworld/notes/T-8232.md:4–7,19–25,29–33`, `artifacts/trainworld/review/t8232-opus2.md:27–30`. The T-8232 note is in the worktree, absent from master's notes.

## Simplest model and invariant

**An Exact loop stores each platform visit once, in the lap that serves it. Where two laps share a new end, each keeps one arrival there, together keeping the distinct platforms already served.**

The game already stores this. `Circuit` holds arrivals and waypoints, and supplies the closing arrival again as the departure for readers. A circle and an end loop have the same representation (`circuit.rs:1–5,29–38,126–133,151–157`).

- Shortening changes those stored visits once. No second list of end platforms, route walk to rediscover picks, or repair after routing.
- A station clicked on already gets a visit in each applicable lap. T-8232 prefers opposite ways along a shared stem when the choices are level (`wasm/stop_places.rs:171–203,311–333`). Use that same convention when the two existing platform choices are interchangeable.
- A circle already has one arrival per lap at its new first station. Keep each one. A station served in only one lap stays there. Never rebuild either lap from the other's order.
- Comparing platforms in `exact_closed` alone creates a second Mid stop across the join. Comparing stations alone silently loses one platform. Neither answers which existing arrival each lap keeps.

**On the edge:** two distinct picks belonging solely to one lap cannot both survive as one arrival in that lap. A one-way loop has no second lap to share them with. Do not silently transfer such a pick, invent a lap or introduce a refusal. The approval above covers the ordinary shared pair only. A conflicting layout needs its own decision before broadening the rule.

## What the player will see

Take First off First → Mid → K → Mid → First with Exact stops and Both ways. The line still runs both ways around K. One lap starts and ends at Mid’s outward platform, the other at Mid’s homeward platform. Both platform circles remain lit. Each train makes one stop at Mid per trip. K keeps its own platform in each lap. Other stops and waypoints stay on their trips. Undo restores First and the previous visits.

## Not asked for

Should a one-way loop with two different picked platforms at its new end keep the arriving platform, even though the other platform would lose service?

Leave that decision out of this build. No new control, message, shortcut or automatic change of direction.

## Rules and goals

- R48, R24, R25, D3, E9, R71, R35 and R36 (`trainworld/docs/track-rules.md:106,114–115,120,123,129,163,165`).
- **Rows added 0, removed 0, rewritten 0.** One arrival per lap and preservation of the existing platform choices follow the existing rules, subject to Anita's answer about what counts as the same stop. No new rule wording to count.
- The general permission for consecutive Exact platform stops remains (`trainworld/docs/track-and-service.md:1815–1818`). The loop's turn is one stop (`:2153–2158`). Do not abolish deliberately separate visits elsewhere.
- Track 4 and 9 gain no refusal or rollback. Track 8 gains no rule. Track 6 is the approval question above. No change to other goals or old saves.

## Changes

Paths in this section and the readers table are relative to `.tw-trees/t8232/trainworld/sim/src/track/`.

1. **`runs.rs`, `drop_stops_where` and `reclose_laps`.** Give the reclosure owner the surviving arrivals of both laps before either is treated as already closed. Preserve the existing distinction between removing the old start and removing an interior visit.
2. **`runs.rs`, `reclose_laps`.** For an Exact shared end, retain the existing distinct platform choices across the two laps. Keep an already unique visit in its lap. Where both laps have the same pair, keep the outward visit in lap 0 and the homeward visit in lap 1. Carry the complete chosen stop, including its pick. Do not copy a pin from one platform to the other.
3. Keep the existing common-start rotation for circles and asymmetric lists. Close each lap with its own retained arrival. Leave `exact_closed` as the question of whether an already formed run is closed.
4. **`runs.rs`, `remove_at`.** Use the same closure owner when an individual closing visit goes. Preserve the other lap's visits. Do not promote a single-platform click into a whole-station removal.
5. **`ring.rs`, `LineData::drop_visits`** passes Exact status through if needed. Keep `Circuit::set_runs` as the sole placement of waypoints after the edit. `LineData::drop_stops` already supplies Exact status.
6. **`wasm/exact_tests.rs`, `only_clicked_changed`.** Subject to approval, recognise the shared turnaround as one arrival per lap. Prove that both old platform choices survive and every other visit remains in its lap and cyclic order. Keep the existing strict comparison everywhere else. No blanket exemption for loops or station removals.
7. Leave station insertion, routing, charging, construction, preview, undo and save conversion alone. In particular, do not add a second call to `StopPlaces::quickest` on removal.

## Readers and owners

Grep of the landing tree. Definitions included for locating the single owner.

| Thing and owner | Readers, file:line |
|---|---|
| Closure after removal — `runs.rs:345` `reclose_laps` | `runs.rs:560,595`; re-export `net.rs:675`; `wasm/plats_tests.rs:95,107`; `wasm/stop_edit_tests.rs:45,70` |
| Filter visits — `runs.rs:570` `drop_stops_where` | `ring.rs:5,254`; `runs_tests.rs:376,381`; `wasm/stop_edit_tests.rs:45,50` |
| Remove indexed visit — `runs.rs:547` `remove_at` | `ring.rs:5,279`; `runs_tests.rs:1452` |
| Whole-stop removal — `ring.rs:247` `LineData::drop_stops` | `world/load.rs:327`; `wasm/lines.rs:219,1305`; `wasm/onetrack.rs:252,289` |
| Indexed removals — `ring.rs:268` `LineData::drop_visits` | `ring.rs:263`; `wasm/lines.rs:1060`; `wasm/platforms.rs:487,1288,1317` |
| Open-ring removal — `ring.rs:262` `drop_ring_stop` | `wasm/lines.rs:1046` |
| Station removal — `wasm/lines.rs:1302` `line_without_in` | `wasm/lines.rs:1295,1299` through `line_without` and `without_station`; callers `wasm/links.rs:1504`, `wasm/lines.rs:375,407`, `wasm/platforms.rs:856`, `wasm/stop_edit_tests.rs:1308` |
| Exact edit assertion — `wasm/exact_tests.rs:1449` `only_clicked_changed` | `wasm/platforms.rs:457` through `exact_edit`; callers `wasm/platforms.rs:438,444`, `wasm/lines.rs:228,399,964`, `wasm/vias.rs:132` |

`exact_closed`, `Circuit` and the insertion search keep their existing contracts. No moved ownership there.

Master still has `reclose_exact_loop` (`trainworld/sim/src/track/runs.rs:341–346,524–550`). T-8232 already replaces it with `reclose_laps`. Build on the latter.

## Deletes

- Delete the unconditional first-to-last pin preference after filtering where the two survivors are distinct arrivals (`runs.rs:587–590`).
- Delete the assumption in reclosure that equal station nodes alone settle which surviving visit owns the new end.
- Keep ordinary adjacent same-platform merging and existing open-line behaviour. No replacement save model, migration, fallback or retained legacy path.

## Edit time and derived state

**Edit time ok.** Examine the surviving ends of the two edited laps while filtering them. No extra world scan, route search, candidate cross-product, whole-save pass or cache bypass. Keep the existing common-start search and one waypoint placement. No new edit stage to price.

**Derived state: none added.** `Circuit::runs_of` supplies the departure copy. `Circuit::set_runs` places the waypoints. Existing `sync_stops` and routing publish the results. Stops and waypoints stay together, with only stops participating in the choice of end.

## Production files

Paths from `trainworld/`. No new files or standalone tests.

- `sim/src/track/runs.rs#drop_stops_where#reclose_laps#remove_at`
- `sim/src/track/ring.rs#LineData::drop_visits`
- `sim/src/track/runs_tests.rs#t7155_turn_stop_removal_keeps_runs_joined`
- `sim/src/track/wasm/balloon_tests.rs#t6544_end_loop_runs_both_ways#clicks_on_an_exact_end_loop`
- `sim/src/track/wasm/exact_tests.rs#only_clicked_changed`
- `sim/src/track/wasm/stop_edit_tests.rs#t7165_removal_keeps_two_platforms_of_one_station`
- `sim/src/track/wasm/plats_tests.rs#ring_compares_against_arrival`
- `docs/track-and-service.md`

The test callers of changed signatures need only the corresponding argument updates. Clarify the existing loop paragraph in the service doc after approval.

## Done command, fixtures and budget

**Trip figures, sim**, with `--full` because a platform choice can change a route (`trainworld/CLAUDE.md:121`).

`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`

Verified allowed for Gemini and Claude with `worker_allowlist.py` for `t8239`, supplying the existing temporary directory in memory because Python's normal directory probe cannot write here. No game check, benchmark, timed run, WASM build or worker figure diff. No existing game-check result on master is therefore required.

- Extend D3's `t6544_end_loop_runs_both_ways` using `end_loop` (`wasm/balloon_tests.rs:531–553`) and the Exact setup in `clicks_on_an_exact_end_loop` (`:730–754`). Scene library `trainworld/docs/test-scenes.md:38`. First establish the two different Mid platforms on both laps.
- Take First off through the actual station click. Verify both stored arrivals, both served platform choices, opposite trips around K, running service, no successive Mid calls across the join, waypoint ownership and undo. Repeat with the outward pick alone and with both picked.
- Extend R48's `t7165_removal_keeps_two_platforms_of_one_station` (`wasm/stop_edit_tests.rs:43–85`) to distinguish a closing copy from two genuine adjacent interior stops. Keep the existing expectations.
- Keep the clicked-on station results in `wasm/balloon_tests.rs:755–769` and the circle cases in `wasm/loop_way_tests.rs:205–224,244–289` and `wasm/exact_tests.rs:834–843`. Those already exercise the other shapes. No new test row.
- **Stop** if the new `t6544_end_loop_runs_both_ways` case cannot run both laps on their retained platforms, if `only_clicked_changed` finds another changed visit, or if either circle test loses its existing result. Report the actual platform and route conflict. Do not relax the router or add a retry.
- Master result for the new case is unmeasured. The loss follows from the code and Opus's review. T-8232's reported suite figures (`notes/T-8232.md:26–28` in its tree) are not a master run.

## Estimate

T-7256, loop stop edits, landed at +34/−18 in about 53 minutes from launch (`trainworld/notes/launches.jsonl:2704`, `trainworld/notes/landings.jsonl:2056`). T-7165, preserving Exact platforms, landed at +88/−61 (`trainworld/notes/landings.jsonl:1274`), with 23.9 worker minutes recorded (`trainworld/notes/agent-tokens.jsonl:3530`).

**Gemini Neon, 65–85 minutes**, including the paired-lap proof and full Rust run. One landing if the existing router serves the chosen platforms. A change to how a turnaround physically serves two platforms would be a separate design and landing.

**Review conclusion:** The stored-arrival model is simplest. The player-facing interpretation remains on the edge because an existing per-lap preservation assertion and the prohibition on consecutive Mid stops cannot both hold literally. Hold the build for Anita's answer.

VERDICT: simplest

## Not this plan (orchestrator, 12-29)

My yes to splitting the platforms between the laps was wrong, and the check found it (`T-8239-check.md`, FAIL): on a loop with a stem both laps come home on the same track, so a lap ending at the outward platform would run past the stop and turn back. **Both laps end at the arriving platform, as today.** Mid is the end of the line now, so its stop on the way out goes, and that is right.

What is left is small: when only the outward platform was picked, that pick is copied onto the arriving stop (`reclose_exact_loop` / `reclose_laps` in `runs.rs`). The arriving stop should keep its own platform. The check's point 6 (`drop_visits` removes one visit at a time) holds for that too. About 20 lines and one case in `t6544_end_loop_runs_both_ways`; no plan beyond this.
