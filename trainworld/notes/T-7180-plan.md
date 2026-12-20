# T-7180 plan: riders obey a platform edge's boarding or disembarking use

**Call made mid-build, 12-19 22:25 (orchestrator 20, answering the close check's "not done"):** the worker's fallback
at build.rs (the line's own boarding-only or disembarking-only setting read through `back.stops[k]` for return-only
stops on asymmetric lines, then `stop_node(r, k)`) is approved. It is the only sane reading of the rule already in
docs/demand-kernel.md (the setting holds "at the listed stop's place in each run"); master ignoring it at return-only
stops was a bug, not a rule. No rule wording changes. The ask the 19:51 call asked for is this call.

**Call made mid-build, 12-19 19:51 (orchestrator, to t7180):** review findings: artifacts/trainworld/claude-reviews/t7180-code-written.md (Opus, VERDICT: FAIL, one finding): on asymmetric lines, stops that only the return run makes ignore platform edge uses, because build.rs skips a run stop whose stop_index is None. Fix it as the review says, by keying LineSvc::only per run stop, so every stop a run makes folds its own platform's edges; add a test case with an asymmetric line whose return-only stop sits at a disembarking-only edge. Ask before adding a fallback or a different rule than the plan's. Then agent_cargo.py test --full, fix your own code if anything fails; stop and ask only before you change a test's expected result, loosen or skip a check, or change a rule. Then the gates, and report.

Written 12-19 against master 47202a9f7, read only (no cargo, no game run). Paths under `trainworld/sim/src/track/` unless
they start otherwise. Her answer: ask a-2026-12-19-59, "yes riders should obey" (12-19). One landing, Neon.

**Differs from the T-7120 sketch in one place:** that sketch read laid edges only, with a held side change counting at
Construct. This plan reads the edges as the station panel shows them (`face_planned`, what Construct will leave), for
two reasons: it is what the player sees and set, and a platform from before faces with a held plan has no laid sides at
all, so "laid edges only" would need the picture's drawn side (`drawn_face`, which takes the picture's frame) to say
which edge riders use. Until Construct the train still stands at the laid side; only riders follow the panel.

## Model

**Invariant: what riders may do at a run's stop is the line's own stop setting plus the platform edges of the platform
that run stops at, folded once where the line's service is built (`LineSvc::only`); every rider rule reads it through
`LineSvc::stop_only_at` and nowhere else.**

- The edge use is already stored once (face bits 2-5). The line setting is already folded into `LineSvc::only` per stop
  and per run (`pack_only`, 2 bits a run), and `span.rs`, `span/gaps.rs` and `gap_pass.rs` already read only
  `stop_only_at`. So the change is one more input to that fold, not a second path.
- The two bits are already "what riders may not do": `BOARD_ONLY` (1) means nobody disembarks, `ALIGHT_ONLY` (2) means
  nobody boards. Line and edges combine by OR. 3 (a line kept to boarding only at a platform whose edges are all
  disembarking only) means nobody boards or disembarks; the train still stops and dwells. Demand already has that mark:
  `SPAN_PASS` (-1), "no boarding, alighting or walking change".
- A platform's edges combine by AND: riders may board if any edge allows boarding (a Spanish platform with one edge
  each way allows both). A platform from before faces has one edge, its drawn side, whose use sits in one of the two
  bit pairs with the other 0 (`face_valid`), read as the larger of the two, as `stations.rs` `station_faces` and
  `spread/upgrade.rs` already do.
- Nothing simpler: writing edge uses into each line's `LineData::only` (as `set_station_only`, T-5274, does for the
  station-wide line setting) would be a second stored copy that every new line, stop edit, reroute and Construct must
  repair, and would show in the line panel as the player's own line setting. Reading uses in each rider reader would
  put the rule in three places.

Track rules: no row names edge uses or what riders do at a stop (rider rules live in track-and-service.md, and
`checks/track-rules.mjs` leaves service, span and gap tests unkeyed). Rows added 0, removed 0.

## Changes

- `net.rs`: new `face_only(face) -> u8`, beside `face_use`: the riders' bits of a platform as the panel shows it
  (`face_planned`): AND of the uses of its sides, or the larger use where it has no sides. `face_use`'s doc loses "No
  rule reads it yet (decision 22: no effect on the figures)" and points at `face_only`.
- `service.rs` `Run`: new `stop_platform(net, i, running) -> Option<PlatformId>`, the platform a train stands at on its
  `i`-th node, taken out of `platform_span`'s two `stop_point_as` calls (arriving entry for `i > 0`, leaving entry for
  `i == 0`); `platform_span` calls it. One owner for "which platform this run stops at".
- `service.rs` `LineSvc::only` and `stop_only_at` docs: what riders may not do, from the line setting and the edges; 3
  for neither.
- `service/build.rs` `rail_line`: after both runs are built, for each live run and each of its stops (not an `away`
  stop, not a pass), OR `face_only` of `stop_platform` at that stop's node into that stop's run bits of `ls.only`, at
  `stop_index(r, k)`. `ls.only` stays empty for a line with no setting and no restricting edge, so `span::span_key`
  stays the same for every line without one. Bus and ferry lines (`build_ferry`, the bus path) are untouched: their
  stops have no faces.
- `span.rs` `line_span`: 3 gives `SPAN_PASS`; `span/gaps.rs` `stop_pats` and `gap_pass.rs` `build_row` (two filters)
  test the no-boarding bit (`& ALIGHT_ONLY != 0`) in place of `== ALIGHT_ONLY` / `!= ALIGHT_ONLY`.
- `world/history.rs` `lines_touched_with`: the touched-stations test also matches a line whose runs stop at the
  station (`line_runs` nodes), as `wasm/onetrack.rs` `adjust_lines_for_platform_change` already does, so a stand-in stop
  (a run standing at another station's platform) is re-timed when that platform's edge use changes. Same loop over lines.
- `wasm/platpic.rs` `set_platform_edges` doc: "No rule reads what an edge is for yet (decision 22)." becomes "Riders
  follow it (`face_only`)."
- New `service/edge_use_tests.rs` (`#[cfg(test)] mod edge_use_tests;` in `service.rs`).

### Docs

- `docs/track-and-service.md` "What an edge is for": "No rule reads what an edge is for yet (Anita's decision 22): no
  figure moves." becomes: "Riders follow the edges as the panel shows them: nobody boards at a platform whose edges are
  all disembarking only, nobody disembarks where they are all boarding only, on top of the line's own stop setting
  (`face_only`, folded into `LineSvc::only`)." "Boarding-only and disembarking-only stops": one clause that the
  platform's edges add to it, and a stop both rule out takes no riders.
- `docs/demand-kernel.md` step 4 marks: one clause, the -2 and 2 marks also come from the platform's edges, and a stop
  kept both ways is -1.
- `wiki/waiting-and-changing.md` "Boarding only and disembarking only" (and its `wiki/read/` copy, per wiki/RULES.md):
  one sentence, a platform edge set to boarding only or disembarking only in the station view does the same for every
  train stopping at that platform.
- `DECISIONS.md` Track, at the top (one line): "2026-12-19 (Anita, a-2026-12-19-59, T-7180): riders obey what a platform
  edge is for, read as the station panel shows it, on top of the line's own stop setting ("yes riders should obey");
  replaces decision 22 (11-21), under which no rule read an edge's use."

## Deletes

```
net.rs           face_use doc: "No rule reads it yet (decision 22: no effect on the figures)"
wasm/platpic.rs  set_platform_edges doc: "No rule reads what an edge is for yet (decision 22)."
service.rs       Run::platform_span: its two inline stop_point_as calls (moved into Run::stop_platform)
docs/track-and-service.md  "No rule reads what an edge is for yet (Anita's decision 22): no figure moves."
```

## Readers, from a search

Edge use (owner: `PlatformAt::On.face` bits 2-5, written by `wasm/platpic.rs` `edit_platform_edges`):

| Reader | file:line | Effect |
|---|---|---|
| `face_use`, `with_face_use`, `face_valid`, `face_planned` | net.rs:415, :420, :436-441, :458-463 | none; `face_only` added beside |
| picture `edge_state`, `face_from_picture`, `hold` | wasm/platpic.rs:36, :54, :276 | none |
| map `station_faces` (one-edge use as max) | wasm/stations.rs:256-257 | none; same convention |
| spread transform, legacy upgrade | net/spread.rs:272; net/spread/upgrade.rs:65-66 | none |
| new: `rail_line` fold via `face_only` | service/build.rs (after the runs) | the change |

What riders may do (owner: `service/build.rs` `rail_line` and the bus path at service/build.rs:634-637; read through
`LineSvc::stop_only_at`, service.rs:442):

| Reader | file:line | Effect |
|---|---|---|
| `line_span` marks | span.rs:282-289 | 3 -> `SPAN_PASS` |
| `span_key` hashes `ls.only` | span.rs:327-328 | unchanged for lines with none |
| `stop_pats` skips no-boarding stops | span/gaps.rs:81-82 | bit test |
| gap pass key words | gap_pass.rs:556-557 | hashes the value; no change |
| gap pass stops leaving for a shared stretch | gap_pass.rs:692, :707 | bit test |
| demand reads the marks | demand/kernel/search.rs:361 (`stop_span`, shared/mod.rs:94) | none: -1 already means neither |
| tests on `ls.only` (no faces in their fixtures) | save/tests.rs:201, :219; wasm/bus_tests.rs:1394, :1452, :1509-1510 | none |

The line panel and app read `TrackApi::line_stop_only` (wasm/lines.rs:673, from `net.stop_only`), the player's own line
setting, not `LineSvc::only`: unchanged, so the line panel never shows an edge's rule as its own.

## What the player will see

At a platform edge set to "Disembarking only", nobody boards trains stopping at that platform; at "Boarding only",
nobody disembarks there. A platform with one edge each way (the Spanish solution) still takes both. It counts at once,
on a built station too, including a side change still waiting for Construct. Trip counts move only at stations where
a player has set an edge's use. One consequence worth knowing: where a line turns back on a platform set to
disembarking only, nobody boards there for the return trip, since the train departs from the platform it arrived at.

## Not asked for

- Should the line panel's stop circle show when a platform edge keeps that direction to boarding or disembarking only
  (drawn as the line's own setting, perhaps muted)? Not built.
- Should a line that turns back on a disembarking-only platform move to a boarding platform before leaving, as real
  terminals do? That is a new train move; not built, only an idea.

## Edit time, derived state

- Edit time: per line rebuilt, one `stop_point_as` and one face read per stop, as `platform_span` already does; no
  whole-world scan. `lines_touched_with`'s station test grows from a line's stops to its run stops, inside the loop it
  already runs over lines when stations are touched; a few more lines may be re-timed after a station edit (stand-ins).
- Derived state: `LineSvc::only` was already derived from the net at every line rebuild and on load; it gains one input.
  It stays right because a use edit is an `Op::Station`, which touches the station, and touched stations re-time every
  line stopping there (with the `lines_touched_with` change, stand-ins too); undo and Construct are `Op::Station` too.

## Production files

- `trainworld/sim/src/track/net.rs#face_use#face_only`
- `trainworld/sim/src/track/service.rs#Run::stop_platform#Run::platform_span#LineSvc::stop_only_at#LineSvc::only#edge_use_tests`
- `trainworld/sim/src/track/service/build.rs#rail_line`
- `trainworld/sim/src/track/span.rs#line_span`
- `trainworld/sim/src/track/span/gaps.rs#stop_pats`
- `trainworld/sim/src/track/gap_pass.rs#build_row`
- `trainworld/sim/src/track/world/history.rs#lines_touched_with`
- `trainworld/sim/src/track/wasm/platpic.rs#set_platform_edges`
- `trainworld/sim/src/track/service/edge_use_tests.rs#*`
- `trainworld/docs/track-and-service.md`, `trainworld/docs/demand-kernel.md`, `trainworld/wiki/waiting-and-changing.md`,
  `trainworld/wiki/read/waiting-and-changing.md`, `trainworld/DECISIONS.md`

## Tests, done command

- Fixture: `wasm/tests/scenes.rs` `double_line()` (scene 1: built double track, side platforms at West, Mid, East, line
  L through them, both runs). Set uses through `TrackApi::set_platform_edges` on Mid's platform that run 0 stops at
  (found with `Run::stop_platform`), as `wasm/platpic_tests.rs` `t7120_an_edge_going_away_drops_its_use` drives it
  (`key_rows` for the picture frame).
- `t7180_riders_obey_a_platform_edge` must show: with Mid's run 0 platform set to disembarking only, `stop_only_at` at
  Mid is `ALIGHT_ONLY` for run 0 and 0 for run 1, and `TrackApi::line_span` gives `SPAN_NO_BOARD` at run 0's Mid slots
  only; with L's own setting at Mid run 0 also boarding only (`set_stop_only`), run 0 there is 3 and `SPAN_PASS`;
  `undo` twice leaves `ls.only` empty and `span_key` as before the first edit. On master the first check fails.
- `t7180_a_spanish_platform_takes_both`: the same platform with one edge boarding only and one disembarking only gives 0
  for run 0; both edges disembarking only gives `ALIGHT_ONLY`.
- Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7180`, then `agent_cargo.py test --full`
  (her 12-08: the change moves who boards where). Stop rule: any existing test going red is a stop and report, above
  all the demand kernel's T-4013 tests (demand/kernel/tests.rs:1010-1049) and `save/tests.rs`.
- `node trainworld/checks/gates.mjs --change feature`. Budget row: trip figures, sim. No figure diff in the tree.
- Changelog: one item, area stations: "Riders no longer board at a platform edge set to disembarking only, or
  disembark at one set to boarding only." No in-game string changes.

## Figure shift and how it is measured

- The real NYC save (`T-007-real-nyc.save`, gzip, 127,788 bytes inside) has no `LFC1` faces block, so no platform has an
  edge use: expect zero change in total rail trips and in every line. The orchestrator's NYC figure diff at landing
  shows that; any change there is a fault (most likely `span_key` or the bit tests), not a shift to accept.
- Where uses are set, the shift is local: boardings at a disembarking-only platform go to 0 (and alightings at a
  boarding-only one), with those riders moving to other stops or off rail. The worker shows it with the two tests
  above (span marks and `stop_only_at`), which are what demand reads; no save with uses set is held (kmgt-anita11's
  report 1797560421 had none attached).

## Estimate and builder

About 50-70 minutes of one worker: a new two-line helper and a fold in `rail_line`, three one-line bit tests, a helper
moved out of `platform_span`, one loop condition, two tests on scene 1, five doc edits, and the full suite. Similar:
T-7120 landing 1 (2/2 lines plus a constructed-station test, planned at 25-35 min) and T-4013's span marks. Builder:
Gemini Neon (sim).

VERDICT: simplest
