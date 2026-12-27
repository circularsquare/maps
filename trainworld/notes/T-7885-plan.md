# T-7885: a built station on blueprint track keeps its level

Written 2026-12-26 by the track lead, from the code of T-7806's tree and master. One landing, Claude Sonnet, about 40 min. P3, after T-7806 landing 3 (same functions) and T-7546 (it holds `issues.ts` `TEXT`, `net.rs` `Issue` and the strings; `overlap.mjs`, 12-26). Not run: the fault was seen by T-7806's builder, the cause is read.

## What happens

Construct only a station halfway along a long blueprint piece, then set that piece to another level. The built station goes up or down with it, for free. On constructed track the same change is a rebuild and the station is paid for.

## Cause, read in code

A blueprint level change goes `set_edges_level` -> `change_blueprint` -> `plan_edges(.., built_ok = false, ..)` (`wasm/links.rs`, `wasm/rebuild.rs`). There `movable` and `beyond` keep a built station that is not in the pick where it is, but both only look at the **ends** of a piece (`anchors_at_end`, `platform_len` of the end node). A station halfway along sits on the piece itself and takes the piece's level, and nobody asks about it.

## The rule

**A blueprint edit never moves a built station (R78, and the call in `T-7806-plan.md`). Where the station stands at a piece's end, the track ramps beside it, as now. Where it stands along the piece, the piece keeps its level and the edit says why.**

Not a ramp on both sides of the station: that means cutting the piece in three and finding room for two ramps, for a rare case. The player has a way: construct the track, then change its level, which moves both and charges for both.

## The change

1. `plan_edges`, in the first `cand.retain`, beside `KeepsKind`: with `built_ok` false and a level asked for, refuse a piece that carries a built station along it whose own level (`node_level`) is not the level asked for. "Along it" is `net.stops_cut_on(e)` (`derived.rs`, the piece's own short list; not `anchors_by_record`, which goes over every platform in the world for each picked piece) without those `anchors_at_end` gives at either end (that function comes with T-7806 landing 3), so end stations keep today's ramps. One place, before anything is tried: the pieces next to it then see an end that stays and ramp to it, as they do beside any piece out of the pick.
2. A new `Issue::BuiltStationLevel { edge }`, named like `KeepsKind { edge, .. }` in the three lists that name an issue's piece (`net.rs`, `culprits` in `rebuild.rs`, `named` in `copy.rs`). `issue_kind` in `wasm.rs` already names it through its last arm.
3. `issues.ts` and `en.json`, `context.json`: one string (below). Other languages by the usual string step.

Rebuilding constructed track (`built_ok` true) is not touched. Setting a piece back to the level its station already has goes through.
A change of track type (rail to tram) under a built station is not part of this; leave it, and say in the report what the code does there if you happen to read it.

**String, new:** `issues.builtStationLevel`: "A built station here would change level. Construct the track first."
Context: "Refusal, or the reason after 'some pieces could not change', when a blueprint track piece is set to another level while a constructed station stands on it."
With several pieces picked it follows the existing "{done} of {n} pieces set to {to}. {skipped} could not change."

## Production files

- trainworld/sim/src/track/wasm/rebuild.rs#plan_edges#culprits
- trainworld/sim/src/track/net.rs#Issue
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/wasm/rebuild_tests.rs#ramps_beyond_a_rebuilt_piece
- trainworld/docs/track-rules.md
- trainworld/app/src/game/issues.ts#TEXT
- trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/i18n/context.json
- trainworld/changelog/next.json

## Checks

Extend the test that sets a blueprint piece's level with a station at each end (`ramps_beyond_a_rebuilt_piece`, "the level button on the same pick as a blueprint"):
- a 6 km blueprint piece with only a station in its middle constructed, set to -2: refused with the new issue; the station, the piece and the cash are unchanged;
- that piece and the one next to it picked together: the neighbour goes to -2 and ramps up to the shared joint, one piece skipped, the station unchanged;
- the same with the station still a blueprint: both go down, as today;
- the whole constructed, then the same change as a rebuild: the station moves and is charged, as today.

`agent_cargo.py test` filtered to `rebuild` and `blueprint`, typecheck, one game run on the `straight` scene of `docs/test-scenes.md` (two tracks, 6 km, one station "Mid" at 3000; construct only the station, then set the track to -2 with the level button): the notice shows the text (one screenshot). If it doesn't reproduce in 2 runs, stop and report the shape you need. No benchmarks, no full suite: no route or capacity changes. Changelog, one item: `tools/changelog.py add "changing the level of blueprint track no longer moves a built station on it" --area track --fix --task T-7885`.
Rule rows: none added. R78's code cell gains `wasm/rebuild.rs` `plan_edges`; its check cell stays as it is (it has its five tests). Goals: none less true.

**Stop** if a station at a piece's end is refused by the new test (its ramps must stay as they are), if any existing expected result changes, or if it grows past about 40 lines outside tests and strings.

## Changed after the review, 12-27 (wins over "The change", step 1, and the first stop)

No exception for stations near a piece's end: every built station cut on the piece (`net.stops_cut_on(e)`) whose level is not the one asked for refuses the piece with `BuiltStationLevel`. The exception let a station 120 to 200 m from the end (to 400 m on high speed) move for free, and refused nearer ones with "ramp too short". The stations that a piece can ramp beside are the ones at its end node or cut on the next piece; neither is in that list, so their ramps stay as they were.
