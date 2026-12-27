# T-8057: a blueprint's elevation or type change survives a planned move

Read from master f2d0732c8 on 12-27; nothing was run. Start after T-8000 lands. Sim only, one landing. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. No goal gets less true, and this does what the task asks.

**Cause (by reading).** Blueprint track beside a planned move has two places: the one in the network and the planned one in `MovePlan`. `change_blueprint` writes only the network's. The map draws the planned shape and Construct lays it, with the old ramps, end levels and type. So the change is lost.

## Invariant

**An elevation or type change is worked out where the map draws the track, then written to both places in one edit.**

Drawing onto a planned move already does this: `Drawing` and `laid_drawing` in `wasm/move_draw.rs`. The level and type buttons join that path, so there is no second splitter.

Why nothing simpler works:
- **Refuse with "Construct or discard the pending move first."** About 3 lines, and the task allows it. But it is a new refusal no goal lists, and Anita said on 12-23 that this message shouldn't be a refusal when drawing.
- **Copy the new type and ramps into `PlannedShape`.** The planned piece has another length and other curves, so ramps and the smallest-radius check would be wrong there.
- **Store one place only.** Trains need the joint at the old place until Construct, and the blueprint must meet it there.

Rule rows: 0 added, 0 removed, 0 rewritten. This is goal Track 6 ("Anything you pick... stays as you picked it").

## Changes

1. **`wasm/links.rs` `change_blueprint`.** With no planned moves, exactly as today. Otherwise:
   - Run `plan_edges` inside `try_with_planned_view(false, ..)`. Pass `false`: `true` scans every node and writes held platform sides.
   - While it runs, take `net.move_plan` out, and put it back before leaving the view on every path. Otherwise `only_moving_blueprint` forgives real problems at the planned place, such as a curve too tight for high speed, and they only surface at Construct.
   - Still in the view, record the accepted ops with `Drawing::new` and `read`, using `trial_check` (no pricing).
   - Outside the view, `laid_drawing` turns them into one edit, which goes to `run_plan`. If either place refuses, nothing changes and the reason is given.
2. **`wasm/move_draw.rs` `laid_ops`, pieces.** Today a piece keeps its old-place shape only if corners and ramps are both unchanged. Split that:
   - Same corners: keep the old place's corners and track records, so Discard still returns the track exactly.
   - Changed ramps: carry each ramp's middle over with `carried`, then fit them to the old place's end levels with `heights::between`.
3. **`laid_ops`, stations.** A station op made in the view holds the planned distance along the piece. Write the network's own distance instead. Rail to tram makes such ops (`family_ops`), and without this the station jumps at the old place.
4. **`laid_drawing`, what counts as moved.** Something standing on a piece is moved only if its distance along it differs. Today a level difference counts too, so a mixed pick would give a station on unmoved track a planned move of its own.
5. **`Drawing::read`.** When it picks which track gives a node its direction, leave out every piece whose shape the edit changes, not only new ones. `bent_back` already does, and the two must agree or an end can turn half round.
6. Reword the comments on `Drawing` and at the file top: any blueprint edit made at the planned place, not only drawing.

`plan_edges`, `PlannedShape`, the save format and Construct don't change.

## Readers, from a search

| Thing | Owner | Readers |
|---|---|---|
| `change_blueprint` | `wasm/links.rs:610` | `:592`, `:607` |
| `run_plan` | `wasm/links.rs:619` | `:614` |
| `plan_edges` | `wasm/rebuild.rs:804` | `wasm/links.rs:613`, `wasm/rebuild.rs:971` (rebuild, unchanged) |
| `set_edges_level`, `set_edges_kind` | `wasm/links.rs:606`, `:582` | `trainworld/app/src/workers/clockEdits.ts:269`, `:271`; `trainworld/checks/incremental-state-rows.mjs:267`; `trainworld/checks/lib/edit-steps.mjs:428`; `trainworld/sim/src/bin/edit_fuzz.rs:425`, `:428`; Rust tests |
| `Drawing::new`, `read` | `wasm/move_draw.rs:111`, `:152` | `wasm/draw.rs:352`, `:378`, `:774`, `:775` |
| `laid_drawing` | `wasm/move_draw.rs:185` | `wasm/draw.rs:308`, `:777` |
| `laid_ops`, `bent_back` | `wasm/move_draw.rs:228`, `:324` | `:194`, `:195` |
| Planned ramps and type | `net/move_plan.rs:15` | `net/move_plan.rs:456`, `:547`, `:592`, `:600`; `wasm/edits.rs:643`; `save/blocks/mid.rs:701`, `:753`; `save/frame.rs:102` (all unchanged) |

## Deletes

- The write that reaches only the network's place when a planned move exists. No old path, fallback or save conversion stays beside the new one. A change lost before this lands can't be recovered from a save.

## What the player will see

Extend built track with a blueprint, drag the joint, then change the blueprint's elevation or type. The blue track on the map changes at once and Construct builds it that way. Discarding the move keeps the new elevation or type at the old place. If the change can't be made, nothing changes and the usual reason shows. One undo takes it back.

## Not asked for

Nothing. No new text.

## Edit time and derived state

- **Edit time ok.** With no planned move, one emptiness check is added. With one, a click adds one planned view, one extra trial and one split. It runs per click, never per hover, with no scan inside a loop.
- **Derived state: none.** Both places are already stored, and one edit writes and undoes both.

## Production files

- trainworld/sim/src/track/wasm/links.rs#change_blueprint
- trainworld/sim/src/track/wasm/move_draw.rs#read#laid_drawing#laid_ops
- trainworld/sim/src/track/wasm/move_plan_tests.rs#t7546_a_branch_follows_its_moved_track#t8057_a_level_or_type_change_is_kept_in_both_places (second one new, a helper the first calls)
- trainworld/docs/track-and-service.md (one sentence in "Moving blueprint nodes")
- trainworld/docs/code-map.md (the `move_draw.rs` line)
- trainworld/changelog/next.json

## Beside others

T-8000 also edits `links.rs`, `move_plan_tests.rs`, `track-and-service.md` and `next.json`.

## Test

One helper called from `t7546_a_branch_follows_its_moved_track`, which R3 names, so no unnamed test is added. Copy the setup from part A of `t4864_off_group_and_off_blueprint_station_not_constructed`: built track, a blueprint extension, the joint dragged. See it fail on the old code first. Collect every case and print them all at the end. It must show:
- **Elevation:** both places have the new far-end level and valid ramps. The old place's corners and the built piece are unchanged, and cash is unchanged. One undo and a save and load both restore exactly. Construct lays the new elevation and charges its quote.
- **Type to high speed**, on a drag gentle enough for it: the same.
- **Refused:** high speed on a planned curve too tight for it gives the curve reason, and the save is byte-identical.
- **Rail to tram** with a blueprint station on the piece: the platform fits a tram stop, and the station keeps its distance in each place.
- **Mixed pick** with a separate blueprint piece carrying a station: that piece changes and gains no planned move.
- **Discard** after the elevation change: old corners, new elevation.
- **Far end dragged too**, and a blueprint piece with a lower id than the built one: still right in both places.

## Done command

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` filtered to `t7546`, `t4864`, `rebuild`, `blueprint`, `lane_preview`, then once unfiltered.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`.
- One game run on the `straight` scene of `trainworld/docs/test-scenes.md`: extend, drag the joint, raise the blueprint, construct, one screenshot. If it doesn't show in 2 runs, stop and report the shape needed. No benchmarks.
- `venv/Scripts/python.exe trainworld/tools/changelog.py add "changing a blueprint's elevation or type is kept when the track beside it has a planned move" --area track --fix --task T-8057 --by t8057`
- I couldn't run the allowlist, so the plan check should confirm these commands.

**Stop** if an existing expected result changes, if any `t7546` case fails that passes on master, or if a pick with no planned move gives different ops from master.

## Found on the way (separate tasks)

- **A paid rebuild has the same fault, and it costs money.** Rebuilding constructed track that has a planned move changes only the network's place. Constructing the move then lays the old elevation and type again. By reading: `rebuild_pieces` never looks at `MovePlan`. Suggested title: "A rebuild survives a planned move on the same track".
- **A second drag may accept a shape Construct later refuses.** `set_edge_pis_plan` checks with the plan still in the network, so problems on already planned blueprint track are forgiven until Construct. By reading; confirm before filing.

## Estimate

About 60 lines plus the test: 75 to 90 min, Gemini Neon. T-7885 changed 15 lines and took about an hour. If it runs over, land elevation and type for picks without stations first, and make change 3 and its tram case a second task.

VERDICT: simplest
