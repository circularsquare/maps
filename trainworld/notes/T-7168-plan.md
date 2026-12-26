# T-7168 plan: doubling a single main line that runs into a double joins both tracks through

**Her answer, 12-19 ~22:30 (a-2026-12-19-56):** "A definitely." Version A: the new track also joins the fork leg on its side; nothing placed moves.

**The build steps below are for B, which she turned down. Never build from this page.** Folded into T-7434 on 12-25. A isn't built either: Anita 12-25, "its not like... required".

Planner p7168, 12-19, against master 73ed445cc. Nothing here was run. Paths are under `trainworld/sim/src/track/` unless
they start with `app/`, `docs/` or `checks/`.

## For Anita first
- **The picture was not looked at.** It is only on the inbox server (report 1797591059-b06e3a0e has 1 picture,
  notes/board-reports.jsonl:798) and this planning run made no web requests. Before launch the orchestrator saves it with
  `venv\Scripts\python.exe trainworld/tools/ops/feedback.py 1797591059-b06e3a0e --shot` (it lands in
  `artifacts/trainworld/feedback/`) and checks it shows what the text says (in English: "If the platform is double and the
  main line single, after selecting the main line and changing it to double, a bottleneck like this appears"): the new
  track ending loose where the main line meets the double, and the old single still forking into both of the double's
  tracks. If the picture shows something else, this plan is void.
- **The case is covered, by a rule that says the opposite of what the player wants.** Today's result is R13 working as
  written ("joins are stored at laying and survive track additions"), made so on purpose by T-6612 for goal Track 2, and
  `addtrack_tests.rs` `t6612_add_track_beside_a_single_keeps_its_joins` asserts the bottleneck on this exact shape. R66
  ("New tracks join old ones one to one") reads the other way. Which one wins is a track-rules question, so it is hers.
- **This plan makes two goals less true (her 12-17 rule: it goes to her before anything is built).**
  - Track 1: "A placed track stays exactly where it is unless you edit that track or its own station." The double's track
    on the new track's side loses the last curve that bent it onto the old single, and runs straight into the new track.
  - Track 2: "Laying or deleting a track only affects that track." The old single loses its join to that track (its fork).
  - **The version that keeps both goals (A):** the new track joins the double's track on its side as well, bending in to
    the point where the old single meets the double; the old single keeps its fork, nothing placed moves. Trains could
    pass there (the two routes never cross), but the picture keeps a pinch at the joint where both tracks touch, which is
    probably the "bottleneck" the player saw. It also adds a merge, which `store_joins` avoids today.
  - **The plan builds B** (below), the 0.4 behaviour and what passing loops already do (`loops.rs` `extend_tracks`, T-4977:
    "the old track carries on as the loop track nearest its rail"). B lands only with her yes; with A instead, the plan
    shrinks to the join step and the R13 rewrite drops out.

## Simplest model and invariant
- **Invariant: a plain joint (two pieces end to end) whose two sides have the same number of tracks joins them one to
  one.** A fork into two tracks exists only where the counts differ (R105) or the player drew a crossover or branch.
- **Store once:** joins stay stored at laying (R13); the edit that evens the counts writes the one-to-one pairs at that
  joint itself, so nothing repairs them later. The old track keeps the across track nearest its own rail (its straight
  carry-on); the added track takes the fork's other leg, which is the across track on its side. Never a crossing pair.
- **The leg's last curve:** the leg's end eased onto the old single's point (its stored end ease) is laid again toward the
  added track, as a new pair is today (`lay_joins` stores each new pair with its ramp). Only that end ramp moves.
- **Why nothing simpler:** joining the new track to the leg while keeping the fork fails on geometry: one end cannot meet
  two partners a track apart (`lay_joins` already drops the pair it cannot meet), so either the leg moves anyway or the
  new track bends into the old one's point (version A). Leaving it loose is the bug. Re-pairing every equal-count joint
  on load would be a repair pass over every save; the edit is the one place the count changes.

## Track rules
- Enforces R66, R9, R90 (the added track's end takes the way of the track it joins), R5 (it finishes on the rail it
  joins), R3 (only the leg's end ramp moves, in the edit that evens the count).
- **0 rows added, 0 removed, 1 rewritten (shorter).** R66 needs no words: a fork is not "one to one". R13 drops "track
  additions and", 25 words: "Crossovers are deletable pieces, joins are stored at laying and survive deletions, and new
  tracks fan onto a lone loose end beside a through track." R66's check column gains the new test.
- docs/track-and-service.md, the three sentences that say the opposite, rewritten in place: the Add a track paragraph
  ("Existing pairs and ways stay put"), and the joints paragraph ("tracks can fan into one track even when both pieces have
  the same number of tracks"; "Deleting or adding a track changes no other track's joins").

## Changes, by file and function
- **net/conns.rs `store_joins`**: one new helper, `fork_leg` (name free), used by both places a new end looks for a
  partner: the added-ends pass (Add a track, `Op::Laid` with `added`) and the fresh non-loose pass (the panel's track count,
  whose new end arrives with id 0). When a new end at a two-port joint finds no free end across, and the across port has
  as many ends as its own port, it takes the across end on its side that is joined to its placed neighbour while that
  neighbour also joins another across end: the neighbour's pair to it goes, the new pair goes in. Junctions (three or more
  pieces) keep today's rule (T-6718: a third port must not cost the single its fan). The doc comment's "never merging"
  line is rewritten to say this.
- **world/reroute.rs `lay_joins`** (only if needed): the handed-over leg's end goes into the edit's eased ends so `end_ops`
  lays its ramp toward the new track and the new track's end meets the leg at the leg's laid offset, by the same R6 blend
  as any new pair. Read `ends.rs` `end_eases` and the `unmet_joins` loop first; if the leg's stored end ease cannot be
  cleared there without a new field, stop and report.
- Both writers already reach `store_joins` through `lay_joins`: `wasm/crossings.rs` `segment_ops` (the +) and
  `wasm/rebuild.rs` `edge_ops`/`widen` (the panel). Neither changes.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `store_joins` | net/conns.rs:759 | world/reroute.rs:38 (`store_joins_ops`), from reroute.rs:64 (`lay_joins`); bench.rs:168 |
| `lay_joins` | world/reroute.rs:51 | world/ops.rs:451, world/reroute.rs:184, wasm/mend.rs:247, world/history.rs:551 |
| `segment_ops` | wasm/crossings.rs:447 | crossings.rs:238, :357 |
| `add_tracks_on` | addtrack.rs:110 | crossings.rs:464, :606; addtrack.rs:285, :470, :652 |
| `widening_recs` | tracks.rs:516 | addtrack.rs:121; tracks.rs:535 (`Tracks::widened`, used by rebuild.rs:862 `widen`) |
| `extend_tracks` (precedent, untouched) | loops.rs:456 | loops.rs passing-loop extension |
| `keep_rebuild_conns` (skips kept ids, untouched) | wasm/rebuild.rs:674 | rebuild.rs:1242, :1284, :1311 |
| fork at the joint, in tests | `scenes::single_off_double` (wasm/tests/scenes.rs:302) | addtrack_tests.rs:135 (t6612), oneway_tests.rs:221, polylines_tests.rs:989 |

## Deletes
- The "never merging into an already-joined track" wording in `store_joins`' doc (it stays true; the fork hand-over is
  named instead).
- `t6612_add_track_beside_a_single_keeps_its_joins`'s two assertions that the old single keeps both pairs and the new
  track joins nothing (replaced, see tests).

## What the player will see
Doubling a single main line (the + or the track count in the panel) where it runs into a double, a double-platform
station or a station's passing tracks: the new track carries on into the double's track on its side and the old track into
the other, so trains can pass there. At the joint, the double's track on the new track's side loses the short curve that
bent it onto the single and runs straight into the new track. Lines through the joint are routed again and may use both
tracks. One changelog fix item (track). No new player text.

## Not asked for
- With the + on Auto side, should it prefer the side where the new track can take a fork's leg? On a station's passing
  tracks only the passing-track side can join through; the other side still ends loose. Left out of the build (it would
  change which side the + picks elsewhere too).
- Should the same hand-over happen at a junction (three or more pieces meeting)? Left out; T-6718 chose to keep forks there.
- Idea: drawing a second single beside a single that forks into a double (R70) has the same bottleneck; the same helper
  would cover it.

## Edit time
- No whole-world scans. The helper runs only at the nodes `store_joins` is already given (the new track's two end nodes),
  once per new end. No cache skipped, nothing per preview beyond what Add a track already does.

## Derived state
- None. Joins and end ramps are stored; the edit writes them once.

## Production files
- `sim/src/track/net/conns.rs#store_joins#fork_leg`
- `sim/src/track/world/reroute.rs#lay_joins` (only if the leg's ease needs it)
- `sim/src/track/wasm/addtrack_tests.rs#t6612_add_track_beside_a_single_keeps_its_joins#t7168_doubling_a_single_into_a_double_joins_through`
- `docs/track-rules.md` (R13 row, R66 check column), `docs/track-and-service.md` (the three sentences above)

## Done, tests, fixtures
- **New `t7168_doubling_a_single_into_a_double_joins_through`** on `scenes::single_off_double(None)`, both writers (the + with
  side 0, and `rebuild_pieces(&[single], &[], 99.0, 0, 2)` as t6612 does): at the joint, two one-to-one pairs and no fork;
  the old single keeps its id and its straight partner; the new track's partner is the double's track on its side; every
  rail except that track's end ramp is kept (`assert_rails_kept`); line L still runs; undo restores the save exactly.
  A second case on a station's passing tracks on a single (station tool, `TEMPLATE_SIDE`, 2 platforms, as `single_off_double`
  lays "Loop"), doubled on the passing-track side: the passing track carries straight into the new track.
- **t6612** keeps its fixture; its expectations become the new joins. This changes an expected result: covered by her yes
  on B, so the builder doesn't ask again; with A, it asks.
- Must pass unchanged: `t6491_added_tracks_join_free_tracks_they_line_up_with`, `t6491_an_added_track_never_merges`,
  `t6491_added_tracks_join_each_other_in_any_order`, the T-7157 tests. If one fails, stop and report it with what it expected.
- Done command: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes can move at the joint);
  `node trainworld/checks/held-saves.mjs` (old saves' joins are not re-paired: their ends have ids, so expect no route
  change; any change is a stop); `node trainworld/checks/gates.mjs --change fix`.
- Budget row: "Trip figures, sim". No game run needed (Rust only); the orchestrator's NYC figure diff at landing.

## Estimate and builder
- Similar: T-6718/T-6612 (+107 -157, the same functions, several reruns), T-7157 (+136 -24, about 100 min launch to land),
  T-7175 (+297 -90, about 70 min).
- About 120 lines: **75-90 min**, Gemini Neon. The leg's end ramp is the risk; the stop rule above keeps it inside the cap.

VERDICT: simplest (for B; A is smaller but leaves the pinch, and needs no goal call)
