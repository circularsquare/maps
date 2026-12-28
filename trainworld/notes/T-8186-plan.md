# T-8186 plan: track crossing less than a level apart beside a junction is refused again

Track lead, 12-28. [M] = measured on Anita's save by the orchestrator's agent, [R] = read, [I] = inferred. I ran nothing.

**Hers, 12-28**, Tong Mi, Hong Kong: "it also says theres a junction when there isn't." On letting such track through because it is live: "this is dumb. we should refuse it." And: "we should never be stopping refusing by just like overriding all refusals. thats ridiculous." This replaces the version of 7a93804e0, which let it through.

## Cause
- [M] Red (double 25) passes under yellow's single 37, 98 and 111 m north of the mouth (node 35), 5.3 and 6.0 m lower. A level is 8 m.
- [R] T-8098 (2ee934121, this morning) works out which of two track ends lies left by whether their rails cross within 200 m (`compile.rs` `rail_pairs_hit`, `order_ends`). It never looks at heights, so a pass underneath counts as the two swapping sides at the node, and `moves_cross` makes their trains wait.
- [M] Line 2's trains wait 304 s there in the high period, at 100% use. Those two pairs are the only ones at the node.
- [R] The crossing isn't in the list of flat crossings: `find_crossings` leaves a branch's crossing beside its own junction to the node (`parts_across`). So it is counted once, at the node, and nobody looks at its height. That is also why less than a full level was allowed there, against R11: the center lines cross 5.71 m apart, which is refused anywhere else.

- [R] How it came in: until T-7617 (80fbad913, 12-24; live since 0.5.2, 12-26) such a crossing was refused as less than a level apart. T-7617 leaves a branch's crossing beside its own junction to the junction, so that a flat branch isn't refused, and that test never asked for heights. An accident, not a decision.

## Rule
None changes. R11 holds beside a junction too: "Tracks on different levels never meet unless a ramp joins them, and can't cross less than a full level apart." R84 keeps its text. **An exception to a refusal says yes only to the case it was made for:** here, a branch that crosses the track it leaves on the same level.

## Change
1. `net/rail_end.rs`: `parts_across` and its height test become one question, "is this crossing the junction's own": the ends lie apart and only part (as now), and both tracks are level and at the same height there, the test `find_crossings` already has for a flat crossing. Not at the same height: it is an ordinary crossing, and is judged as one (full level apart: fine; less: `CrossKind::Bad`, refused).
2. Both callers ask it: `find_crossings` (`net/derive.rs`) and `flat_spans` (`wasm/bridges.rs`), which looks for crossings when the drawing tool places its ramps. Today that one skips the junction's own crossing too, so [I] a ramp is laid straight through it. Afterwards the tool sees it and puts the ramp past it where there is room.
3. The refusal and its text are those of any such crossing. No new string.

**Track already built** stays, runs as now (its trains go on waiting there) and gets the red mark a too-close crossing has elsewhere. An edit beside it isn't refused for it (`new_faults` in `world/history.rs` lets a fault that was there before pass: prove it with the test below). Blueprints with one can't be constructed until they are redrawn. Nothing is converted.

## Count first, on the held saves (the orchestrator's agent has this)
Every crossing skipped by `parts_across`, with the height difference, whether a ramp is involved, built or not. **Stop and report** if more than a few are under 1 m apart: those would be ordinary branches whose ramp starts right at the junction, and the tool then has to start such a ramp later before this can land.

## Check
- A row in `wasm/edit_table_tests.rs`, and one test on R11's row (four tests now): a branch off the far rail of a double, crossing the near rail beside the junction. On one level: accepted, as today. Drawn to go a level down with room past the crossing: accepted, and the two are on one level or 8 m apart where they cross. With no room: refused as less than a level apart. Fails on master for the last two.
- In the same test: such a crossing laid without checks (as built in 0.5.2), then an edit to a neighboring piece: accepted.
- **A check that knows no exceptions**, over the held saves and after each row of the edit table: any two pieces whose rails cross more than 25 m from a node they share are on one level, a full level apart, or listed in `net.crossings`. Not at every edit in the game. It is what would have caught this on 12-24. If it finds more on master than this fault, list them and go on (T-8190).
- Played: her save, the red track at Tong Mi drawn again from the station's north mouth: accepted with the ramp elsewhere, or refused with the text. One picture of each.
- Changelog, area track, a fix: "fixed track next to a junction being allowed to cross other track less than a level apart".

Edit time: two height reads for a crossing already found. Size: about an hour, Opus. After T-8185.

## Production files
trainworld/sim/src/track/net/rail_end.rs#parts_across, trainworld/sim/src/track/net/derive.rs#find_crossings, trainworld/sim/src/track/wasm/bridges.rs#flat_spans, trainworld/sim/src/track/net.rs#*, trainworld/sim/src/track/wasm/edit_table_tests.rs#*, trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md

## Verdict
VERDICT: simplest (one height test in the one exception; no new rule, no second kind of junction crossing)
derived state: none
visible: track that crosses less than a full level apart beside a junction is refused, as everywhere else
goals: a refusal comes back that goal Track 4 names (a full level from track it crosses without joining), at her word
