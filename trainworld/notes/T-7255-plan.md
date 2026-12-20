# T-7255 plan: the reach tool follows trains, turning back and crossovers included

**Call made mid-build, 12-20 14:10 (orchestrator, answering t7255's question 1):** (1) for now, and it never lands: keep t7255_reach_time_real_saves ignored in your tree for the bench run only, report with the gates refusal on that one test named as expected, and put your timings in the report (NYC 20 seeds 5.4 ms, Asia 24.6 ms). It is deleted before landing, after the master-vs-tree bench. Don't touch R27's tests. Question: "gates.mjs --change feature refuses t7255_reach_time_real_saves in wasm/reach_tests.rs as an unnamed new track test, while R27 already has the max 5 rule tests. Options: (1) keep t7255_reach_time_real_saves in reach_tests.rs as the plan asks for the bench builder and let landing override or drop it after timing; (2) put it in R27 Check replacing one of the 5 tests; (3) drop it now (already ran: NYC 20 seeds 989 rows 5.4 ms, Asia 20 seeds 6212 rows 24.6 ms). I would pick (1) so the bench builder can run master-vs-tree before landing."

**Call made mid-build, 12-20 14:17 (orchestrator, to t7255):** review findings: trainworld/notes/T-7255-review.md (Opus). Fix: put reach_gap and reach_single_loop back in R27's Check column; restore master's step order in Pass::next (shunts after candidates) so the router is unchanged; add the plan's DECISIONS.md line. Keep the ignored timing test for now (it goes after the master-vs-tree timing run, before landing). Then agent_cargo.py test --full and gates, and report. Ask before you change an existing test's expected result, loosen a check or change a rule.

**Call made mid-build, 12-20 14:21 (orchestrator, answering t7255's question 1):** (1) b: R27 keeps its original 5 tests, and the two new test bodies fold into reach_double_line and reach_single_loop (fewer tests overall, which she wants). (2) Fine: put the exact DECISIONS.md line in your report; I add it at landing. Question: "Two worker-rule/gate conflicts on the review fixes: (1) Putting reach_gap and reach_single_loop back in R27 Check alongside reach_paints_every_line_entry and reach_shunts_past_a_switch makes 7 tests, which gates.mjs refuses (max 5 per row). Options: (a) keep the 5 tests (her_r3, t5426, reach_double_line, reach_paints_every_line_entry, reach_shunts_past_a_switch) since reach_gap and reach_single_loop remain in reach_tests.rs; (b) put reach_gap and reach_single_loop back (5 original tests) and fold the two new test bodies into reach_double_line and reach_single_loop; (c) list all 7 in R27 and le"

**Call made mid-build, 12-20 15:47 (orchestrator, to t7255):** Timing done (master vs tree, NYC and Asia: at most 1.65x master ms/row, under the 2x stop rule) and the Opus visual review passed (artifacts/trainworld/review/t7255-visual.md). Last step: delete the ignored test t7255_reach_time_real_saves from reach_tests.rs, add your DECISIONS.md line (the one from your report about reach_from not running stubs_use_single), run agent_cargo.py check, the reach tests and node trainworld/checks/gates.mjs --change feature, and report Fate: done.

Her words, 12-20: "this looks ok but i want it to work with turnarounds. like it should highlight all track that is
reachable by any train from the starting point. should follow the same turning / other requirements as trains
otherwise its not that useful". Later 12-20: she'd like it "using crossovers". Written against master 3d52d9352 (no
commit since the first draft's 4c65180e9 touches these files). Paths under `trainworld/sim/src/track/`. Nothing run.

**Read this first (differs from the first draft, 9c).** The first draft left out the crossovers the game would lay
and called that "answered no, 12-20"; no such answer is on record (asks-log, handoff) and her later word asks for
crossovers. This plan reads "crossovers" both ways: crossovers already on the map (landing 1, as stub turns) and
crossovers the game lays when a line turns back (landing 2). Together they are over 90 minutes, so they split:
- **Landing 1 = T-7255:** one step function shared by the router and the tool, built track only. 60-75 min.
- **Landing 2 = a new task for the orchestrator to file** (line track-drawing, "Reach tool counts crossovers the game
  would lay", after T-7255): the candidate crossovers join the shared step function. 45-60 min. Sketched below.

## What is wrong today
`reach_from` (wasm/reach.rs) builds its own steps: `moves_from` everywhere, `turns_from` where `turn_point` holds,
no stub turns, no shunts (T-7205 plan; docs/ui-building.md "It excludes shunts and stub turns"). On double track
each track is one way, so a train turns back only by a stub turn over a crossover or a shunt past a branch. The tool
leaves the whole return track grey, which is her complaint. It also reads `table_d`, which drops a stub turn's
wrong-way legs that the router walks (`entry_d`).

## Simplest model and invariant
- **One step function, shared.** `Pass::next` (net/cycle.rs) is where the router decides what a train arriving on an
  entry may do next: moves (`moves_from_bent`), turns (`turns_from`) where it may turn, stub steps (`stub_steps`, a
  reversing one only where it may turn, `stub_shunt_out_ok` ones skipped right after a shunt), a shunt's ways out
  (`shunt_out`) right after a shunt, and shunts (`shunts_from` + `shunt_walk` + `shunt_back`) where it may reverse
  partway, all filtered by `FarTurn::barred` and `entry_d`. That composition moves out of `Pass` into
  `Network::train_steps` (new `net/steps.rs`) with its lazy per-entry cache. `Pass::next` prices the steps in seconds
  and adds its candidates; `reach_from` prices the same steps in metres. No second copy of the rules exists.
- **"Any train"** is the router's own permissions for an open normal line with an Auto stop wherever one fits:
  it turns back wherever `turn_point(p)` holds (an Auto stop matches `stand_at` = `stop_point` on the arriving track
  and side, the same test, and track ends are in both; lent turn points are a subset); it may shunt wherever
  `shunts_from` offers (only circle lines lock that); its train is one car, `shunt_m(&[])` = 60 m, and shunts walk
  with no stops of its own; its kind is the start piece's (`FarTurn { tram, mirror: &[] }`), as today.
- **Invariant:** a track part is reached in a direction exactly when some sequence of `train_steps` from the point
  gets a train onto it that way, turning where any train may. Every entry a routed line runs on is painted, and
  nothing is painted that no step leads to.
- **Why nothing simpler works:** adding stubs and shunts inside reach.rs is the copied rule set she ruled out (the
  after-shunt exits, the stub filter, the barred filter and the turn gate would exist twice). A dummy `Pass` for a
  fake line drags in layers, lends and stop matching that "any train" doesn't have.
- **Known gap, by design:** the router's whole-path check `stubs_use_single` (two Ys offering opposite halves of one
  stub turn) isn't a step rule; a leg reached only through such a half turn can show reached. Rare; DECISIONS.md.

## Distance and colouring
Distance is the **shortest train path in metres**. A turn back adds 0 m, a stub turn its wrong-way legs
(`entry_len`), a shunt 2 x 60 m = 120 m. Ramp, grey, readout and row format are unchanged; the app does not change.
A shunt's partial legs are not painted (the in-leg is reached anyway when a move leads onto it). After a shunt the
search sits on a separate state keyed by entry, feeding the after-shunt exits and giving no row.

## Changes (landing 1)
- **New `net/steps.rs`:** `StepCache` (moves, turns, ways_out, stubs, shunts per stop set: the five built-track
  fields of `Successors`, which keeps `candidates` plus one `StepCache`), `StepRules` (may turn, may shunt with its
  stop-set slot, `shunt_m` and stops, after a shunt, the `FarTurn`), `Step { q, time_s, kind }` with kind Move {bent},
  Turn, Stub {rev, slow_s}, ShuntOut, Shunt {secs, metres}, and `Network::train_steps`. Its body is `Pass::next`'s
  built-track part, moved, same laziness; `time_s` is the `entry_time(q)` the cache holds today, filled once.
- **net/cycle.rs `Pass::next`:** calls `train_steps` and maps each kind to today's seconds, reading `time_s` from the
  step (no `entry_time` on a cache hit; shunt still `tc + total - time_s`, so costs stay bit for bit). Its return
  tuple and `search` are unchanged. Candidates still come after built steps; order can't change, since candidates
  need a stop or turn point and shunts need neither (Neon's check).
- **net/propose.rs `cands`, `into_cands`:** take `&mut Successors`; only the field path changes, if any.
- **wasm/reach.rs `reach_from`:** steps through `train_steps` with the "any train" rules. `dist` keyed by `entry_d`.
  A Shunt step pushes `(q, after shunt)` at metres so far + 120 m (never + `entry_len(q)`). A popped item whose
  metres exceed its state's best is stale and skipped. `track_reach` unchanged.
- **docs:** ui-building.md reach paragraph: "allows turns at served platforms and track ends where the routing tables
  permit them. It excludes shunts and stub turns." becomes "turns back, shunts and makes stub turns wherever a train
  with a stop there could, by the router's own steps." DECISIONS.md one line for the gap; code-map.md a line for
  `net/steps.rs`.
- **Track rules:** 0 rows added, removed or rewritten. R27's Check column gains the new test names.

## Landing 2 (its own task): crossovers the game would lay
- `build_cands`, `turn_fits`, `far_cand` (net/propose.rs) read only the network, `FarTurn`, `any_room` and three
  memo maps (`room`, `xo_room`, `turn_room`). They and the maps move from `Pass` into a `StepCtx` in steps.rs that
  `Pass` owns, and `Successors.candidates` joins `StepCache`. `train_steps` gains a rule "may lay crossovers" giving
  turnback candidates where it may turn (non-far ones only if `turn_fits`) and same-way ones at a part start (mid
  anywhere: a new line lays with `MidRun::UntilClosed`). `Pass` keeps its own gating: `off.disabled`, `mid.allows`,
  `any_room` marking `short`, the far/free turn pricing, `into_cands` (its entries are a subset of the turnback
  candidates' entries, so reach loses nothing) and clash resolution.
- `track_reach` sets the rule from `turnbacks_enabled()`: with automatic crossovers off the game lays none, so the
  tool counts none. A candidate step costs its span, (s1_dm - s0_dm)/10 m; a far one's run past the platform is not
  added (a lie of a few hundred metres at most, in DECISIONS.md).
- Track rules: 0 rows; R80 and D1's code column name `steps.rs` for the moved functions. Test: on `double_line()`
  with its scissors deleted and automatic crossovers on, the return track is reached; with them off, it is not.

## Readers of what moves (grep, master)
| Thing | Readers | Owner after |
|---|---|---|
| `Successors` built fields | cycle.rs:530-536, :710, :781, :817, :822, :826, :830, :854, :990-991 | `StepCache` (steps.rs) |
| `Successors.candidates` | propose.rs:105 (landing 2: to `StepCache`) | cycle.rs, then steps.rs |
| `Pass::next` | cycle.rs:814 (def), :994 (only caller) | cycle.rs, built part from `train_steps` |
| `FarTurn::barred` | shunt.rs:45, :227; cycle.rs:795-796 | shunt.rs (now also read by reach) |
| `cands` / `into_cands` | propose.rs:103, :267; cycle.rs:840, :1002, :1006 | Pass |
| landing 2: `build_cands`, `turn_fits`, `far_cand`, `room`, `xo_room`, `turn_room`, `any_room` | propose.rs:106, :129, :151, :155, :173, :189, :272-273; cycle.rs:719, :787, :842-843, :1405-1406 | `StepCtx` (steps.rs) |
| `reach_from` | reach.rs:8, :59 | reach.rs |
| `track_reach` rows (format unchanged) | app workers/clockQueries.ts:32; map/trackReach.ts:93-96, :109-112 | reach.rs |
| other searches composing the same calls | wasm/order_table.rs:85-86, :176-180 (hop-time lower bound for stop order, no shunts) | left as is: a bound, not a route; named for the code health review |

## Deletes
- reach.rs: the inline `turn_point(p).then(|| turns_from(p))` + `moves_from` step list and the `table_d` read.
- cycle.rs: `Pass::next`'s inline lazy fills for moves, turns, ways_out, stubs and shunts (moved, not copied).
- ui-building.md: "It excludes shunts and stub turns."
- reach_tests.rs `reach_double_line`: the assertions that the westbound track stays unreached (the comment "Neither
  one-way rail can reverse there by turns_from" and the `r[5].is_nan()` check). Her ask reverses them; this plan is
  the approval for that expected-result change.
- Landing 2: the three memo fields and `any_room` on `Pass` (moved to `StepCtx`).

## What the player will see
In the eyedropper mode, track a train can reach by turning back is coloured too. On double track the return track is
coloured past the first station or crossover where trains can turn, and the far side of a junction where a train can
reverse past the switch. Grey means no train can get there from the point. Distances count a shunt's extra 120 m or
a stub turn's wrong-way stretch, so colour can jump a little there. After landing 2, with automatic crossovers on, a
station on double track with no crossover yet also counts as a place to turn back. No new control, text or setting.

## Not asked for (out of the build until she says yes)
- **Colour by travel time instead of metres**, turnaround minutes included. A different tool; I'd leave it.
- **A small mark where the path turns back**, so a gap only a turn bridges is easy to spot.

## Edit time, hover cost, derived state
- **Edit time:** nothing new runs on an edit with the mode off; the router keeps its per-entry cache and laziness.
  Stop rule: `agent_cargo.py test --full` passes with no expected result changed outside reach_tests.rs, and one
  `edit_bench` NYC run against master in the same run (orchestrator's builder) shows no step change.
- **Hover cost:** the tool searches once per newly hovered part, in the clock worker, latest ask wins, "Calculating"
  meanwhile. It now reaches both ways of most track (about 2x the states) plus a shunt check at each branch, landing
  2 a crossover check per state on 2+ track. Guess 2-3x today, tens of ms on NYC, hundreds on her Asia save.
  Measured: an ignored test `t7255_reach_time_real_saves` loads `T-007-real-nyc.save` and `asianita-day568.save`
  (`mend_tests::load_real`), calls `track_reach` on 20 fixed seeds (every Nth built part), prints ms and rows. It
  calls only `track_reach`, so the bench builder runs the same file on a master tree and the task tree back to back
  under the core hold. Stop rule: ms per row returned more than 2x master's (CLAUDE.md's step size) stops the build
  for a report; total ms is reported either way. Same test, same rule for landing 2 against landing 1.
- **Derived state:** none. Nothing is stored; the app's answer stays keyed by world snapshot.

## Tests (wasm/reach_tests.rs; fixtures `double_line()`, `single_loop()` from wasm/tests/scenes.rs)
- `reach_double_line` (rewritten): from the eastbound track at 1000 m, the westbound track is reached after East's
  stub turn, and the eastbound west of 1000 m after West's. Seed A stays empty (one-way).
- `reach_paints_every_line_entry` (new, the invariant): on `double_line()`, from the first entry of line L's
  `line_path`, every entry of that path that is not a shunt's partial leg is reached the way L runs it.
- `reach_shunts_past_a_switch` (new): branch and Spur set up as `her_r3_reverse_right_past_a_switch`
  (her_cases_tests.rs). From the branch heading to the switch, the main past the switch is reached at the switch's
  distance + 120 m.
- `reach_gap`, `reach_single_loop` unchanged and must pass. Ignored `t7255_reach_time_real_saves` as above.

## Production files (landing 1)
- sim/src/track/net/steps.rs (new: `StepCache`, `StepRules`, `Step`, `Network::train_steps`)
- sim/src/track/net.rs (mod line)
- sim/src/track/net/cycle.rs#Successors#Pass::next
- sim/src/track/net/propose.rs#cands#into_cands (field path only, if needed)
- sim/src/track/wasm/reach.rs#reach_from
- sim/src/track/wasm/reach_tests.rs#*
- docs/ui-building.md (reach paragraph), docs/track-rules.md (R27 Check column), docs/code-map.md, DECISIONS.md
Landing 2 adds: net/propose.rs#build_cands#turn_fits#far_cand, net/cycle.rs#Pass#Pass::new#Pass::next,
net/steps.rs#*, wasm/reach.rs#reach_from#track_reach, docs/track-rules.md (R80, D1 code column).

## Done command and budget
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the router's hot path moves), the ignored
timing test (`-- --ignored --nocapture t7255`), `node trainworld/checks/gates.mjs --change feature`. Budget row
"Trip figures, sim", plus the `edit_bench` NYC run and the master-vs-tree timing run (orchestrator's builder). No app
change, so no WASM build or game run. Optional screenshot on her Warsaw save (docs/test-scenes.md, Line 3 near
Legionowo). Changelog: one raw item, area build, `--note "extends T-7205"`: "The track reach eyedropper counts turning
back, shunts and stub turns, as trains do". Landing 2 folds into it (`--note "extends T-7255"`).

## Goals check
Serves Track 3 ("Trains run only on the track you can see, and turn back only where that track lets them"). No
refusal or rollback. Performance 1 and 2: the router keeps its cache and the edit_bench rule checks it; the tool
itself is used by few players, and its hover time is measured against master.

## Neon's check (notes/T-7255-check.md), finding by finding
Both fixes taken: `Step` carries the cached `time_s`, and `reach_from` pushes shunt arrivals at + 120 m and skips
stale pops. Its step-order and readers findings agree; `FarTurn::barred` at shunt.rs:227 is added to the table. The
check predates the crossovers split, so landing 2 needs its own check.

## Estimate and builder
Landing 1: about 160 lines (steps.rs 80, cycle.rs -50/+25, reach.rs +30/-10, tests 70), sim only; T-7205's sim part
was planned at 40-50 min for 140 lines, plus the router refactor and full suite: **60-75 min, Neon**. Landing 2:
about 120 lines, mostly moved (propose.rs to steps.rs) plus one test: **45-60 min, Neon**.

VERDICT: simplest
