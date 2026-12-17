**Call made mid-build, 12-17 17:13 (orchestrator, to t6889):** Orchestrator: you've run agent_cargo.py test t6889_ 3 times without a pass. Stop rerunning. Report now: each failing test, what it expected and got, your read of the cause (your change, the test setup, or the plan's premise, for example the router not proposing a candidate in her case), and end with Fate: left. A diagnosis on another model comes next.

**Call made mid-build, 12-17 17:29 (orchestrator, to t6889):** Orchestrator, after an Opus diagnosis (notes/T-6889-diagnosis.md in your tree; read it first): two faults in the new code, the test scene and plan are sound. 1) pair_walk.rs split_pair must check the raw tracks_into targets without turn_step_clear (that filter refuses every single joined to the double by a Link, which is how players and one_way_legs draw them): exactly one target each, on two different 1-track pieces. 2) spot_past_split and plan_crossover_across must measure both singles at their tracks (centreline plus track_off_at, scaled by k_at), for the gap, the S sizing and the S itself, and set the crossover's end offsets from track_off_at as plan_crossover_ex does with off_a and off_b. The tests' full path is track::wasm::crossovers::turns::turns_tests::t6889_ (turns.rs is a child of crossovers.rs). Then the two tests, her Friesenstrasse test, the full suite once, track-rules Code/Check columns, the changelog item and gates.mjs --change feature, and report. Ask before changing a test's expected result, loosening a check or changing a rule; fix everything else and carry on.

**Call made mid-build, 12-17 17:57 (orchestrator, to t6889):** Stop here: you've run t6889_her_friesenstrasse_gets_an_auto_crossover 3 times without a pass. Don't run it again or change more code. In notes/T-6889.md write: what the test expects and what it got on the last run (the assert lines), which of the diagnosis's two fixes are in and what each changed, and your read of why it still fails. Then report with Fate: left. A separate diagnosis takes it from there.

**Call made mid-build, 12-17 18:12 (orchestrator, to t6889):** Second diagnosis (Opus): notes/T-6889-diagnosis-2.md in your tree; read it first. Neither of your guesses: the crossover is found and laid, but plan_crossover_across gives the single no pis (center_gap 0.012 m is under the 0.05 m cut-off), so it is a straight chord about 0.17 rad off each leg's heading, and the commit refuses it (NodeHeading at nodes 340 and 341, shown to the line as LinePath). Fix, in plan_crossover_across only: drop the empty-pis fallback and build the single from the two oriented ends, first pi on A's tangent line at n_a, last pi on B's tangent line at n_b (one pi where the tangent lines cross, as in her save; the two-pi S for the straight parallel legs of your synthetic tests). Before writing it, grep for an existing helper that fits a piece between two nodes keeping both headings; if one exists use it and shrink plan_crossover_across to it. Remove your temporary eprintln lines. Then run her Friesenstrasse test once. If it passes: the full Rust suite (agent_cargo.py test --full), docs/track-rules.md, the changelog item, gates.mjs --change feature, and report. If the commit refuses for any other reason, stop at once and report Fate: left with the issue: a design round decides the next step, not another patch. General rule for the full run: fix your own code and carry on; ask with question.py before you change a test's expected result, loosen or skip a check, or change a rule.

**Call made mid-build, 12-17 18:29 (orchestrator, to t6889):** Review findings: trainworld/notes/T-6889-review.md on master (Opus, VERDICT FAIL). Its PLAN CHANGE is settled as the plan already says: revert your compile.rs:915 change (stub_crossover / mark_laid_crossovers marking plain singles between junctions as crossovers on saves of levels 8 to 15, which blocks Add track); the plan never asked for it. Also fix its other findings: build the preview from the laid vertices, and share the spec-matching rule with find_piece_for_spec instead of a second copy in find_singles_for_spec. Then run her Friesenstrasse test once and the full suite (agent_cargo.py test --full), gates.mjs --change feature, and report. General rule: fix your own code and carry on; ask with question.py before you change a test's expected result, loosen or skip a check, or change a rule.

Title: Automatic turnback crossover between two singles past a split
Context: Her Berlin case (Friesenstrasse, 12-17): the double ends just past the platform and splits into two singles, so the stop is refused for lack of room. She picked option A, a second way to place the crossover used only there; about 90 min of Neon after T-6823.
Goal: Where a double splits into two singles right past an end station, the game lays the turnback crossover between the singles instead of refusing the stop.

# T-6889 plan: the placer lays the turnback crossover past a split (landing 2 of 2, after T-6823)

## Calls from the plan check (orchestrator 15, 12-17, notes/T-6889-check.md)
- The offer path: `crossovers.rs` `apply_offer_inner` resolves a `CrossoverSpec` across two singles through `plan_crossover_across` when `find_piece_for_spec` finds no piece, so an offered or auto-applied crossover past a split lays instead of failing with `Issue::LinePath`. Production files add `crossovers.rs#apply_offer_inner#find_piece_for_spec`; one test covers an offer accepted past a split.
- `crossover_s` returns four points (both ends and two inside); the new piece's `EdgeData.pis` takes only the two inside points, since its ends are the split nodes.
- From T-6823's review: `lines.rs` `line_plan_info` counts Construct's crossovers by `is_crossover_single || is_auto_turnback`, so the crossover laid past a split is registered as an automatic turnback (as `lay_turn` registers the others), and one test checks Construct counts it.
- The crossover mark (her 12-17: "if it makes things more consistent / easy to change in the future we should do it ... whatever is neatest"): `compile.rs` `mark_laid_crossovers` recognises a crossover by the same one definition T-6823 moves the other readers to, so a crossover between two singles carries the mark like any other. This replaces the plan's "Marks stay host-only" line. Production files add `compile.rs#mark_laid_crossovers`.

Written 12-17 against master b099c2e44, assuming T-6823 (`notes/T-6823-plan.md`) has landed. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing here was run. Her case:
`artifacts/trainworld/review/xover-berlin-2-2026-12-17.png`, diagnosis `artifacts/trainworld/review/xover-turnback-2026-12-17.md`,
design round `notes/T-6823-design.md` (option A, with the shared search loop and planner tail).

## Simplest model and invariant
- **Invariant (R1, R80).** Where a line's two tracks leave its end platform on one double and split into two singles
  within 450 m, a turnback crossover between the singles is laid when nothing fits on the double. Every crossover laid
  today is laid exactly where it is today.
- **How the second holds by construction.** The new placement runs only where `lay_turn`'s existing search has
  returned nothing, which today ends in "No room for a turnback crossover". No walk today steps through a split
  (`pair_on` needs one piece, `pair_past_merge` a plain joint, `connected_pair` one piece), so nothing the existing
  search finds lies past one: trying the split last is also R80's "nearest place that fits".
- **The split (her approved definition).** The double the two tracks run on past the platform ends, and each track
  carries on as its own one-track piece. Tried only when: the walk reached the double's end with no obstacle
  (station, junction) stopping it; each of the two tracks has exactly one onward track, on two different 1-track
  pieces; each single carries on through plain joints only, far enough for the crossover; and the whole crossover lies
  within 450 m of the platform.
- **Why nothing simpler works.** Joining the singles into a double moves her rails (Track 1); driving the draw tool
  from the placer fakes its pick state; option B moves every existing crossover, and she picked A.

## Scope: what is in, and what this plan cuts
- **In:** the arrival side turnback at an ordinary end station (her Berlin case, and the plain case of a double
  station splitting just past its platform), normal and aggressive fit.
- **Cut, each stays as today (refused, or drawn by hand since T-6822):**
  - **Far turns past a split** (`turn` is Some). Opening `far_turn_run`'s 1-track gate (shunt.rs:216, :242, the
    design round's fix) lays nothing alone: `far_cand` (propose.rs:171) never proposes a far turn past a split, as
    `walk_turnback_side` stops at the first 1-track piece (shunt.rs:112). The gate also prices far turns on doubles
    that run on into singles, so routes would move. It needs the router too, which she didn't ask for.
  - **The facing leg and Terminal termini.** Their scissors rule (`ensure_terminal_scissors`, `throat_crossover`)
    looks for crossovers on the double, so it would lay a new one on every edit.
  - **Mid-line lane changes** between split singles (her scope).
  - **An S spanning a joint on the arrival single:** the S lies on one piece of it; the other end may be on any piece
    of the other single. Her case fits (see the test's stop rule).
  - From the earlier plan: no new `TurnbackSpot` field, and no run of her save on master first.

## Track rules
- **Rows added 0, removed 0, rule wording changed 0.** R80 ("goes on its own tracks within 450 m of its platform
  where its round trip is quickest, else at the nearest place that fits one") already says this; today's code breaks
  it at a split, so this is the only sane reading.
- R80 Code column adds: `pair_walk.rs` `split_pair`; `wasm/crossovers.rs` `spot_past_split`, `plan_crossover_across`;
  `wasm/turns.rs` `lay_past_split`. R80 Check column adds `wasm/turns_tests.rs`
  `t6889_turnback_laid_across_split_singles`.

## Places that change
- **pair_walk.rs#connected_pair → new `connected_targets` + new `split_pair`.**
  - `connected_targets`: each slot's onward targets (`tracks_into`, filtered by `turn_step_clear`), today's lists
    `a` and `b`. `connected_pair` keeps its `keep` filter and its "same piece, same end, two slots" test.
  - `split_pair(net, e, w, slots)`: the two targets when each slot has exactly one, on two different pieces of 1
    track each.
- **wasm/crossovers.rs, new `spot_past_split`.**
  - Walk out from the arrival start with `walk_turnback_side` and `Walk::Throat`. The visitor stops on
    `anchor_obstacle_ex` as `spot_on_side_ex`'s does, and remembers the last step it continued from (cleared on a
    stop). Then `split_pair` at that piece's far end. Distance left: `THROAT_MAX_M` minus the distance walked.
  - Follow each single outward through plain joints only (`plain_joint_other`), up to the distance left. Arrival
    single A is `slots[0]`'s, B the other.
  - Search spans `[lo, hi]` of distance from the split along A, nearest first, `hi` on the same piece of A as `lo`.
    The B end is the projection of A's point at `lo` onto B; the gap is the distance between them. Lengths per
    anchor: least and wanted S for that gap, as `spot_on_piece_ex`'s `lengths` (`AUTO_XO_V` capped by `v_cap`, down
    to `S_LEAST_V`, or `min_radius` when aggressive).
  - Valid when: A's point at `hi` and B's point each pass `split_point_ok` on their own piece; A's `[lo, hi]` is
    clear of A's busy spans and B's point of B's (`busy_spans` or `busy_spans_aggressive`, the single's slot);
    `hi` is within the distance left.
  - Result: `(A piece, s at hi)`, `(B piece, s at the B point)`, aggressive flag.
- **wasm/crossovers.rs#spot_on_piece_ex → shared `slide_spot`.** Move the anchors (arc ends, aggressive platform
  anchors, 10 m steps), sort, and length step-down loop (the "curvature-proof sliding search") into `slide_spot`,
  taking the span, side, near limit, extra anchors, a per-anchor lengths function and the validity test.
  `spot_on_piece_ex` passes its constant lengths; `spot_past_split` passes the gap-based ones.
- **wasm/crossovers.rs#crossover_span_ex → shared `split_point_ok`.** The per-point checks (`SPLIT_ROOM` from the
  piece's ends, `split_plan` snapped point projected back within `PROJECT_EPS`, not on a ramp,
  `split_blocked_by_other_platform`) move into `split_point_ok(e, s, slots, aggressive)`, called for both ends by
  `crossover_span_ex` and for each end by `spot_past_split`.
- **wasm/crossovers.rs, new `plan_crossover_across`.**
  - One `Op::Split` on A at the A point and one on B at the B point, read back by a partial sketch as
    `plan_crossover_ex` does. Each single's two halves link to each other at its new node.
  - The crossover links A's outer half (away from the split: the train arrives on it) at A's node, and B's inner half
    (toward the platform) at B's node.
  - Shape: `crossover_s`'s two-arc S on A's piece, offset 0 at A's point to the signed gap at B's (give `crossover_s`
    the two offsets instead of slots if that is the smallest change), stored as the single's own vertices with zero
    offsets, as a drawn single is; `ends.rs` eases its ends onto the rails. It returns a `PlannedCrossover`, so
    `lay_plan` records it unchanged (way 3, built only where both singles are).
- **wasm/crossovers.rs#plan_crossover_ex → shared `assemble_crossover`.** The tail both planners share: ops (splits,
  each half's `Op::Edge`, `Op::lay` of the single, `Op::Conns` per node) and the `PlannedCrossover`.
- **wasm/crossovers.rs#PlannedCrossover:** `halves` and `halves_data` become lists, in split order (three for one
  piece, four for two). Their two test readers index them as before.
- **wasm/turns.rs#lay_turn, new `lay_past_split`.** Where the existing search finds no spot and `!facing`,
  `turn.is_none()` and `!need.is_terminal`, try `spot_past_split` normal then aggressive, plan with
  `plan_crossover_across`, and `lay_plan` it with the two singles' track keys. Everything before that is unchanged.

## Readers, from a search (owner: `wasm/crossovers.rs` placer)
- `connected_pair`: pair_walk.rs:60 (`pair_past_merge`), :72 (`pair_past_junction`).
- `spot_on_piece_ex`: crossovers.rs:1128 (`spot_on_piece_budget`), :1303 (`spot_on_side_ex`); turns.rs:335 (`lay_on_part`).
- `crossover_span_ex`: crossovers.rs:672 (`plan_crossover_ex`), :1199 (`spot_on_piece_ex`).
- `plan_crossover_ex`: crossovers.rs:668 (`plan_crossover`), :2119 (offer); turns.rs:339 (`lay_on_part`), :422 (`lay_turn`).
- `PlannedCrossover.halves`, `.halves_data`: crossovers.rs:2291, :2294 (`lay_test_turnback`); oneleg_tests.rs:61, :64.
- `lay_turn`: turns.rs:320 (`lay_candidate`), :708 (`ensure_terminal_scissors`, facing and terminal: never reaches
  the new path).
- Unchanged: `walk_turnback_side`, `far_turn_run`, `far_cand`, `TurnbackSpot`. `placed_turnbacks`, saves, undo and
  drops key by single and end id, and after T-6823 every cleanup place recognises the new crossover; `drop_spot` and
  `on_dropped` are geometric, so R63 holds. Marks (`mark_laid_crossovers`) stay host-only: no mark, like her 293.

## Deletes
- Moved, not copied: `connected_pair`'s target filtering (to `connected_targets`), `spot_on_piece_ex`'s sliding
  search (to `slide_spot`), `crossover_span_ex`'s per-point checks (to `split_point_ok`), `plan_crossover_ex`'s ops
  and struct tail (to `assemble_crossover`).

## Tests
- **`wasm/turns_tests.rs` `t6889_turnback_laid_across_split_singles`.** Fixture: the scene of
  `stubturn_tests.rs` `t6822_split_singles_turn_at_a_drawn_crossover` (doubles 0-200 and 1200-3000,
  `scenes::one_way_legs` at gap 12, stations W at 100 and E at 2600), with no crossover drawn. Automatic turnbacks
  on, a new line W then E. Show that:
  - both stops are accepted;
  - exactly one new single lies between the two legs, with `stub_crossover` true and `is_crossover_single` false;
  - the line's path crosses it with a wrong-way leg (`stubturn_tests::wrong_way`);
  - every piece of both legs keeps the way it had (R31);
  - removing the line removes it, and each leg is back to its piece count.
  - **Stop rule:** if the crossover lands on W's double, the double had room: move W nearer the split (her save has
    about 40 m past the platform), never change a clearance. If W's stop is refused without `lay_turn` being reached
    for W, the router proposes no candidate there: stop and report, that is outside this plan.
- **`wasm/mend_tests.rs` `t6889_her_friesenstrasse_gets_an_auto_crossover`** (ignored, like t6822's, same save and
  set-up copied from `t6822_her_friesenstrasse_turns_at_her_crossover`). Delete her crossover 293 the way the player
  does, turn automatic crossovers on, new line, stops Friesenstrasse then Golssener Strasse. Show the stops are
  accepted, a new single joins her two legs, the line runs over it, and the legs keep their ways.
  - **Stop rule:** if no spot fits (the joints at 329, or the ones 293 leaves, and `BRANCH_CLEAR`), report the spans
    tried and stop. Don't loosen a clearance and don't widen the one-piece S rule in this task.
- Existing tests pass unchanged: `turns_tests.rs`, `crossover_tests.rs`, `stubturn_tests.rs`, `wrongway_tests.rs`,
  `oneleg_tests.rs`. Any change means the shared loop or point check moved a placement: stop and report.

## What the player will see
Where a double splits into two single tracks right past an end station, adding the stop no longer says "No room for
a turnback crossover". The game lays a blueprint crossover between the two singles, nearest the station that fits
within 450 m, and the line turns back over it. Like other proposed crossovers it is built with the line, can be
dropped, and goes when no line uses it. It shows no crossover mark, as one drawn between singles doesn't today.
No new player text. Changelog: "Where a double track splits into two single tracks right past an end station, the
turnback crossover is now laid between them."

## Not asked for
- Should a crossover between two singles (hers or the game's) show the crossover mark the others have? Today it
  shows none.

## Goals
No new refusal, rollback or undone edit; one refusal goes away. Track 1 and 2 hold as for any automatic crossover (it
splits the singles where it meets them, and removing it rejoins them, T-6823). Track 3: the stub turn is T-6822's.

## Edit time and derived state
- **Edit time ok.** Runs only where the existing search already failed; walks at most 450 m along two singles, one
  projection per anchor. No whole-world scan, no per-edit work elsewhere.
- **Derived state: none new**, no save field changes.

## Production files
- `trainworld/sim/src/track/pair_walk.rs#connected_targets#connected_pair#split_pair`
- `trainworld/sim/src/track/wasm/crossovers.rs#PlannedCrossover#crossover_span_ex#split_point_ok#crossover_s#plan_crossover_ex#assemble_crossover#plan_crossover_across#spot_on_piece_ex#slide_spot#spot_past_split`
- `trainworld/sim/src/track/wasm/turns.rs#lay_turn#lay_past_split`
- `trainworld/sim/src/track/wasm/turns_tests.rs#t6889_turnback_laid_across_split_singles`
- `trainworld/sim/src/track/wasm/mend_tests.rs#t6889_her_friesenstrasse_gets_an_auto_crossover`
- `trainworld/docs/track-rules.md` (R80 Code and Check columns)
- `trainworld/changelog/next.json` (via `tools/changelog.py add`)

## Done command, budget, builder
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6889_her_friesenstrasse_gets_an_auto_crossover -- --ignored`
- `node trainworld/checks/gates.mjs --change fix`
- Budget row "Trip figures, sim". The orchestrator's NYC figure diff goes beside the landing; it should show no change,
  since the new path runs only where a stop was refused before.
- **Builder: Neon.** About +150/-40 code lines and two tests. From T-6820 (+198/-117, about 2.4 h with a bench) and
  T-6822 (+36/-18, about 90 min with her-save trouble), and the earlier 100-120 min estimate minus the cuts above:
  **about 90 min**, at the limit. No clean split: a placer landed without `lay_past_split` has no caller.

VERDICT: simplest way to lay it automatically within her scope. Simpler still is not laying it (drawing it by hand works
since T-6822), which she has turned down.
