# T-6823 plan: the automatic turnback crossover across the two singles past a split

Written 12-17 against master 6ef8463bc, with T-6822 landed (00aebf083). Paths are under `trainworld/sim/src/track/`
unless they start with `app/`. Nothing here was run. Her case: `artifacts/trainworld/review/xover-berlin-2-2026-12-17.png`,
diagnosis `artifacts/trainworld/review/xover-turnback-2026-12-17.md`.

## Size verdict (goes to her before anything is built)
- **It needs a second placement path beside today's.** The router needs nothing: since T-6822 a crossover between
  the two singles is used. But the placer's whole model is "one piece, two of its tracks": its walk keeps two tracks
  only while they share a piece, its spot finder measures the gap between two tracks of one piece, and its planner
  splits one piece. A crossover across two singles needs a two-piece spot finder and a two-piece planner.
- **Adds:** a two-piece spot finder (the gap between two singles varies as they fan out, so it projects one onto the
  other); a fourth crossover planner (beside the one-piece, manual and parallel ones); one branch where the placer's
  walk ends at a split; one field on the found spot. About +170 code lines.
- **Removes:** four places that recognise an automatic crossover only by its host double (listing a line's
  crossovers, who uses each one, the "host is built" check when finishing an edit, and the rejoin on removal). They read
  T-6822's single crossover definition instead. About -15 lines.
- **Net: more code, not simpler.** No new stored state, no save change, no router change, 0 rule rows.
- **Cost:** two landings, about 50 + 110 min of Neon (2.5-3 h with checks). Her 12-16 rule ("no new ideas unless they
  make this code simpler") says this waits for her yes. My read: drawing the crossover by hand works since T-6822, so
  this is a convenience. If she says no, the cheap option under "Not asked for" covers most of the confusion.

## Simplest model and invariant
- **Invariant (R1, R80).** Where a line's two tracks carry on past its platform, the placer can lay a turnback
  crossover between them within 450 m, whether they are one piece or two singles. How tracks are grouped into pieces
  never decides whether a turnback fits.
- **Why nothing simpler works.**
  - Joining the singles into a double piece would move or regroup her rails (Precedence 2, goal Track 1).
  - Reusing the player's draw tool from the placer means driving its pick and preview state from inside an edit: a
    hack.
  - Making the walk carry two track positions everywhere would also change the router's `far_cand`, which is not
    needed. The router prices a candidate on the station double, and the placer lays it nearest the platform that
    fits. That is how every turnback past a merge is laid today.
- **One definition of a crossover.** T-6822's `stub_crossover` is "a single branching off a carrying-on track at
  both ends, or crossing a host". The cleanup places switch to it, guarded to 1-track pieces. Every reader of the
  list then filters it to automatic ones, so a hand-drawn chord that also fits the definition changes nothing.

## Track rules
- **Rows added: 0. Rows removed: 0.** R80 ("goes on its own tracks within 450 m of its platform ... else at the
  nearest place that fits one") already covers this. Today's code breaks it at a split, so this is the only sane
  reading of R80 and adds no row.
- R80's Code column adds `wasm/crossovers.rs` `spot_across`, `plan_crossover_across` and `pair_walk.rs` `split_pair`.
  Its Check column adds the L2 tests. R63's Check column adds the L1 test.

## Landing 1 (T-6823): automatic crossovers recognised by the one definition (about 50 min)
- **wasm/turns.rs#line_crossovers, #crossover_users:** a path piece counts when it has one track and
  `stub_crossover(e, 0)` holds (this covers `is_crossover_single`).
- **wasm/crossovers.rs#finalize_line_crossovers:** "host built" becomes "the pieces its two ends link to are built"
  (`linked_ends` at each end). For a host crossover these are the host's halves, so the answer is unchanged.
- **wasm/turns.rs#drop_turnback_ops:** after deleting the single, rejoin across each of its two end nodes. The piece
  the single linked at the first node is joined with `unjoin_near`. The second node uses `unjoin_near_after`, with
  the first call's ops as prior. For a host crossover this joins the same three halves as today's single call on the
  middle half.
  - **Stop rule:** if any existing test in `turns_tests.rs`, `crossover_tests.rs` or the lengthening tests changes,
    keep today's host call where there is a host, use the per-end rejoin only where there is none, and report the test.
  - Check that `orphan_host` returns None for a single whose ends are on two 1-track pieces. If not, report it.
- **Test, `turns_tests.rs` `t6823_an_auto_crossover_across_singles_is_cleaned_up`:**
  - Use the T-6822 scene: `scenes::one_way_legs` from a double station with a bare end, and a crossover drawn across
    the legs with the `draw` closure of `t6822_split_singles_turn_at_a_drawn_crossover`.
  - Make it a blueprint and register it as an automatic turnback, with a test helper beside `lay_test_turnback`.
  - The line using it lists it in `line_crossovers` and `droppable_crossovers`.
  - `drop_auto_crossover` removes it, records the spot (R63), and both legs go back to their piece count from before
    the draw.

## Landing 2 (new task, after L1): the placer lays it past the split (about 110 min)
- **pair_walk.rs#connected_pair → shared `connected_targets` + new `split_pair`.**
  - `connected_targets` returns the one filtered target per slot (today's lists `a` and `b`).
  - `connected_pair` keeps its "same piece, same end, two slots" test.
  - `split_pair` returns the two targets when they are on two different 1-track pieces.
- **wasm/crossovers.rs#spot_on_side_ex:**
  - The visitor remembers the last step it continued from.
  - When the walk finds nothing and the last step was not stopped by an obstacle, try `split_pair` at that piece's
    far end. If it gives two singles, call `spot_across` with the throat distance left (`THROAT_MAX_M` minus the
    distance walked).
  - An across spot ranks after the walk's own spots, as a merge's do today.
- **wasm/crossovers.rs, new `spot_across`.**
  - Follow each single outward from the split, through plain continuations only (`track_on_past_crossover`, 1-track
    pieces), up to the distance left.
  - Search spans `[lo, hi]` of distance from the split along the arrival single, nearest first. Use the same anchors,
    10 m steps and length step-down as `spot_on_piece_ex`'s sliding search.
  - At `lo` and at `hi`, project the arrival single's point onto the other single. That gives its chainage and the
    gap. Size the S for the larger gap, as `want_in` does today: `AUTO_XO_V` capped by `v_cap`, down to `S_LEAST_V`,
    or `min_radius` when aggressive.
  - All four end points (two per single) must sit outside that piece's `busy_spans` (or `busy_spans_aggressive`)
    with slots `[0, 0]`, take a valid `split_plan`, and not be on a ramp. Checking both ends on both singles lets
    `lay_turn`'s existing facing rule pick the orientation unchanged.
  - The far end must be within the distance left (R80's 450 m). With a far turn, `far_turn_run` must hold from the
    leaving single's far end, as `valid_in` asks today.
- **wasm/crossovers.rs#TurnbackSpot:** new field `across: Option<[(u32, f64); 2]>`. It holds the piece and chainage
  of each span end on the arrival single, then on the other single. `span` stays the distances.
- **wasm/crossovers.rs, new `plan_crossover_across`.**
  - It takes the two `(piece, s)` ends in click order, `way` and `built`.
  - One `Op::Split` per piece, read back by a partial sketch as `plan_crossover_ex` does. Each single's two halves
    are linked at its new node.
  - At each end, the crossover links the half lying away from its other end, as `plan_crossover_ex` links
    `halves[0]` and `halves[2]`.
  - Its shape is `crossover_s_along` along the first single's geometry, offsets 0 and the signed gap. `ends.rs`
    eases its ends onto the rails when it is laid, as for any laid single.
  - It returns a `PlannedCrossover` (`halves` holds the first piece's halves), so `lay_plan` records it unchanged.
- **wasm/turns.rs#lay_turn:** when `spot.across` is set, map `clicks` to the two ends by the existing facing rule
  and call `plan_crossover_across`. Otherwise nothing changes.
- **Tests:**
  - **`turns_tests.rs` `t6823_turnback_laid_across_split_singles`.** A double station with a bare end 40 m past its
    platform, made with `scenes::one_way_legs` and a gap small enough for an S within 450 m. Turn automatic
    turnbacks on and add a line to a second station. Show that:
    - the stop is accepted;
    - one new single was laid with `stub_crossover` true and `is_crossover_single` false;
    - the line's path has a wrong-way leg (`stubturn_tests::wrong_way`) and no way changed (`all_ways`, R31);
    - removing the line removes the crossover and rejoins the legs.
  - **`mend_tests.rs` `t6823_her_friesenstrasse_gets_an_auto_crossover`** (ignored, like t6822).
    - Her save, with her crossover 293 deleted and the singles' ways set as in t6822. Automatic crossovers on, a new
      line, stops at Friesenstrasse then Golssener Strasse.
    - Step 1 on L1's master must refuse with `NoRoomForCrossovers` at Friesenstrasse. If it doesn't, stop and report.
    - After the change the stop is accepted and a crossover is laid across the two singles.
    - **Stop rule:** if the plain joint at 329 (45 m out on the upper single) plus `BRANCH_CLEAR` leaves no spot even
      aggressively, report the spans tried and stop. Don't loosen a clearance.
  - Existing tests pass unchanged: `turns_tests.rs`, `crossover_tests.rs`, `stubturn_tests.rs`, `wrongway_tests.rs`.

## Readers, from a search (owner: `wasm/crossovers.rs` placer, `placed_turnbacks` on `TrackApi`)
- `line_crossovers`: crossovers.rs:1345 (`is_crossover_used`), :1599 and :1641 (line edit and removal cleanup), :1818
  (terminal scissors), :2131 (offer), :2195 (finalize); turns.rs:208, :216 (`droppable`); stations.rs:1569 (lengthen
  relay); links.rs:251 (Construct line, R78: also builds a hand-drawn crossover between singles, which is already a
  path piece). All but links.rs filter by `is_blueprint_turnback`.
- `crossover_users`: stations.rs:1534 (lengthening, after `reached_crossovers` at :1489, which keeps host geometry:
  a station on the double can't lengthen onto the singles past a split).
- `drop_turnback_ops`: turns.rs:870 (cleanup), :901 (drop pill), stations.rs:1544 (lengthening).
- `walk_turnback_side`: propose.rs:171 (`far_cand`, unchanged: the router prices on the double), crossovers.rs:1296.
- `spot_on_side_ex`: turns.rs:413. `TurnbackSpot` fields: turns.rs:415, :420; built at crossovers.rs:1304, :1310.
- `connected_pair`: pair_walk.rs:60 (`pair_past_merge`), :72 (`pair_past_junction`).
- `placed_turnbacks` and saves: saves.rs:273-283 reload by id with `reconstruct_turnback_record`, which returns an
  empty record where there is no host. That is right: an across crossover changes no ways (R31). saves.rs:441
  `auto_xos`, edits.rs:1257/:1264 (undo), upgrades.rs:75, stations.rs:1285, crossovers.rs:1626, :2152. Keyed by
  single and end id, so unchanged.
- Crossover marks (`mark_laid_crossovers`, saves.rs:275) keep host geometry. An across crossover gets no mark, like
  her hand-drawn 293 (goal Track 7 holds: no mark that isn't real).

## Deletes
- turns.rs#line_crossovers, #crossover_users: the `is_crossover_single` test (replaced by the one definition).
- crossovers.rs#finalize_line_crossovers: the `only_host` built check.
- turns.rs#drop_turnback_ops: the single rejoin call on the host's middle half (unless L1's stop rule keeps it).
- pair_walk.rs#connected_pair: its own target filtering (moved to `connected_targets`).

## What the player will see
- L1: nothing.
- L2: where a double splits into two single tracks right past an end station, adding the stop no longer says "No
  room for a turnback crossover". The game lays a blueprint crossover between the two singles, nearest the station
  that fits within 450 m, and the line turns back over it. Like other proposed crossovers, it is built with the line,
  can be dropped, and goes when no line uses it.
- Only turnbacks. A mid-line lane change between two split singles is still not laid automatically.
- No new player text. Changelog (L2): "Where a double track splits into two single tracks right past an end
  station, the turnback crossover is now laid between them."

## Not asked for
- If she says no to building this: should the refusal hint at the manual fix when the station's tracks split into
  singles? Draft: "No room for a turnback crossover at {station}. Draw one between the two tracks past it." About 20
  min, one new string.
- Should a crossover between two singles (hers or the game's) show the crossover mark the others have? Today it
  shows none.

## Goals
No new refusal or rollback. Track 1 and 2 are unchanged in kind: the new crossover splits the two singles where it
meets them, as today's split their double. Track 3 is unaffected. R1 gets truer.

## Edit time and derived state
- **Edit time ok.** `spot_across` runs only when a turnback walk ends at a split. It walks at most 450 m along two
  singles and projects a point per 10 m step. No whole-world scan, no per-edit work elsewhere.
- **Derived state: none new.** `placed_turnbacks` already holds automatic crossovers by single and end id. No save
  field changes.

## Production files
- L1: `trainworld/sim/src/track/wasm/turns.rs#line_crossovers#crossover_users#drop_turnback_ops`,
  `trainworld/sim/src/track/wasm/crossovers.rs#finalize_line_crossovers#lay_test_turnback`,
  `trainworld/sim/src/track/wasm/turns_tests.rs#t6823_an_auto_crossover_across_singles_is_cleaned_up`,
  `trainworld/docs/track-rules.md` (R63 Check column).
- L2: `trainworld/sim/src/track/pair_walk.rs#connected_pair#connected_targets#split_pair`,
  `trainworld/sim/src/track/wasm/crossovers.rs#TurnbackSpot#spot_on_side_ex#spot_across#plan_crossover_across`,
  `trainworld/sim/src/track/wasm/turns.rs#lay_turn`,
  `trainworld/sim/src/track/wasm/turns_tests.rs#t6823_turnback_laid_across_split_singles`,
  `trainworld/sim/src/track/wasm/mend_tests.rs#t6823_her_friesenstrasse_gets_an_auto_crossover`,
  `trainworld/docs/track-rules.md` (R80 Code and Check columns), `trainworld/changelog/next.json` (via
  `tools/changelog.py add`).

## Done command, budget, builder
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (both landings: crossovers move routes)
- L2 also: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6823_her_friesenstrasse_gets_an_auto_crossover -- --ignored`
- `node trainworld/checks/gates.mjs --change fix` (L1: `refactor`)
- Budget row "Trip figures, sim". The orchestrator's NYC figure diff goes beside L2's landing.
- **Builder: Neon** (all sim/ work). Estimates from T-6822 (+36/-18 code, about 90 min with her-save fixture trouble)
  and T-6820 (+198/-117, about 2.4 h with a bench): L1 about 40 code lines plus a test, **45-55 min**. L2 about 170
  code lines plus two tests, **100-120 min**. That is over the 90 min mark, with no clean cut: a planner landed alone
  would have no caller.

VERDICT: simplest way to lay it automatically. Simpler still is not laying it: hand-drawing works since T-6822, and the
refusal hint under "Not asked for" costs about 20 min.
