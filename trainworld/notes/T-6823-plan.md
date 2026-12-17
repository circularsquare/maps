# T-6823 plan: automatic crossovers recognised by the one crossover definition (landing 1 of 2)

**Call made mid-build, 12-17 16:17 (orchestrator, to t6823):** Orchestrator: you've run t6823_an_auto_crossover_across_singles_is_cleaned_up 3 times without a pass. Stop rerunning it. Report now: what it expected and got, your read of the cause (your change, the test setup, or the plan), and end with Fate: left. A diagnosis on another model comes next.

**Call made mid-build, 12-17 16:19 (orchestrator, to t6823):** Orchestrator (checked against the code): your read is right, it's the test, not the change. Edge ids are reused after a drop, so check the drop by position as t5834_a_dropped_crossover_is_not_laid_again does: record the dropped crossover's midpoint before the drop, then assert no single lies within 30 m of it after. Keep the line_plan_info check only if it can count crossovers alone; otherwise drop that one assert and say why. Then run agent_cargo.py test --full once and gates.mjs --change refactor, and report. Ask before changing a test's expected result, loosening a check or changing a rule; fix everything else and carry on.

**Call made mid-build, 12-17 16:35 (orchestrator, to t6823):** review findings: artifacts/trainworld/claude/t6823-review.md (Opus, VERDICT: FIX, 2 findings). Finding 1 is settled at the top of your plan: line_plan_info goes back to master's test (is_crossover_single || is_auto_turnback), not path_crossover. Fix finding 2 as the review says. Then run your full tests and report. Ask before changing a test's expected result, loosening a check or changing a rule; fix everything else and carry on.

## Calls from the plan check (orchestrator 15, 12-17, notes/T-6823-check.md)
- `finalize_line_crossovers`: "host built" via `linked_ends` holds only when each end has at least one link and all of them are built; an end with no links is not built, so a dangling crossover is never built or charged.
- ~~`lines.rs` `line_plan_info` switches to `path_crossover`~~ Taken back after the Opus review (artifacts/trainworld/claude/t6823-review.md finding 1, orchestrator 15, 12-17): `path_crossover` is true for a passing loop's side or a chord, so Construct would call a passing loop "required crossovers". `line_plan_info` keeps `is_crossover_single || is_auto_turnback`; T-6889 makes sure its across-singles crossover is registered as an automatic turnback so this count sees it.

Rewritten 12-17 against master b099c2e44 (T-6822 landed in 00aebf083), after her pick of option A
(notes/T-6823-design.md). Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing
here was run. Her case: `artifacts/trainworld/review/xover-berlin-2-2026-12-17.png`. Landing 2, the placer itself, is
T-6889 (`notes/T-6889-plan.md`), after this one.

Her words, 12-17: "lets keep this fairly well scoped / not tryto accomodate too many cases, but of course it shoudl be
powerful enough to solve my berlin case / the normal simple case. lets go ahead with it".

## Why this landing exists
T-6889 will lay an automatic crossover between two singles. Four cleanup places recognise an automatic crossover only
by its host double, so they would get such a crossover wrong:
- a line's crossover list misses it (`line_crossovers`), so the first cleanup deletes it as unused, and it can't be
  dropped from the line's proposals (R63);
- "built" never comes, since `finalize_line_crossovers` asks whether its host is built;
- removing it leaves both singles cut in two, since `drop_turnback_ops` rejoins only a host.
This landing makes those places read T-6822's crossover definition. With nothing laying such a crossover yet, the
player sees nothing.

## Simplest model and invariant
- **Invariant (R1).** A single counts as a crossover for a line's cleanup by `stub_crossover` alone: a single branching
  off a carrying-on track at both ends, or crossing a host. Whether its ends sit on a double or on two singles changes
  nothing.
- **Why nothing simpler works.** Listing a line's automatic crossovers by their record (`placed_turnbacks`) alone would
  also do, but it gives the list a second meaning ("automatic only") that Construct line (links.rs:251) doesn't want.
  T-6822 already made `stub_crossover` the one definition; this reuses it.
- **The wider list is safe.** `stub_crossover` also holds for some plain singles (a passing loop's side, a single
  between two junctions). Every reader of the list either filters it to automatic blueprint crossovers
  (`is_blueprint_turnback`, keyed by `placed_turnbacks`), only adds path pieces the caller already has (links.rs:251),
  or looks up crossovers reached by a lengthening platform, which are host crossovers (stations.rs:1503, :1534). So no
  answer changes for any crossover that exists today.

## Track rules
- **Rows added 0, removed 0, rule wording changed 0.** R1 ("every track is its own unit") already covers it, and this
  is the only sane reading.
- R63's Check column adds `wasm/turns_tests.rs` `t6823_an_auto_crossover_across_singles_is_cleaned_up`.

## Places that change
- **wasm/turns.rs, new `path_crossover`.** One predicate for "this path piece is a crossover": one track and
  `stub_crossover(e, 0)`. It replaces `is_crossover_single` in both list builders, so they keep one definition.
- **wasm/turns.rs#line_crossovers, #crossover_users:** use `path_crossover`.
- **wasm/crossovers.rs#finalize_line_crossovers:** "host built" becomes "both pieces its ends link to are built"
  (`linked_ends` of each end of the single, slot 0). For a host crossover those are the host's outer halves, built
  exactly when the host was, so the answer is unchanged.
- **wasm/turns.rs#drop_turnback_ops:** where there is a host (`mid` is Some), nothing changes. Where there is none,
  after deleting the single, rejoin across each of its two end nodes: the piece the single linked to at the first
  node with `unjoin_near` at that end with a tiny reach, the second with `unjoin_near_after` and the first call's ops
  as prior. Only the joint at the node itself may join, never a joint farther along.
  - Check that `orphan_host` returns None for a single whose ends are on two 1-track pieces (it needs a 2+ track
    neighbour, so it should). If not, report it.

## Readers, from a search (owner: `wasm/turns.rs`; definition owned by `stubturn.rs` `stub_crossover`)
- `line_crossovers`: crossovers.rs:1345 (`is_crossover_used`), :1599, :1641 (line edit and removal cleanup), :1818
  (terminal scissors, filtered), :2131 (offer), :2195 (finalize, filtered); turns.rs:208, :216 (`droppable`, filtered);
  stations.rs:1569 (lengthening relay, goes to `sketch_cleanup_turnbacks`, filtered); links.rs:251 (Construct line:
  path pieces it already holds, plus scissors).
- `crossover_users`: stations.rs:1534, looked up only for `reached_crossovers` (stations.rs:1489), which keeps
  `net.crossover` (host) geometry.
- `drop_turnback_ops`: turns.rs:870 (`sketch_cleanup_turnbacks`), :901 (`drop_auto_crossover`), stations.rs:1544
  (lengthening; host crossovers only).
- `stub_crossover`: stubturn.rs:123, pair_walk.rs:16; this adds turns.rs `path_crossover`.
- `placed_turnbacks`, saves, undo: unchanged (keyed by single and end id). `reconstruct_turnback_record` returns an
  empty record where there is no host, which is right: a crossover between singles changes no ways (R31).

## Deletes
- turns.rs#line_crossovers, #crossover_users: the `is_crossover_single` test (replaced by `path_crossover`).
- crossovers.rs#finalize_line_crossovers: the `only_host` built check.

## Test
- **`wasm/turns_tests.rs` `t6823_an_auto_crossover_across_singles_is_cleaned_up`.** Fixture: the scene of
  `stubturn_tests.rs` `t6822_split_singles_turn_at_a_drawn_crossover` (two doubles, `scenes::one_way_legs` between
  them, stations W and E) with its first crossover drawn by its `draw` closure; build it in a local fn so it can be
  made twice. Register the drawn single as an automatic blueprint turnback the way `lay_plan` records one
  (`placed_turnbacks` with a default record; set it to blueprint first). Turn automatic turnbacks on and add line W, E.
  Show that:
  - `line_crossovers` and `droppable_crossovers` of the line list it;
  - after `finalize_line_crossovers`, it is built (`edge_built`) when both legs are built (other crossovers the line
    gets, such as E's, may be built too: don't count them);
  - on the second copy, `drop_auto_crossover` at its drop spot removes it, records the spot (R63), and each leg goes
    back to the piece count it had before the draw.
- Existing tests pass unchanged: `turns_tests.rs`, `crossover_tests.rs`, `stubturn_tests.rs`, `oneleg_tests.rs`, the
  lengthening tests. A changed expectation there means the wider list reached a reader this plan missed: stop and
  report it.

## What the player will see
Nothing. This prepares T-6889. No player text, no changelog item.

## Not asked for
None.

## Goals
No new refusal, rollback or undone edit. Track 1 and 2 hold: deleting an automatic crossover between singles rejoins
only the joints it made. R1 gets truer.

## Edit time and derived state
- **Edit time ok.** `path_crossover` is two link lookups per path piece, where `is_crossover_single` was about the
  same. No new scan.
- **Derived state: none new.**

## Production files
- `trainworld/sim/src/track/wasm/turns.rs#path_crossover#line_crossovers#crossover_users#drop_turnback_ops`
- `trainworld/sim/src/track/wasm/crossovers.rs#finalize_line_crossovers`
- `trainworld/sim/src/track/wasm/turns_tests.rs#t6823_an_auto_crossover_across_singles_is_cleaned_up`
- `trainworld/docs/track-rules.md` (R63 Check column)

## Done command, budget, builder
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `node trainworld/checks/gates.mjs --change refactor`
- Budget row "Trip figures, sim". No figure diff: no route can move (nothing lays such a crossover yet).
- **Builder: Neon.** About 30 code lines plus one test. From T-6822 (+36/-18, about 90 min including trouble with her
  save) and the size here: **40-50 min.**

## Cut for scope (from the earlier two-landing plan)
- The rejoin is not unified for host crossovers: today's host call stays, so no stop rule is needed.
- No new test helper beside `lay_test_turnback`; the test registers the single inline.

VERDICT: simplest
