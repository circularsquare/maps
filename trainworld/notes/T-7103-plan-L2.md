# T-7103 plan L2: unreachable slots searched before the winner

Written 12-19 against master after the master probe (notes/T-7103.md). Paths are under `trainworld/sim/src/track/`
unless they start with `trainworld/`. Read only: nothing here was run.

## Read first: no plan keeps master's picks, is never slower, and removes these searches
- **The cause, from the probe.** 6 of the 9 capped searches on clicks without a hover belong to three slots that keep
  their ends: L14 Yongsan slot 14, L14 Daebang slots 13 and 14. Each one sorts ahead of the winner by `passage_m`, so it
  is priced while `best` is None. Its `route_on_track` runs unbounded and hits the 200,000-state cap, then its proposal
  does the same. Both return nothing (`fallback_none`), so the slot is dropped.
- **Master's answer for such a slot is whatever the first 200,000 states give.** Any cheaper search that gives the same
  answer settles those same states:
  - A* settles states in order of cost plus bound. A search bounded by any price `U` settles exactly the unbounded
    search's states that lie under `U`, in the same order.
  - If the bounded search hits the cap, it has settled the same 200,000 states, at the same cost, with no saving.
  - If it ends under the cap, the unbounded search could still find a cycle at or above `U`. That cycle would become
    master's temporary `best` and set the bound for later slots. Only the unbounded search can tell.
- **Bounding them changes picks, and L14 Geumjeong shows it.** Its winner, slot 11 (5094.99 s), is a slot that keeps
  its ends, has no cycle on existing track (route capped) and wins on its proposal. It wins only because it is priced
  while `best` is None.
  - Price the end-moving slots first (their pricing never reads `best`), and slot 11 is bounded by 6758.57 s.
  - Its route is then cut, and E34 skips its proposal ("A slot ruled out on existing track skips new crossovers").
  - The pick becomes slot 0: a round trip about 1,660 s (28 min) longer.
- **The free test does not apply.** The search's own floor can only skip a slot when there is a bound to compare it
  with. These slots run exactly when there is none.
- **So this goes to Anita, not to a builder.** Each version below either changes some picks or can be slower than
  master on some slot. The question for her is at the end.

## What could be built, each needing her yes
**Version A: end-moving slots first, E34 as written.**
- **Invariant:** every slot that keeps its ends is priced under the best end-moving price.
- **Changes:** `price_slots` prices end-moving slots (automatic crossovers on) first, in their length order, then the
  rest under the best so far.
- **Picks:** they change wherever a slot that keeps its ends wins only on new crossovers. L14 Geumjeong gets a worse
  pick (above). Not recommended.
- **Production files:** trainworld/sim/src/track/wasm/platforms.rs#price_slots;
  trainworld/sim/src/track/wasm/stop_edit_tests.rs (one test); trainworld/docs/track-rules.md E34 (rewritten,
  under 30 words).
- **Estimate:** about 40 min, Gemini Neon.
- **Stop rule:** a Seoul or Asia pick that differs from master is reported to her, slot by slot, before landing.

**Version B: end-moving slots first, and E34 drops its crossover skip.**
- **Invariant:** every slot is priced under the best end-moving price on both existing track and its proposal. The
  existing-track question is asked unbounded only when the bounded proposal would win.
- **Picks:** they move toward the unbounded quickest slot (D4 without E34), so Geumjeong keeps slot 11.
- **Slower case:** a slot whose bounded proposal would win pays its bounded searches and then master's unbounded
  route, so it can be slower than master. That breaks "no case slower than master".
- **Production files:** trainworld/sim/src/track/wasm/platforms.rs#price_slots#route_on_track#route_on_track_fresh;
  trainworld/sim/src/track/net/cycle.rs#route_under#route_with (bounded proposal entry);
  trainworld/sim/src/track/net/propose.rs#propose_cycle_under; trainworld/sim/src/track/wasm/stop_edit_tests.rs;
  trainworld/docs/track-rules.md (E34 removed).
- **Estimate:** about 90 min.
- **Stop rule:** as Version A, plus any Seoul wait that settles more states than master.

**Version C, recommended: no pricing change.**
- **Close this landing.** Losing end-moving slots are 2-21% of settled states and none of the capped searches.
  Unreachable slots cost exactly the cap, and only a proof of unreachability makes them cheap.
- **File one design task (Claude Opus, read and probe only):** "Prove a stop order unroutable without a capped
  search."
  - Context: on L14 at Yongsan and Daebang, three slots reach their stops' layers and fail on which track they can turn
    onto under the turn rules (T-6934 plan 3), at 400,000 states each.
  - Goal: a test that is sound for both route and proposal, so these slots settle nothing, about 1.2 s native off the
    Daebang click without a hover (a capped search is about 0.15 s).
  - T-6934 found no cheap relaxation. The design round starts from the probe's last layer reached and blocking turn
    per slot.

## Readers (for Version A or B; master)
- `price_slots`: platforms.rs:874 (def), :845, :846 (the `Bound::Check` comparison of bounded and unbounded picks),
  :861.
- `choose_runs_in`: platforms.rs:828 (def), :986, :997; lines.rs:1167; order_table.rs:460, :468.
- `route_on_track`: platforms.rs:682 (def), :752, :910, :1267.
- Open trees: t7101 edits order_table.rs `HopTable` only. t7102 holds platforms.rs `commit_line_in`, `commit_order`
  and `commit_order_body`, which neither version touches.

## Deletes
None in Version C. In A or B, the length-only order (A, B) and E34's crossover skip (B).

## What the player will see
- **Version C:** nothing.
- **Version A:** some stop clicks pick an end extension over a partway slot that needs new crossovers, even where the
  partway slot is quicker (L14 Geumjeong: 28 min longer round trip). Stop clicks with an unreachable slot ahead of
  the winner are about 0.6 s native quicker.
- **Version B:** picks are the quickest slot even when it needs new crossovers, at about the same speed gain, with
  rare slower clicks.

## Not asked for
- Versions A and B both change how a stop click picks its slot. That is a rule a player reasons about ("what track can
  be laid"), so it is a big design and needs her yes.

## Goals
- Version C changes nothing.
- Version A makes Track goals less true where it picks a slower slot. Quoting GOALS.md is needed before it reaches her.
- Version B makes Performance 1 slightly less true on its slower case.

## Edit time and derived state
- **Version C:** none.
- **Version A:** nothing slower.
- **Version B:** its slower case is above.
- **Derived state:** none in any version.

## Question for her (the orchestrator words it)
Clicking a stop can be slow when the game first tries places in the line it can't reach. Making it skip them means
either sometimes picking a slower place (a 28-minute longer round trip in one Seoul case) or rarely making a click
slower. Should we keep it as is and look for a way to tell faster that a place can't be reached?

VERDICT: no exact plan; Version C (close, file the unroutability design task) is the simplest that keeps her picks
