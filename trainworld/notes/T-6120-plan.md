# T-6120 plan: a one-way stop goes in the quicker run

Written 12-11 against master 5c547eb02. Read-only: nothing here was run. Paths are under `trainworld/sim/src/track/`
unless they start with `docs/` or `trainworld/`. Rows enforced: E23 (docs/track-rules.md), and precedence line 3
("the quickest automatic choice"). Her words (12-11): "yeah pick the quickest run with reversal only breaking ties,
be consistent".

**Call made mid-build (orchestrator 2, 02:40):** turn_offers priced a turned balloon 30 s cheaper than the identical
open line (cycle_cost omits dwells at non-end stops while change_ends subtracts one), which the old reversal gate hid.
Both candidates are now priced with the same terms, non-end dwells included, as cycle.rs does for circle vs balloon;
the test a_slower_end_loop_is_not_offered keeps its assert.

**From the plan check (notes/T-6120-check.md, PASS WITH FIXES):** also rewrite docs/track-and-service.md's stale
T-3711 sentence ("the one whose line turns back fewer times over both runs", just above the T-5686 cost-pricing
sentences) along with DECISIONS.md's T-3711 entry. runs.rs `seed_empty_lap1` passes a Run0 hint and skips E23: leave it.

## Simplest model and invariant
- **Invariant:** wherever the game compares two round trips it built itself, fewer seconds win (by more than the
  0.001 s tie window every other pick uses); a count of reversals is read only when the seconds tie.
- **One owner for that order:** a small comparator in net/cycle.rs, beside `Cycle::cost_s` (the one router's seconds,
  R21), taking (seconds, reversals) for two candidates. Every reversal-counting pick calls it.
- **Two places count reversals before time today** (found by grepping `path_reversals` and `partway`):
  1. **E23**, runs.rs `autofill_in`: a one-way station neither run passes goes in the run whose cycle reverses
     fewer times, and only then the cheaper one.
  2. **Loop turn offers** (R36 tier 7), wasm/route_search.rs `turn_offers`: a turn is offered only when it has no
     more partway reversals than the line now and costs no more. A quicker turn with one more partway reversal is
     never offered, though its turnaround is already in its seconds. "Be consistent" covers this one.
- **Not the same fault**, left alone: E10 (`no_partway`, an exact loop keeps the player's lap: a player act, rank 1);
  `via_slot`'s `keeps_back` (whether the return lap survives, a validity check, not a count); `close_offer` (a shape
  test for a circle); `insert_tier` (a hover marker tier, picks nothing); `beats_choice` (seconds first already).
- **Why nothing simpler:** swapping the two comparisons in place in both spots gives two hand-kept copies of one rule
  (CLAUDE.md "one copy per rule"); the reversal-first order was written twice before (T-3711, T-5970). One function
  makes the order impossible to get wrong in a third place.

## Places that change
- **net/cycle.rs:** new comparator (name it `quicker`): a beats b when a's seconds are lower by more than 0.001 s,
  else, at a tie, when a has fewer reversals. Doc comment: the rule, and that reversal time is already in the seconds.
- **runs.rs `autofill_in`**, the E23 block: rank the two trial cycles with the comparator; run 0 is tried first, so a
  full tie keeps run 0 (as today). Its comment says "quicker round trip, fewer reversals break a tie".
- **wasm/route_search.rs `turn_offers`**, inside `accept`: offer a turn when the line now does not beat it under the
  comparator (its cost and `line_partway_reversals` against the line's). The separate reversal gate goes. Its doc
  comment changes to match.
- **net/cycle_tests.rs:** one small test of the comparator (quicker beats fewer reversals; at a tie fewer reversals
  win; a full tie beats neither way). Worth it: this order has been written backwards twice.
- **Docs:** track-rules.md E23 loses "(target: T-6120)", its Check gains the new test; DECISIONS.md 2026-11-18 line
  (T-3711) "shift-clicked ones take the way with fewer turn-backs" becomes "the way with the quicker round trip; fewer
  turn-backs break a tie" (shift-click already ranks by seconds, lines.rs `one_way_stop` via `choose_runs_cost`);
  docs/track-and-service.md loop-turn paragraph ("costs no more than the line now and has no more partway reversals").

## Readers (grep on master)
| Thing | Owner | Readers |
|---|---|---|
| E23 ranking | runs.rs `autofill_in` (:482-497) | callers of `autofill_in`/`autofill` with no path hint: wasm/lines.rs:34, :60, :84, :122, :326, :553, :993, :1150, :1415, :1456, :1527; platforms.rs:428, :955, :980; route_search.rs:87; standin.rs:75; crossovers.rs:1851; net/cycle.rs:134; net/edit.rs:364, :368; runs.rs:858 (hint only when the path runs). Load (world/load.rs:66), impact.rs:339, mend.rs:159, onetrack.rs:222 pass a path hint and skip E23 |
| `turn_offers` | wasm/route_search.rs:98 | wasm/lines.rs:47 (`loop_tiers` markers), :976 (`turn_end`); stop_pass_tests.rs:80 |
| `line_partway_reversals` | wasm/route_search.rs:29 | route_search.rs:104, :114 only |
| `line_cycle_cost` | wasm/route_search.rs:22 | unchanged; readers lines.rs:156, platforms.rs:561, route_search.rs:103, :117, tests |
| `path_reversals` | net/validate.rs:498 | unchanged (runs.rs:491 is the E23 read) |
| Rule text | docs/track-rules.md:114 | DECISIONS.md:181, docs/track-and-service.md:1789-1790 |
| Tests on E23 | | wasm/oneleg_tests.rs `t3651_passing_tracks_click_order_never_matters` (:639), `t3672_lines_saved_before_the_rule_load` (:802), `t3651_side_platforms_beside_passing_tracks` (:581) |

## Deletes
- The reversal-first comparison in `autofill_in`'s E23 block.
- The partway-reversal gate in `turn_offers`'s `accept` (folded into the comparator call).
- The stale DECISIONS.md wording "take the way with fewer turn-backs".

## What the player will see
When a station on one-way track is added to a line that doesn't already pass it, it goes in whichever direction
makes the round trip quicker. Before, it went in the direction with fewer reversals even when that was minutes
slower. The marker offering to turn a line's end around a loop of track now also shows where the turned line is
quicker but reverses partway once more. Lines already in a save keep their stops until edited (loading routes with
the stored path). No new player text. One changelog item (area: lines, `--fix`). Her 12-11 answer is the decision,
so no separate ack is needed.

## Edit time
Unchanged. E23 already routes both trial cycles (one `plain_cycle` each); `turn_offers` already computes both numbers.

## Derived state
None. Nothing stored changes shape; the pick is made at edit time from routed cycles.

## Production files
- `trainworld/sim/src/track/net/cycle.rs#quicker` (new)
- `trainworld/sim/src/track/runs.rs#autofill_in`
- `trainworld/sim/src/track/wasm/route_search.rs#turn_offers`
- Tests: `trainworld/sim/src/track/net/cycle_tests.rs` (one new test)
- Docs: docs/track-rules.md E23, DECISIONS.md 2026-11-18 (T-3711) line, docs/track-and-service.md loop turns.
- Overlap with open trees: none of these files is in t6111's or t6107's lists. route_search.rs is also in T-6123's
  plan (different functions: `shortlist` there, `turn_offers` here), so whichever lands second rebases trivially.

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the pick moves routes: her 12-08 rule)
- `node trainworld/checks/gates.mjs --change fix`
- Fixture: the comparator test needs none. The E23 behaviour stays covered by oneleg_tests.rs's T-3651/T-3672 tests
  (both rankings agree there, so they must still pass unchanged). A scene where the two rankings disagree is not in
  docs/test-scenes.md; don't invent one. If an existing test fails because it pinned the reversal-first answer,
  stop and report it (test, expected, got, which is right) before changing anything.
- Budget row: "Trip figures, sim". The orchestrator's NYC figure diff runs beside the landing.

## Estimate
About 35-45 min, Gemini Neon. Similar: T-5970's second run (E23 added, +27/-20 lines, 33 min from relaunch to
landing, launches.jsonl:600, landings.jsonl:413); T-6118 (+41/-9). This is about +30/-15 lines plus docs.

## Shared owner with T-6123?
No. E23 lives in `autofill_in` and the comparator; T-6123's rule (which slots are priced) lives in the candidate
lists of wasm/lines.rs, platforms.rs and vias.rs. One landing would not be simpler than two.

VERDICT: simplest
edit time ok (unchanged)
derived state: none
visible: one-way stations and loop-turn offers follow the quicker round trip; existing lines change only when edited
gaps: no library scene where reversal-first and quickest disagree; the comparator test states the rule instead
