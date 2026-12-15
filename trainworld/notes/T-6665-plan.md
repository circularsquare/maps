# T-6665 plan: out-and-back stops follow the quickest round trip (E20 goes)

Candidate 4 of artifacts/trainworld/scratch/orchestrator/track-rules-trim/proposals.md, her 12-15 "rule removals 1-4
fine". Written against master fb25b7ccb. Paths are under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Nothing here was run. This is a removal: no rule is added and nothing new is open to the player.

## Simplest model and invariant
- **Invariant:** a re-split moves a stop between a line's runs only when the round trip is *quicker*, by the same test
  every other automatic round-trip choice uses (`net/cycle.rs` `quicker`: more than 0.001 s, `QUICKER_TIE_S`). On a tie
  the line keeps the runs it has, as the page's header already says for everything the player didn't set ("A tie keeps
  what the line had").
- **Today** `runs.rs` `resplit_routed` refuses the candidate only when it is slower (`c / laps > base / laps`), so an
  exact tie takes the candidate. That "no slower" is the only thing E20 says beyond the header; with `quicker` the
  header covers it and E20 has nothing left.
- **Why `quicker` and not the header's 0.05 s Auto lean (`AUTO_MOVE_TIE_S`):** that lean is priced inside the router per
  stop; here two finished round trips are compared, which is what `quicker` is for (runs.rs:647, route_search.rs:133). It
  also keeps the window as small as the task asks ("on an exact tie").
- Nothing simpler: deleting the gate would let a re-split take a slower round trip, which the header forbids.

## Track rules (her 12-15 picks)
- **Removed: E20** ("Stops move between a line's runs only where the round trip then takes no longer.").
- Added 0, changed 0. Rows minus 1 (117 -> 116 if it lands first).
- Goal T8 still untrue after this plan (116 rows; it needs 82 or fewer); held by T-6666..T-6672 and the other T8 tasks.

## Places that change
- **runs.rs `resplit_routed`:** the cost gate accepts the candidate only when `crate::track::net::quicker((cand per lap,
  0), (base per lap, 0))`; otherwise `None`, as when it is slower today. Reversal counts are not compared (0, 0): today's
  gate compares seconds only, and partway reversals are already in the seconds. Doc comment: "costs less than" instead
  of "costs no more than".
- **runs_tests.rs** `t5674_resplit_invariant_across_leg_flips`: the doc comment (:767-770) and the two assert messages
  (:833-834) say "the quickest-round-trip gate" instead of "E20". Expected results unchanged.
- **docs/track-rules.md:** delete the E20 row. No other row cites E20 (search found none).
- **docs/track-and-service.md** (stand-ins paragraph, around "A run stops at its own station"): the two "no slower"
  become "quicker"; "otherwise the line keeps its runs and route" already says the tie case.

## Readers, from a search
| Thing | Reader (file:line) | Owner |
|---|---|---|
| `resplit_routed` | def runs.rs:1025, gate :1051; world/impact.rs:273 (Kept lines), :317 (after a route); world/load.rs:237 (`settle_lines` on load); runs_tests.rs:789 | runs.rs |
| `quicker` | def net/cycle.rs:393; runs.rs:647; wasm/route_search.rs:133; net/cycle_tests.rs:706-720 | net/cycle.rs |
| E20 text | docs/track-rules.md:157; runs_tests.rs:767-769, :833-834 (comments); ARCHIVE.md:562 (history, untouched) | docs |

No app code reads this. `load.rs` `settle_lines` uses the same gate, so on load a tie now keeps the saved runs too
(that is the same rule, and steadier for saves).

## Deletes
- The E20 row.
- The "no more than" branch of the gate (one comparison, replaced).

## What the player will see
Nearly nothing. On an out-and-back line, when moving a stop to the other direction would give exactly the same round
trip, the stop now stays where it was instead of moving. No new player text, no changelog item.

## Not asked for
- None.

## Risk the worker watches for
A re-split can also be a *validity* fix (a stand-in that left its complex, R44), not only a cost choice; the gate
doesn't tell them apart. Today a validity fix that ties on seconds is taken; after this it would be kept out. That
needs a fix and an old stand-in to cost exactly the same, so it should not happen, and the gate only compares when the
old paths still run. **Stop rule:** if any test fails because a stop that must move (a stand-in no longer allowed) stays
on a tie, stop and report the test, what it expected and what it got. Do not change its expected result.

## Edit time and derived state
- Edit time ok: one comparison in place of another; no scan, cache or per-edit work added.
- Derived state: none.

## Production files
- trainworld/sim/src/track/runs.rs#resplit_routed
- trainworld/sim/src/track/runs_tests.rs#t5674_resplit_invariant_across_leg_flips
- trainworld/docs/track-rules.md
- trainworld/docs/track-and-service.md

## Done command, tests, fixture
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (moves which run a stop is in on a tie, so the
  full suite, her 12-08).
- `node trainworld/checks/gates.mjs --change fix`
- All allowed for Gemini and Claude (`tools/worker_allowlist.py`).
- **No new test.** An exact tie is hard to build on purpose, and a test of one comparison saves no time (her 11-28).
  Existing coverage: `wasm/tracksel_tests.rs` `t3662_one_kerbside_piece_switched` (cost never rises) and
  `runs_tests.rs` `t5674_resplit_invariant_across_leg_flips` (`resplit_routed` is None at every step on `kerbside`).
- Budget row: "Trip figures, sim". The orchestrator's NYC figure diff at landing should show no change; any line that
  moves is a tie that moved before, worth naming in the landing note.

## Builder and estimate
- Gemini Neon. About **20 min**: a one-line gate change, two comment edits, two doc edits, then the full suite.
  Similar: T-5529 (the change that made this gate, +24/-10 lines) and T-6651 (26 min launch to landing).
- Overlap: t6544 edits runs.rs (`return_lap`, `share_ends`), not `resplit_routed`; a rebase, no conflict expected.

VERDICT: simplest
edit time ok
derived state: none
visible: as asked (an exact tie keeps the stop)
limits: removes E20; it was holding up "a re-split that ties is taken", which the header's tie rule replaces
