# T-6665 plan: out-and-back stops follow the quickest round trip (E20 goes)

**Call made mid-build, 12-15 17:49 (orchestrator, answering t6665's question 1):** B: stop here and report with these four failures and your analysis (Fate: left). Don't add a guard. A design round looks at what E20's 'no slower' was holding up (gaining a stop on the same track ties on cost) before anything else is built. Question: "Full Rust suite ran 2113 passed, 4 failed: (1) onetrack_tests::switching_between_one_track_and_both, (2) perdir_tests::t3348_one_track_pair_on_double_stops_both_ways, (3) station_join_tests::t5066_blueprint_platform_does_not_ground_existing_line_on_one_way_station, (4) runs_tests::t5674_reload_resplits_and_routes_predating_line. Why: cycle_cost has no intermediate stop dwell, so when a previously-passing run gains a newly-available stop or stand-in on the exact same physical track (cases 1-3: one-track switched to both, second one-track station built beside, blueprint platform constructed), ca"

## Mid-build call (design round 2, 12-15): keep E20, close T-6665 as not worth it
Replaces round 1's call (`stand_ins_ok` plus `quicker`). Drop the t6665 tree's changes; master stays as it is.

- **What E20 really holds up.** All five ties the strict gate refused (four full-suite tests, plus the "separated" step
  of t5674_resplit_invariant_across_leg_flips) have one shape. The current runs disagree with R44 on their own path: a
  run passes a platform it can now serve (cases 1-3), lists a station its path doesn't stop at (case 4), or keeps a
  stand-in outside the complex (separated). On unchanged track, the re-split that fixes this can't cost more than the old path (reasoned, not measured). The old
  path is still a way to serve the candidate's stops, and `cycle_cost` prices no stop dwell, so the fix ties or wins.
  "No slower" is what lets these fixes through, so the ties are built in, not chance. E20 says something the header's
  "a tie keeps what the line had" doesn't: on a re-split, what the line had may not be a real option.
- **The one-rule replacement, weighed.** "The gate compares the candidate only with current runs that match their own
  path under R44 (every line stop the path serves validly is listed, and every listed stop is served validly);
  otherwise the candidate is taken." That covers all five and folds in round 1's `stand_ins_ok`. The flip-to-two-way
  step keeps S, because S still matches its path. It costs a new predicate: per run, which line stops the stored path
  stops at on a platform serving its way, or at a complex member. That is a second reading of what `autofill` and
  `settle_auto` already work out, so it breaks "one copy per rule". Getting it wrong would be quiet: a run silently
  passing or gaining a stop. The rule it adds ("a run whose stops don't match its own route is re-split whatever it
  costs") would need its own row, or R44 reworded, which goes to Anita. Net row change: 0 or -1, for more code than
  the one comparison it replaces.
- **A second key in `quicker`** ("serves more stops") misses the separated case, where both options serve the same
  stops. It would also need a second count to fix that, so it is no simpler.
- **So:** E20 stays. The gate stays `c / laps > base / laps` (no slower). T8 loses this one row from its count of
  candidates; the other removals (T-6666..T-6672) carry on.
- **Rule rows:** none touched. Optional, no text change: add the five tests to E20's tests column so the next trim sees
  what it holds up. A code-column edit, not a rule rewording.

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
