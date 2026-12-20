**T-7253 plan check: overall FAIL, redo with a simpler rule**

I only read files for this check. Nothing was run.

**Root cause, which the probe's own numbers show.** The probe lists `E1745` with stored way `recs=[(0, 2, false)]` and `E1743` with `(0, 1, false)`. The pieces whose way is worked out automatically, `E1744` and `E1741`, show `(0, 0, false)`. So the two throat chords have ways the player set, and those ways run against the tracks they leave. T-7112's crossover skip lets `run_through(E1744)` carry straight past `N1748` (`ways.rs:397-418`, `:458`) as if `E1745` weren't there, even though its set way disagrees. The automatic single then strands track the player set. That goes against the track rules' precedence (player act > automatic) and R55's "player-set or automatic". The chords being Y-shaped is incidental. If the chords were automatic, they would derive ways that fit the north and south flows, and nothing would be stranded.

1. **simpler exists: a crossover (and from T-7219, a branch) is skipped by a run only when its stored way is automatic or set both ways; a track set one way (`oneway_of` 1 or 2) always ends the run and votes.** That is one condition in `crossover_through` (`ways.rs:404`), reading stored state. It needs no `crossover_shape` and no walk over neighbouring pieces.
   - The plan's neighbour test reuses the same loose `stub_crossover` shape (`stubturn.rs:83-90`). That shape fires on any host piece whose ends each have one link next to a fork. Example: a crossover between two passing-loop legs near the loop's end. The host piece between the crossover and the loop end is crossover-shaped, so the real crossover loses its status. None of T-7112's tests cover this; they all use `split_singles_scene` (doubles at both leg ends) or the Berlin fixtures.
   - The shape rule also turns `E1744`/`E1741` two-way in any 3-track throat with *automatic* chords, which already works. That makes the split tracks single-track two-way for nothing.
   - On the edge only in what needs confirming: auto crossovers pass way 3 (`wasm/turns.rs:523`), so they must still be skipped. Her day-55 crossover 294 must not be set one way, or `t7112_her_day55_*` changes.

2. **edit time ok.** No cache is added. The extra walks run only on chord-shaped pieces, even though `crossover_across` is called on every step at `ways.rs:458` and three times per 3-end node.

3. **derived state: none stored, but the plan changes the one-time old-save branch marking.** `mark_old_branches` (`ends.rs:305`) would stop excluding Y chords, so saves below `BRANCH_BODY_LEVEL` get different stored marks than master writes today. The set-way rule leaves that function alone.

4. **visible: as asked.** Line 2 turns at Praça XV and Terminal Gentileza again. With the plan as written, there is also an unasked change: short double-split pieces in any Y throat show two-way. With the set-way rule this happens only where she set a chord against the flow.

5. **limits: wrong step for the held save.** No test or refusal is loosened. But "pin removed" is not an operation: pins are append-only (`held-saves.mjs:323`). Line 17's route change gets a new pin: `agent-tree.mjs finish <tree> --pin "trainsworld-sao-paulo-day-925.save:17" --why "T-7253 ..."`. `held-saves.mjs` itself is not a production file.

6. **gaps:**
   - **Readers.** The plan names only `run_through` and `mark_old_branches`. It misses `flip_reversals` (`ways.rs:155,159`), `track_trace` (`:277,:290`, the set-way spread from T-7117 and T-7176), `single_junction` (`:640`), and the tests at `oneway_tests.rs:266,267,296,725,778`.
   - **Predicted result.** Once `crossover_through(N1748)` is None, `N1748` and `N1747` become all-single junctions. The T-3672 group rule (`run_group`/`group_ways`) then decides `E1744`'s way, not plain end votes. The "`E1744` derives two-way" prediction is unproven, so the worker must confirm it on the save.
   - **Fixture.** The São Paulo save is not in `checks/fixtures/`, which is what `load_fixture_save` (`mend_tests.rs:10`) reads. It sits in `artifacts/trainworld/held-saves/`. The plan must name the copy step and the file name.
   - **Test count.** R55 already names 5 tests, the cap (`checks/track-rules.mjs:9`). The new test must fold into an existing R55 test, as T-7128 did at `oneway_tests.rs:327`.
   - **Goals.** The task carries no goal tag, so there is none to check.

**Track rules R12 and R55.**
- **R12:** meaning unchanged. The plan misquotes it: "a crossover does not flip its continuing host tracks two-way" is not R12's text.
- **R55:** the current row's wording stays. With the set-way rule it reads more literally, because a set way is a vote. The real conflict is with the wording she approved for T-7219 (a-2026-12-20-4), "past any branch". Under that wording T-7219 would carry the north track past `E1745` and strand it again. The plan's follow-up note asks T-7219 to do the opposite without changing the wording. Proposed new R55 wording (28 words, under the 30 cap): "Track direction is player-set and kept, or automatic: a single follows its track's two ends, past any branch not set one way; 2+ tracks keep their laid direction."

Ask Anita: should a branch or crossover she set one way count as a vote that can turn the automatic single it leaves two-way? That is what São Paulo Line 2 needs. If yes, R55's approved wording for T-7219 becomes "...past any branch not set one way..." (28 words). Her earlier answer (a), "a dead-end branch off a one-way single leaves the single one way", covers automatic branches and stays true.

VERDICT: FAIL - redo simpler: in `crossover_through` (and T-7219's `branch_through`), skip a crossover only when its stored way is automatic or set both ways; one set one way ends the run and votes. Drop `crossover_shape` and the neighbour test, and leave `mark_old_branches` alone.
