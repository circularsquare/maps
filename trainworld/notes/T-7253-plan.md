# T-7253 plan: Sao Paulo Line 2 turns back 3 km late

**Call made mid-build, 12-20 14:05 (orchestrator, to t7253):** review findings: trainworld/notes/T-7253-review.md (Opus). Mid-build call on its PLAN CHANGE (orch 12): limit the one-way guard in crossover_through to single-track hosts, as Anita's yes was about the single a set branch leaves; a double track's way keeps spreading past a crossover inside the double as on master. Also fix the other two: in the step-5 test assert E1744 is one way after setting E1745 to automatic (so a missed re-derive fails), and make the doc comment say what the code does. Then the full agent_cargo.py test --full and gates.mjs --change fix, and report. A failing test: fix your own code and keep going; ask before you change an existing test's expected result, loosen a check or change a rule.

**Call before launch (orch 12, 12-20), replacing the probe's fix below:** build the simpler model from the Opus check (notes/T-7253-check.md, VERDICT line). In `crossover_through` (ways.rs), a crossover or branch is skipped by a run only when its stored way is automatic or set both ways; one the player set one way ends the run and counts toward the single's direction. No `crossover_shape`, no neighbour test, `mark_old_branches` untouched. Her yes (a-2026-12-20-38): "ok. yes." R55's wording stays. Held save: line 17 of trainsworld-sao-paulo-day-925.save gets a new pin at landing (pins are append-only), not a removed one. The new test folds into an existing R55 test (R55 is at its 5-test cap). Also show, in that test, that working out the ways a second time changes nothing (no back-and-forth).

Rewritten 12-20 after the Opus re-check (notes/T-7253-check.md), against master 87cd3a70c. Nothing here was run.

## Simplest model and invariant
- **Invariant:** a run of automatic single track passes a crossover's end only when that crossover's stored way (`oneway_of`) is 0 or 3. A crossover the player set one way (1 or 2) is a junction like any other: the run ends there and the crossover's way votes at that end (`end_vote`, `join_away`).
- It reads only stored state, so working out the ways again cannot change them. Nothing is derived and repaired.
- **Cause on the save:** E1745 (way 2) and E1743 (way 1) are set one way, but `crossover_through` at N1748 and N1747 still sweeps E1744 and E1741 into the one-way side runs. That strands both west approaches to Teleferico da Providencia (N1764), so Line 2's return run detours 3 km to Santos Dumont.
- **With the change** (traced by the check, to be confirmed on the save): N1748 and N1747 become all-single junctions; the group rule finds disagreeing outer ends at N1724 and returns None; E1744 and E1741 come out two-way; E1745 and E1743 can be reached again.
- **Nothing simpler:** the probe's `crossover_shape` neighbour test guessed shape from geometry and also changed `mark_old_branches`. Automatic turnback crossovers are laid with way 3 (wasm/turns.rs:523), so they are still skipped.
- **Track rules:** 0 rows added, 0 removed. R55's words stay; its code cell gains `crossover_through`.
- **Goals:** no refusal, rollback or undo added; no goal made less true. Same approach she said yes to.

## Changes
- **ways.rs `crossover_through`:** the one `crossover_across` end at the node counts only when `oneway_of` of its piece is 0 or 3; otherwise return None. Update its doc comment to say so. No other function changes.
- **checks/fixtures/t7253-sao-paulo-day-925.save:** byte copy of `C:\Users\anita\projects\maps\artifacts\trainworld\feedback\discord\bug-reports\1581360765879713963-1-trainsworld-sao-paulo-day-925.save` (131,127 bytes, SHA-256 1F54DF0C...6DF73, same as the held-saves copy).
- **docs/test-scenes.md "Her saves":** one bullet under the fixtures list: the file, "Discord community save 12-20: Line 2 (line 17) serves Teleferico da Providencia from the west over one-way branch chords E1745/E1743", the test name, T-7253.
- **docs/track-rules.md R55:** code cell adds `crossover_through` beside `run_through`.
- **wasm/oneway_tests.rs:** a plain helper fn `t7253_sao_paulo_line2_reaches_its_middle_stop` (no `#[test]`), called from `t7112_ways_after_an_edit_match_a_reload` beside the T-7128 calls. It loads the fixture through `mend_tests::load_fixture_save` (returns early when absent), `TrackApi::new(-46.63, -23.55, true)` and `set_load_level`, like `load_t7112_fixture`. It must show:
  1. Premise (true on master): E1745 runs N1743-N1748, E1743 runs N1743-N1747; `oneway_of` is 2 and 1. If ids differ, stop and report.
  2. `edge_way` is 0 for E1744 and E1741 (master: 1). Fails on master.
  3. Line 17 turns back only at its end stops: its `back_path` enters N1764 over E1745 or E1743, and has no reversal (two consecutive entries on one piece in opposite directions) at Santos Dumont or anywhere but its two end stops, Praca XV and Terminal Gentileza (find nodes with `scenes::station_named`). Fails on master (reverses at N1049, back[51..52], and at N1764, back[79..80]).
  4. No back-and-forth: `all_ways` equals that of a save and reload.
  5. The edit that can fail: `set_edge_oneway(E1745, 0)`, then back to 2; `all_ways` equals a reload of the edited save, and E1744 is two-way again.
- **Order:** add the fixture and helper first and run it on master; it must fail on 2 and 3. Then change `crossover_through`.

## Readers of `crossover_through` (one owner: ways.rs; the way it reads is owned by `TrackRec`, read through `oneway_of` ways.rs:29)
- ways.rs:155 `flip_reversals` (called at world/load.rs:792)
- ways.rs:423 `past_crossover` -> ways.rs:439 `way_step` -> ways.rs:288 `track_trace` (readers ways.rs:312 `agreed_way`, wasm/oneway.rs:230, :441) and ways.rs:457 `run_through` (readers ways.rs:628, :646, :659)
- ways.rs:640 `single_junction` (readers ways.rs:618, :654, :697)
- Not a reader: `track_on_past_crossover` (net/conns.rs:1724), a separate walk.

## Tests that could move
`t7117_set_way_carries_past_a_crossover_end`, `t7176_double_track_way_carries_past_a_crossover_to_a_fork`, `t7112_passing_loop_keeps_its_ways`, `t7112_bypass_keeps_its_ways`, turns_tests `t7112_crossover_keeps_automatic_leg_ways`, and the Berlin day-55/56 tests in mend_tests.rs. If one fails because its crossover is stored one way, stop and report test, expected, got; never change the expected value.

## Deletes
Nothing. The probe's `t7253_probe` was already removed.

## What the player will see
On that save, Line 2 reaches Teleferico da Providencia from the west again and turns back only at its end stops, as in 0.5.0.4, without the 3 km trip to Santos Dumont. Anywhere a crossover or branch is set one way, the automatic single track it leaves from can come out two-way (her yes covers this). No new player text. Changelog: one `--fix` item, track area; while T-7112 is unpublished (the bug is new since 0.5.0.4), add `--note "fixes unreleased T-7112"`.

## Not asked for
None.

## Edit time and derived state
- Edit time ok: one O(1) `oneway_of` read per crossover candidate inside existing walks. No new scan or loop.
- Derived state: none.

## Production files
- trainworld/sim/src/track/ways.rs#crossover_through
- trainworld/sim/src/track/wasm/oneway_tests.rs#t7112_ways_after_an_edit_match_a_reload#t7253_sao_paulo_line2_reaches_its_middle_stop
- trainworld/checks/fixtures/t7253-sao-paulo-day-925.save
- trainworld/docs/track-rules.md (R55 code cell only)
- trainworld/docs/test-scenes.md ("Her saves")

Not the builder's: the held-saves pin. At landing the orchestrator runs `node trainworld/checks/held-saves.mjs` and adds `agent-tree.mjs finish <tree> --pin "trainsworld-sao-paulo-day-925.save:17" --why "T-7253: one-way branch chords end automatic runs"`. Another held line moving is reported, not pinned.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move)
- `node trainworld/checks/gates.mjs --change fix`
- Budget row "Trip figures, sim"; no benchmarks. The orchestrator's NYC figure diff at landing as usual.

## Estimate
About 45-60 min, Gemini Neon. Similar: T-7117 (ways.rs, +37/-21) launch to landing 32 min; T-7176 (+13/-21) 76 min with queueing. Here about 10 lines of code plus a 40-line test helper, one fixture and two doc lines, with a full suite run.

## Appendix: the Neon probe of 12-20 (report r-08f01720)
Ran a temporary `#[ignore]` probe on the save against master (since removed). Verdict (B): `crossover_across` treats the two arms of a Y-fork station throat as crossovers.
- **(A) ruled out:** L17 ("Line 2", Rio VLT) runs Praca XV (N1756) to Terminal Gentileza (N1769); both end stops already turn cleanly (`back[0]` E1680 at N1769, `back[102]` E1712 at N1756). `1719 -> 1744 -> 1745 -> 1720 -> N1764` is a mid-run move into stop [1] of 8, Teleferico da Providencia (N1764).
- **(C) ruled out:** turnbacks on; `route_cycle` and `propose_cycle` both give 1563.687 s, `[53, 103]`, nothing laid.
- **(B) confirmed:** E1745 (N1743->N1748, 48.2 m, stored way 2) and E1743 (N1743->N1747, 51.5 m, stored way 1) both pass `crossover_across`.
- **Topology:** double E1719 splits at N1724 into a 3-track throat. North leg: N1724 <- E1744 (stored 0, derived 1) <- N1748 <- E1740 (way 1) <- E1736 <- N1765. South leg: N1724 -> E1741 (stored 0, derived 1) -> N1747 -> E1742 (way 1) -> E1737 -> N1728. Middle: N1743 has E1720 (two-way, to N1764) on one side and E1745, E1743 on the other.
- **Effect:** `crossover_through(1743)` is None (two crossovers), but at N1748 and N1747 each chord is the only one, so E1744 and E1741 join the one-way side runs and both chords become unreachable. L17's return run (103 entries, 12,922.7 m against forward 53, 5,535.6 m) passes N1764 on the south track, turns at Santos Dumont (N1049, back[51..52]), comes back to N1764 from the east (E1739, back[79]) and reverses there.
- **Its fix (rejected by the call):** a `crossover_shape` neighbour test in `crossover_across`.
- **For T-7219 (filing, not build):** its Context should say "a branch set one way ends the run"; `branch_through` does not exist on master. Check N1748 and N1747 there.

VERDICT: simplest
