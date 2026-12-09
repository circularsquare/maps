I couldn't create `trainworld/notes/T-5348-design.md` because this session has no write access, so the full note is below for the orchestrator to save as is. I read the plan, both close checks, R27 and R30, and the tree's `cycle.rs`, `stubturn.rs` and `impact_tests.rs` beside master's copies. I did not run `git diff`.

---

# T-5348 design: a reversal at one of the line's own stops passed out of order

**(1) What plan step 1 removes and keeps.** Step 1: "set `stub_s = turn_s` and remove the `stub_s` parameter ... Cut the sentence of the doc at 709 about a stub turn back at a station that is no stop. This deletes the 1 km 'run to a station it doesn't stop at' move. `stub_walk` stays for turns at the line's own stop and at track ends closer than `shunt_m`."
- Master's extra term `turn_s.or((platform_len(n) > 0 && off_stop && !at_stop).then_some(bare))` (master cycle.rs:826) covered every station other than the stop being called at:
  - a station the line never stops at (free when fresh);
  - one of its own stops reached out of order (`bare` = `TURN_MIN_S` there, cycle.rs:804).
- `stub_s = turn_s` removes both.
- It keeps stub turns wherever `turn_s` is Some:
  - the stop being called at (`at_stop`, tree cycle.rs:838-839);
  - a track end (842-843);
  - a lent turn point (840-841).
- "The line's own stop" in step 1 can only mean the stop being called at. By the step's own code, `turn_s` is None at an out-of-order stop that is no track end.
- So the first close check read the plan right. The second read more into the prose than the code says.

**(2) What cycle.rs must do: not allowed, except as a track end or a lend.**
- Own stop passed out of order that is a track end: paid `TURN_MIN_S`, as on master (`bare` is never 0 at a stop node, T-5426 part B).
- Own stop passed out of order that is a lent turn point: free, booked as the lend (tree cycle.rs:894).
- Anywhere else: no reversal. No stub turn, no `turns_from`, and `shunt_walk` refuses stop nodes.
- Why: two-way track already follows this rule.
  - At a station other than the stop being called at, the router never offered `turns_from` (`turn_s` is None at `!at_stop`).
  - The worker's rerun 12 found that offering it broke `t5420_offer_with_two_crossovers_on_one_piece` (wasm/detour_tests.rs:192). That test expects two crossovers on the piece, not a reversal at A.
  - Master's `stub_s` gave one-way track a reversal that two-way track lacked. T-5348 is one reversal rule for both kinds of track, so keeping it for own stops would bring back a one-way-only branch.
- R27's "at one of its stops" means the stop it is calling at.
- R30 only picks among moves that are allowed (an existing crossover or a new one); it adds none.
  - With auto crossovers on, the router lays one at the stop (`with_turn` at `at_stop`).
  - With them off, the line breaks. The plan already accepts that for stations a line doesn't stop at ("or no route when auto crossovers are off. Two-way track already behaves that way").
- Stored cycles that use such a turn keep loading until an edit re-routes them (R32), like the plan's other removed turns.

**(3) Smallest change from the tree: none in code.** `Pass::next` already passes `turn_s` to `stub_steps` (tree cycle.rs:737), and `search` has no `stub_s` (836-857). That is plan step 1 exactly. Only text needs fixing:
- notes/T-5348.md "Before rerun 11/12" describe a change that is not in the diff. Add a line saying it was taken back out under plan step 1, and why (the two-way rule). Correct the report's claim that `stub_s` was limited to own stops.
- R27: the tree's docs/track-rules.md:119 says "at a stop" and notes/T-5348.md:51 says "at one of its stops". Give both the same wording, "at the stop it is calling at", so nobody reads it as covering out-of-order stops.

**(4) t5583: the change is right; keep it.**
- The test checks that a kept line whose stop lost its platform routes again when an edit touches it, with no stop off its path. That doesn't depend on how the line reaches the platform.
- The worker's rerun 11 notes show master's fixture had only one route: A to C, reverse at C out of order, back to B, reverse at A out of order. That is the reversal (2) forbids.
- The two drawn crossovers (impact_tests.rs:712-713) are what the game offers in this case (as t5420 shows), and the fixture's doc comment (699-701) says why.

**Simplicity:** removing the parameter is the simpler model: one rule for both kinds of track and one fewer input to `next`. Not on the edge.

VERDICT: PASS cycle.rs out-of-order own stop: no reversal except as a track end (paid) or a lend (free), as on two-way track; tree already matches plan step 1
VERDICT: PASS t5583 fixture: drawn crossovers keep the test's claim; do not restore the out-of-order turn
VERDICT: FAIL notes and R27 text: notes/T-5348.md reruns 11/12 and the report describe code not in the diff; R27 "one of its stops" is ambiguous

next: resume worker with "keep `stub_s` removed and the t5583 crossovers as they are; fix notes/T-5348.md (reruns 11-12 and the `stub_s` claim) and make R27 read 'at the stop it is calling at' in both notes/T-5348.md and docs/track-rules.md, then report."
