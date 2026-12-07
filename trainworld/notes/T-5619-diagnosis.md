# T-5619 diagnosis (read-only, 2026-12-07; no code changed)

**Verdict.** I1 is right, `check_line` is too lenient. 19 of 20 are a real line-writer gap; 1 is a test setup. Run with
`--ignored`, the 19 fail only at the wrap, at the first stop, on the first edit that makes a balloon (`balloon_fixture`,
`turn_end` on teardrop/barbell stems, `long_balloon`); ring circles in the same tests pass.

**Invariant (R9, R18, R27; I1 as written, keep it).** A running rail line's stored cycle is a closed walk of stored
moves: every step and every wrap passes `steps_on` (through move, same-track turn on two-way track, or stub move).
Open line: run 0 -> run 1 -> run 0. Loop: each run is its own lap closing on itself (`exact_closed`, `run_ins`), as
the service already times it (round trip 2 x the longer lap).

**Why loops break.** A simple line is routed stop to stop (`route_simple`, wasm/platforms.rs:426); the pass that
rewrites runs as one closed cycle skips closed stop lists (`cycle_run_ops`, wasm/turns.rs:352), and so does
`line_turns` (no turn crossover or scissors is asked for at a loop's first stop). The lap leaves on the outbound
track and comes back on the inbound one: a sideways jump (T-5049's teleport). On one-way double track the only legal
reversal is a stub turn, whose wrong-way legs and crossover must be in the stored lap; nothing routes them, so buying
the Terminal the player's way could not help. `route_cycle` returns none for a balloon (plan 72-1), so no mend can.

**Why check_line accepts them.** `check_route_back` checks the wrap only for open lines (`runs_join` filtered to
`LoopKind::None`, net/validate.rs:422). A circle gets only `closes_on_track` (which platform, not whether a move
exists), a balloon nothing, a runs-once line nothing (no return).

**The setup one.** station_links_save_and_load fails on drop at C after its raw `w.net.set_platform_len(b, 0)` under a
running line: `kept_back_runs` drops the kept return and the worked-out one does not start where run 0 ends. Fix:
`w.allow_invariant_breaks()` before the raw writes. If it still fails, the decoded world is the cause: T-5662.

**Smallest fix.** Leave I1. Do not tighten `check_line` first: every balloon in a save would load broken with no
router able to mend it. Fix the writer: route a loop's lap with the full-loop router so it starts where its closing
arrival steps on (stub legs and crossover, or a turn), lifting the `closed` skip in `cycle_run_ops` and `line_turns`.
That is 72-1's core plus the writer half of 72-3c; it answers 72-0's question 2 (two-way balloon = two laps, as I1
checks). `check_line` takes the per-lap wrap clause in 72-5's fold. Balloon trips lengthen by the stub run: figure diff.

**Where.** After 72-2 (one writer) and 72-3b (same files), before T-5662/72-4a (its fill pass then stores closed laps)
and T-5663. Trying T-5619 at the 72-3b and 72-5 gates will fail: both leave loop lines on the old path.

Runs: `agent_cargo.py test -- --ignored`, main tree, 15:42Z (66 failed), then the 20 alone (20 failed).
| cause | count | what to do |
|---|---:|---|
| T-5619 / T-5599, T-5620, T-5545, T-5612 / older data-needing ignores | 20 / 34 / 12 | this note / their tasks / none |
