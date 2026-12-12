# T-6253: the nine lines master ran that landing 1 leaves broken (read-only, 2026-12-12)

Lines 21, 66, 91, 99, 112, 129, 131, 138, 159. Sources: the 16-line probe and "Landing 1 Korea result after review" in the t6253p tree's `notes/T-6253.md`, and the code there.

## 1. Why each group is no longer mended
- Nothing in the mend changed. Plan 2 (a21dd5274) touched only port restoration, and landing 1 only `cycle.rs`, `propose.rs` and `params.rs`. `mend_cycles`, `mend_one`'s five keep clauses, `lay_line` and `lay_input` are byte-identical across old master, plan 2 and landing 1. No clause rejects anything master would have accepted on the same network. Every one of the nine was already strict `NoWayBack` before `lay_old_passing` (the probe), so all of them depend on the mend on every branch.
- **21, 66: different starting network (plan 2's one edit). Not the search.** They have been broken since plan 2. On plan 2 neither search hit the cap. `lay_input` proposed a crossover four times, and each was dropped without leaving a sketch: either `lay_candidate` refused it (no room) or it was "not found on the cycle's path" (`Ok` with no mark). The fifth search, with those four disabled, closed nothing (199,118 / 172,725 states, uncapped). So `nothing_sketched` here means: no crossover the proposer offers can be laid on the network the one edit leaves. Old master proposed on a different network, built by rerouting each line once per station and picking outer platforms per station, so it offered other crossovers. Landing 1 does not touch this.
- **91, 99, 129, 131, 138: budget on plan 2, unknown under landing 1.** They have been broken since plan 2. There, 91, 99, 129 and 138 used the whole 200k budget on the plain (existing-track) search. These lines have no existing cycle, so that search can only run until it is cut off, which left the candidate pass no budget. 131 was cut off in its fifth candidate round. Landing 1 drops the plain pass from `propose_cycle` and gives each pass its own 200k, which rescued 75, 77 and 83 from the same group. These five still fail, and the landing-1 run recorded no per-line data. Each could still be capped (one queue over all starts, now with candidates, is a bigger search), refused at lay, or rejected by keep clause 5.
- **112, 159: landing 1 itself.** Both ran on plan 2 (83 broken) and broke only with landing 1, like 35 and 117 (not among the nine). There are two causes, and the data cannot separate them:
  - **Proposal pick.** Landing 1 can propose a different crossover: it compares costs before the recount and breaks ties by `lays`, then by start. This was accepted in review.
  - **Mend order.** Landing 1 newly mends 21 lines, several of which come before them in id order: 75, 77, 80, 83, 84, 103, 111 before 112, and 114-145 before 159. Each kept crossover splits pieces and becomes existing track for later lines. It also grows `ok`, the set of lines that keep clause 5 says must still pass. 117 on plan 2 is the proof that this matters: it closed only through other lines' crossovers (0 searches of its own), and lost that when they changed.

## 2. Bug or order?
- There is one real bug, and landing 1 already fixes it: a futile plain search spent the shared budget, so the candidate pass never ran (77, 83 recovered).
- The rest is the order-dependent mend landing on a different set: one id-order pass, no retry, on a different starting network. That design cannot promise "every line master ran still runs", because a single change upstream reshuffles which lines win.
- 21 and 66 may hide a second bug: a proposer/layer mismatch, if their four rejected candidates were "not found on the cycle's path" rather than refused for lack of room. Not established.

## 3. Simplest change, and the probe that settles it
- Candidate change: retry the mend once. After the id-order pass, run `mend_one` again on the lines of `m` still broken (in `mend_cycles`, about 10 lines). This targets the order cause (112, 159, 117, 35) and possibly 21 and 66, since crossovers laid later can open new routes for them. It cannot help a line whose search is capped. Cost: one more `lay_line` per still-broken line, about 64 lines. At the current rate (about 150 s for 140 lines) that adds roughly 70 s, about 15% of the 457 s Korea load. Not worth landing blind.
- Probe first, prints only: one Korea load on the t6253p tree (about 8 min, about 30-40 minutes of one agent, the same shape as the 16-line probe). For the nine lines plus 35 and 117, print:
  - each `lay_input` round's candidate and its outcome: laid, no room, not on the cycle's path, or dropped spot;
  - `capped` and settled count for each pass;
  - `mend_one`'s first failing keep clause, and for clause 5 the `ok` line it broke;
  - then the trial second pass's result per line.
- Reading the result:
  - Mostly capped: the fix is the search bound (T-6252), not the mend.
  - Mostly mended on the second pass: land the retry.
  - "Not on the cycle's path": that is the proposer/layer bug, filed on its own.
