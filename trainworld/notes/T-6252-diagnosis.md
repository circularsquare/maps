# T-6252 diagnosis: why a 0.4 save's old-line mend takes 180 s, and why a 39 s reload follows

Read-only, master 341c7bcf9. No new run: the planner's Korea run (`sim/target/agent-test.log`, 12-11) has the per-step log.

**What is slow.** `mend_old_cycles` (wasm/mend.rs) mends 147 of Korea's rail lines one at a time, about 1.2 s each,
evenly (every progress line covers 1-6 lines in 1-4 s; no single slow line). Then `reload_as_saved` runs the whole
`reload_with`, whose "deriving the network" step takes 39.3 s; the same step took 1.7 s at the start of the load.
After the load 79 rail lines are broken, so roughly half the mended lines likely failed (not checked line by line).

**Why the mend is slow.** Each line runs the edit tool for adding one line (`lay_line`, wasm/turns.rs) on the whole
network, and that tool is built from cycle searches. A line being mended is one whose cycle does not close on existing
track, so its existing-track search cannot stop early: it settles states until `CYCLE_SETTLE_MAX` (200,000, params.rs).
`Pass::search` has no lower bound (T-5415's bound and per-hop cap were never built). Searches per line:
- `terminal_scissors`: one `route_cycle`. `lay_input`'s first round runs the same search again on the same network.
- each `lay_input` round (up to 32, about one per crossover laid): `route_cycle`, then `propose_cycle`, whose
  `search_one` runs the same existing-track pass again before adding candidates. So two copies of the failing search per round.
- `write_cycle_runs`, then `CycleInput::on_track`, then `route`: `route_cycle`, and a second one where `no_partway` is set.
So a line needing two end crossovers runs about 6-8 capped searches. At about 150-200 ms each (my guess; not timed)
that is the 1.2 s. Each laid crossover is also a sketch (`derive_trial`), which repeats some whole-network passes
(`refresh_line_views` and `back_over` over every line, the crossings list re-sorted, `rebuild_edge_lines` when a path
changes). These are likely smaller than the searches; also not timed.

**Why the reload is slow, and why it is there.** The mend's sketches skip the service, so the load derives and
services everything a second time. Its 39 s is not the derive (1.7 s the first time). It comes from `keep_backs`
(perdir.rs) and the return-fill loop in `reload_with` (world/load.rs). With the lenient window closed, both now try
every line that fails the strict check: `partner_offer`, then `CycleInput::on_track`, which runs up to 2 capped
searches. Those lines are mostly the ones the mend just failed to close, so the reload repeats the mend's failed
searches: about 79 lines at about 0.47 s each.

**Simplest model.** The mend's result is stored once in the save, so the work being "once per load" is fine. The fault
is the same as `lay_old_passing` per station: a whole-network operation repeated per item, and here repeated within
each item. Fixes, smallest first:
1. **No second reload** (about 35 of 39 s): mend.rs#reload_as_saved does one `touch_all` derive (1.7 s) and only the
   service half of `reload_with`. Split world/load.rs#reload_with into a network half (derive, returns, fill, merge,
   old loops and passing) and a service half (settle_lines on, `reservice`). The fill and `keep_backs` re-run nothing
   the mend did not just try. Check: the same 79 broken lines as master's list in notes/T-6243-plan.md. About 45 min.
2. **One existing-track search per round** (likely about half of the 180 s): `propose_cycle` already runs the plain
   pass. Let the Proposal carry that pass's best cost, drop `lay_input`'s own `route_cycle` (wasm/turns.rs#lay_input),
   and hand `terminal_scissors`' search to the first round (turns.rs#terminal_scissors#lay_line). Every line edit on a
   big save gains the same. Start with a probe in net/cycle.rs#route_cycle_in that counts capped searches per line and
   their ms, so the split between searches and sketches is measured, not guessed. About 75 min; full suite.
3. **Make a failing cycle search cheap** (the general fix): T-5415's lower bound or per-hop cap in net/cycle.rs#Pass::search.
   It shares a cause with T-6253's `CYCLE_SETTLE_MAX` lead, and a failing search would end in milliseconds wherever
   it runs. This is a design task with its own plan, not tonight's.
"No mend at all" (old lines keep turning back without crossovers) would remove all 219 s. It keeps two cycle rules
alive, one for old lines and one for new, and it is a rule players reason about, so it is Anita's call. Not recommended.
