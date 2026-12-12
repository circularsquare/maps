# T-6252 diagnosis: where an old save's mend and the reload after it spend their time

Read-only, 12-12, master 66e236817 (after T-6253's landings a21dd5274 and 427bb458a). Nothing was run. Paths are under
`trainworld/sim/src/track/`. Replaces the 12-11 version, written before T-6253's landing 1 (its fix 2 is kept below in
a simpler form; its fix 1 is dropped, see "The reload").

## Figures this rests on
- T-6253 probe on master before landing 1 (notes/T-6253.md, korea.log table): "mending old lines" 165.6 s, of which
  **159.5 s inside `search_one`** (814 calls, 2628 passes, 259 capped, 407 found). The mend's other work (sketches,
  `derive_trial`, keep clause 5's `check_line` calls, rollbacks, `end_ops`) is the other **6 s, about 4%**.
- Same table, "deriving the network" (the first derive and the reload's, summed): 42.6 s, of which 37.7 s in search
  (91 calls, 66 capped). The plan-2 run timed them apart: first derive 1.3 s, the reload's 29.9 s. So **the reload is
  about 90% cycle search**; the derive itself is the 1-2 s it is at the start of the load.
- Plan-2 run (mend 152 s for 140 lines, reload 30 s, load 293 s) against landing 1's run (load 457 s, the passing edit
  15 s faster, no per-step log): about 180 s more went somewhere, almost certainly the mend, since landing 1 gave
  every pass its own 200,000-state budget and mended 21 more lines. **Today's mend is likely about 300 s; not
  measured.** Search is its cost either way.
- Rate: the capped counts put a settled state at about 2-3 us (estimate, not timed per state); a capped pass is
  200,000 states, about 0.4-0.6 s.

## Why the searches cost so much
A line in the mend list has no cycle on existing track (that is why it is broken), so `route_cycle`, the
existing-track search, cannot stop early: with `ub` infinite it settles every reachable state (start, entry, layer,
lend bits) or stops at `CYCLE_SETTLE_MAX`. A heuristic or lower bound cannot shorten a search that finds nothing; only
a finite `ub` or a smaller budget can, and both change which lines get mended.

## The same search, run again on the same network
`mend_one` -> `lay_line` (wasm/turns.rs) runs line `l`'s existing-track search at these places, all on
`CycleInput::line(l)`:
1. `terminal_scissors`: `route_cycle` (futile for a broken line).
2. `lay_input`, every round (up to `LAY_ROUNDS` = 32): `route_cycle`, then `propose_cycle`. When the round's candidate
   is refused, not found on the cycle's path, on a dropped spot or offered again, it is unlaid and disabled: the network
   is back as it was, so the next round's `route_cycle` repeats the last one exactly. Only `propose_cycle` changes (its
   disabled list grew).
3. `write_cycle_runs` -> `CycleInput::on_track` -> `route`: `route_cycle` once more (when nothing was laid the runs
   don't join, so it searches), on the network `lay_input` left, whose answer `lay_input` already had.

Count per line:
- **Not mended, r rounds** (lines 21 and 66 ran 5): r + 2 existing-track searches on one network, all futile; 1 is
  needed. Candidate passes: r rounds of `propose_on` (one pass plus reuse passes each), all needed.
- **Mended with one crossover**: 4 existing-track searches on 2 networks (futile at 1 and round 1, found at round 2 and
  in `write_cycle_runs`); 2 are needed.
- `check_detour_offer` (detour.rs) does the same in edits: `now` is `lay_input`'s round 1.

Landing 1 already removed the copy inside `propose_cycle` (its passes now include existing track); the copies above are
what is left. Before landing 1, 218 of the 259 capped mend calls capped on the first plain start: the futile
existing-track search is the expensive repeated one. Its share under landing 1 (where candidate passes grew) is what
the plan's probe measures; my estimate is 30-50% of the mend.

## The reload
`reload_as_saved` -> `reload_with`: the return fill (world/load.rs:56-82) runs `on_track` for every line whose stored
return fails and whose run 0 passes alone, and `settle_lines` (:254) may run it for lines off their path. With the
lenient window closed these are the lines the mend could not close, about 64: one futile search each, about 0.45 s,
the 30 s. `keep_backs` and `partner_offer` map paths and search nothing.
- **It is not a repeat of the mend's search**: the network has the crossovers kept for every later line. And it
  changes results: in the plan-2 run line 117 had no searches in the mend and ran only after this reload, "via other
  lines' mended crossovers" (T-6253's 16-line table). So the 12-11 plan's fix 1 (skip the fill after the mend) would
  change which lines run; it is dropped.
- Only a cheaper search shortens it without a result change.

## Cost per settled state (for the follow-up)
Each settled state of `Pass::search` (net/cycle.rs) recomputes, from its entry alone, work its other states at the same
entry (other starts, layers, lend bits) already did: `next()` builds fresh Vecs from `moves_from`, `turns_from`,
`stub_steps`, `shunts_from` with a `shunt_walk` per shunt, and in candidate passes `cands` (corridor geometry and a
linear `disabled` scan per track) and `far_cand` (a walk along the corridor). `stops()` calls `stand_at`, and
`aimed_platform` (platgoal.rs:113), which counts, for each platform place, the users among **every line in the
network**: a whole-world scan for each state that arrives at its layer's stop. The State key also goes through
SipHash in `best_at`. Which of these dominates is not measured; the plan's probe times them.

## What it is not
- Not the derive or reroute per kept crossover: `sketch` is `apply_raw` plus a local `derive_trial`, part of the 4%.
- Not keep clause 5: one `check_line` per `ok` line on a split piece, inside the same 4%.
- Not a bug that changes results: every repeat returns what the first search returned (if unsketching restores the
  network, which T-6253's plan 2 fixed for port sides).

## Fixes, smallest first
1. **One existing-track answer per network state in `lay_line`** (the plan, notes/T-6252-plan.md): exact, mend and
   line edits only; leaves the reload and one futile search per line.
2. **A cheaper settled state** (follow-up, sized by the plan's probe): compute each entry's successors and stop match
   once per search instead of once per state, and count `aimed_platform`'s users once per search. Exact; shortens
   every cycle search (mend, reload, passing edit, player edits).
3. Not recommended: a smaller budget or a finite `ub` for the mend, or no mend. Each changes which lines run.
