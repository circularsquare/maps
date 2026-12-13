# T-6340 diag: test 1 fails at reach_tests.rs:169 (quote 74.057925 vs P + V' = 54 + 90.11585)

Read-only, from the tree's diff and master's code; nothing run.

**Premise.** Plan test 1 compares the lengthen's quote with P + V', where V' is the cash `finalize_line_crossovers`
takes on the twin. That holds only if the twin's finalize builds exactly the crossovers that replace the moved ones.

**Observation.** The charge is right; the oracle is wrong.
- One full-length automatic crossover's built value, from the constants: piece `s_len(4.0, 55/3.6)` = 58.13 m of
  single track at grade (75 x 0.6 x 0.5 = 22.5 US$M/km) = 1.307925, plus a junction at each end (0.25 km x 75 x 0.5 =
  9.375, two of them) = **20.057925**. The quote is 54 + 20.057925: the lengthen plus one new crossover at full price,
  exactly what the plan meant. Quote = cash charged already passes (line 168).
- The line turns back at both ends, so it has two automatic crossovers: one in front of End (moved by the lengthen)
  and one past Other at x about 2000 (not reached, stays put; in the case it is already built). The twin's finalize
  builds every blueprint crossover of the line on built track (crossovers.rs:2388-2402), so both: 2 x 20.057925 =
  40.11585. The other 50.0 is cash `run_charged` takes besides track: `charged = cash_before - cash` (crossovers.rs:
  2431) includes `trains_to_buy`. 50 is also the earlier quote/charge gap of mid-build call 2 (124.06 vs 74.06), which
  was trains after the reload. So V' = new End crossover + unmoved Other crossover + trains.
- `crossover_built_value` (net/costs.rs) matches that rule: piece built part plus each end's built junction where the
  crossover makes it.

**What changes next (test only; no production change).** Keep both strict assertions, change what V' is:
1. Twin: assert `twin.last_trains == 0.0` after the lengthen, so P is the lengthen alone.
2. Twin, after finalize: anchor the measuring tool to real cash:
   `charged - twin.last_trains == sum(crossover_built_value(xo))` over every crossover finalize built, within 1e-6.
3. N = sum of `twin.w.net.crossover_built_value(xo)` over the twin's line crossovers whose spot is not one of the
   case's spots that survive the lengthen (in this shape: the End-side ones, x below 1000). Assert
   `|quote - cash charged| < 1e-6` and `|quote - (P + N)| < 1e-6`. Optionally also N == count x 20.057925, worked out
   from `geom::s_len(TRACK_PITCH_M, AUTO_XO_V)`, the single-track price and `junction_cost` at grade, as a check that
   needs no game code.
Plan test 1's wording should read "V' = built value of the replacement crossovers only (`crossover_built_value` on
the twin's new pieces), trains excluded". No tolerance changes.
