# T-6730 planning session: where it stands (12-23, end of the design)

For whoever picks this up. Her calls are the table at the top of T-6730.md, with her words; the plan is T-6730-plan.md;
its third check is T-6730-check.md (pass with fixes, fixes made). This file is only the state.

## Settled with her on 12-23: everything
- How a pair's target is set: the ladder in the plan's "How a pair's target is set" (counts first, GTMD held to no border on
  neighbours, official counts in two kinds, the similar pair where GTMD lacks a direction or there is no figure, flights as
  a floor, Eurostat scaled up for children).
- The lift: a share of the gap to no border that rises mildly with the origin's income, 0.07527 x income^0.5, the world's
  total lift as a flat 5% gives.
- The multiplier: 1.2 ("ok idk i think we can do 1.2x multiple."). Long trips abroad come to 15.89M a day, 18% under
  today's 19.34M. Earlier she had said trips abroad shouldn't drop overall; she chose 1.2 with the table in front of her and
  was told it is one stored number, easy to move.
- The similar-pair rule scales by GTMD's own totals, with no UN Tourism file (its terms may not allow it in a public
  project): no new source to build, 0.8% of the world's plan. Files made from the UN file must not go anywhere public
  (r7_similar_all.csv, r7_region.json, the target_now column of r7_similar_gtmd.csv).
- Official counts: 35 in use after two like-for-like rounds, all but Iran to Iraq and Argentina to Paraguay read at source.

## Done
- The final run is the ninth pass: artifacts/trainworld/scratch/t6730-plan/r2_neigh9-final.txt, every pair in
  r2_final_pairs9.csv, its tests and counts in r2_rule2_test9.txt, what moved in r2_neigh9-moved.txt, made by r2_neigh.py
  (earlier passes kept as r2_neigh_pass1.py to _pass8.py).
- The plan follows it (fifth update) and has the third check's fixes.
- Supporting files in the same scratch folder: r10_official.json, r8_counts_verdict.md and r10_counts_verdict.md (official
  counts, checked for like against like), r9_lookups.md (the second look-ups), r7_noun.md (the similar-pair rule and its
  test), r2_income.md (income and the lift),
  r3_*.txt (ways tried and dropped), r4_hotspots.md and r6_counts_*.md (the look-ups), r2_sources.md.

## Next steps (the build, after 0.5.1; scheduling is the world data orchestrator's)
1. Landings A1, A2, C, G are the world data orchestrator's; B, D, E, F the trainworld orchestrator's. Trips in the game
   change only at F. An ack is due for the second normaliser and for income in the lift (complicating factors in demand).
2. Her look comes twice: the twtrips "Before and after" tab once A2 has rebuilt it, and at F the top rows for five countries
   she picks.
3. T-7559 (everyday trips over borders) is the follow-on: its notes hold her idea (long plus everyday adds up to all
   visits), the join with this plan (the hold at all visits on 14 busy borders), and the faults found in how everyday trips
   over borders are added up.
4. T-7600 (trips at home set separately, her 12-23 call there) ties in through the origin's domestic level, which sets "no
   border": the plan's "Simplest model", last bullet. Its session asked on 12-23; answered the same day. Open: which
   size-free level the fit reads after T-7600, and whether landing C's pass also stores T-7600's home-only sums.
   Her words relayed by that session the same day (T-6730.md, row "Landing with T-7600"): domestic fit, then abroad fit,
   landed together in a later update. So F waits for T-7600 and the fit is rerun on its levels first, with the table and
   the 1.2 shown to her again. The landings that change no trips (A1, A2, B, C, D, E) can go ahead, if she and the
   orchestrators agree; A1 then holds today's four levels as the fit's own numbers so the 0.5.1 dampening moves nothing.
   First try at T-7600's rough levels (0.899 near, 1.1 far for every origin): 14.55M at x1.2, 8.4% under 15.89M;
   scratch r11_compare.txt, rerun with `r11_levels.py <tag> <near> <far>` then `r11_compare.py` (about 10 s each).
   Those levels were withdrawn. T-7600's settled home design gives no far level per unit of reach, so the fit keeps its
   own yardstick for "no border". Open, hers: one world pair (near about 0.90, far 2.4, which holds 15.89M; Europe's open
   area 6-14% lower, Japan and India about 10% higher) or today's four blends kept as the fit's own numbers. The plan's
   "Simplest model", last bullet, has both. The T-7600 session asks her.

## Limits this session worked under
Edits and commits only to trainworld/notes/T-6730*.md and T-7559.md, by explicit path; no push. Scripts on one core in the
scratch folder. WebSearch for this session is nearly used up (about 150 of 200).
