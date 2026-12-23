# T-6730 planning session: where it stands (12-23, end of the design)

For whoever picks this up. Her calls are the table at the top of T-6730.md, with her words; the plan is T-6730-plan.md;
its third check is T-6730-check.md (pass with fixes, fixes made). This file is only the state.

## Settled with her on 12-23: everything
- How a pair's target is set: the ladder in the plan's "How a pair's target is set" (counts first, GTMD held to no border on
  neighbours, official counts in two kinds, the similar pair where GTMD lacks a direction or there is no figure, flights as
  a floor, Eurostat scaled up for children).
- The lift: a share of the gap to no border that rises mildly with the origin's income, 0.07528 x income^0.5, the world's
  total lift as a flat 5% gives.
- The multiplier: 1.2 ("ok idk i think we can do 1.2x multiple."). Long trips abroad come to 15.96M a day, 17% under
  today's 19.34M. Earlier she had said trips abroad shouldn't drop overall; she chose 1.2 with the table in front of her and
  was told it is one stored number, easy to move.
- Told to her and standing unless she says otherwise: the similar-pair rule is the costliest step for what it adds (about
  1.2% of the world's plan; the check called it borderline).

## Done
- The final run is the eighth pass: artifacts/trainworld/scratch/t6730-plan/r2_neigh8-final.txt, every pair in
  r2_final_pairs8.csv, its tests and counts in r2_rule2_test8.txt, made by r2_neigh.py (earlier passes kept as
  r2_neigh_pass1.py to _pass7.py).
- The plan follows it (fourth update) and has the third check's fixes.
- Supporting files in the same scratch folder: r8_counts_verdict.md and r8_official.json (official counts, checked for like
  against like), r7_general.md and r7_plain5.md (the similar-pair rule and its test), r2_income.md (income and the lift),
  r3_*.txt (ways tried and dropped), r4_hotspots.md and r6_counts_*.md (the look-ups), r2_sources.md.

## Next steps (the build, after 0.5.1; scheduling is the world data orchestrator's)
1. Before landing A2 is launched: read UN Tourism's terms and place its arrivals file at the path the plan's A2 names; six of
   the 28 official counts were not read at their source and are read again there.
2. Landings A1, A2, C, G are the world data orchestrator's; B, D, E, F the trainworld orchestrator's. Trips in the game
   change only at F. An ack is due for the second normaliser and for income in the lift (complicating factors in demand).
3. Her look comes twice: the twtrips "Before and after" tab once A2 has rebuilt it, and at F the top rows for five countries
   she picks.
4. T-7559 (everyday trips over borders) is the follow-on: its notes hold her idea (long plus everyday adds up to all
   visits), the join with this plan (the hold at all visits on 13 busy borders), and the faults found in how everyday trips
   over borders are added up.

## Limits this session worked under
Edits and commits only to trainworld/notes/T-6730*.md and T-7559.md, by explicit path; no push. Scripts on one core in the
scratch folder. WebSearch for this session is nearly used up (about 150 of 200).
