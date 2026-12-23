# T-6730 planning session: where it stands (12-23, late)

For whoever picks this up (the planning session after a compaction, or a successor). Her calls are the table at the top of
T-6730.md, with her words; the plan is T-6730-plan.md. This file is only the state.

## Settled with her on 12-23
Everything about how a pair's target is set (the ladder in the plan's "How a pair's target is set"), the lift (a share of
the gap to no border that rises mildly with the origin's income: 0.07526 x income^0.5, the world's total lift as a flat 5%
gives), two kinds of official count, the similar-pair rule, flights as a floor, the children's scaling of Eurostat. She has
been told plainly, and did not object to: flights as a floor on Eurostat pairs too; only open neighbours as references for
the neighbours' share; small far places (Hong Kong, Macau, Luxembourg, Bahrain) as a check for the first build step.

## Open with her
- The multiplier, the final tune. Asked with the table: x1.4 gives 18.71M long trips abroad a day (the live game's level),
  x1.45 19.38M (today's 19.34M), x1.5 20.05M (+4%). I suggested x1.5. France would be about 0.62 of today's trips abroad
  at x1.5 and Japan 0.57; she called the fall in Europe and Japan "a bit of a problem", so the pick is hers.

## Done
- The final run is the seventh pass: artifacts/trainworld/scratch/t6730-plan/r2_neigh7-final.txt, every pair in
  r2_final_pairs7.csv, made by r2_neigh.py (earlier passes kept as r2_neigh_pass1.py to _pass6.py).
- The plan follows it (third update, 654 lines). Its first rework passed its check with fixes (T-6730-check.md); a re-check
  of the reworked plan is the next step if not yet in T-6730-check.md.
- Supporting files in the same scratch folder: r8_counts_verdict.md and r8_official.json (official counts, checked for like
  against like), r7_general.md and r7_plain5.md (the similar-pair rule and its test), r2_income.md (income and the lift),
  r3_*.txt (ways tried and dropped), r4_hotspots.md and r6_counts_*.md (the look-ups), r2_sources.md.

## Next steps
1. Her pick of the multiplier: put it in the plan ("Decided", the totals row, the re-tuned table, landing A1) and in
   T-6730.md's table.
2. Plan re-check by Neon (gemini_audit.py, brief in artifacts/trainworld/gemini/): fix what it finds, save it as
   T-6730-check.md, commit.
3. Tell the world data orchestrator (the session that started this one, local_f52f6ae6-68d2-4be7-983e-b2f839e341d1) that
   the plan is ready to schedule after 0.5.1: landings A1, A2, C, G are its own; B, D, E, F are the trainworld
   orchestrator's. An ack is due for the second normaliser and for income in the lift (complicating factors in demand).
4. T-7559 (everyday trips over borders) is the follow-on: its notes hold her idea (long plus everyday adds up to all
   visits), the join with this plan (the hold at all visits on about nine busy borders), and the faults found in how
   everyday trips over borders are added up.

## Limits this session worked under
Edits and commits only to trainworld/notes/T-6730*.md and T-7559.md, by explicit path; no push. Scripts on one core in the
scratch folder. WebSearch for this session is nearly used up (about 150 of 200).
