# T-6730 planning session: where it stands (12-23, evening)

For whoever picks this up (the planning session after a compaction, or a successor). Her calls are the table at the top of
T-6730.md; the plan is T-6730-plan.md (checked: T-6730-check.md, pass with fixes, fixes made). This file is only the state.

## Agreed by her on 12-23 (all in T-6730.md's table, with her words)
- How a pair's target is set: an overnight count x its day-trip multiple, never above all visits; a neighbour with only GTMD
  the lower of GTMD and no border; an official count replaces GTMD without that limit; pairs that don't touch use Eurostat
  where it has a count, else GTMD; then the 5%, then the multiplier last ("yeah i approve this proposal").
- The multiplier is the final tune, after everything else. India to China at about 80,000 a day is fine in principle.
- Eurostat scaled up for children: ok. Flights stay a floor: fine.
- Pairs that fill to 0: a figure from a similar pair, looked at by hand, not the typical factor.
- Official counts: looked up by Sonnet helpers, each checked for like against like before use.
- Microstates with no zone of their own (Andorra, Monaco, San Marino, Liechtenstein, the Vatican, Gibraltar) need nothing.

## Open with her (asked, not answered)
- Should the similar-pair method be the rule for every pair where GTMD lacks a direction (5,856 pairs) and every pair with
  no figure (13,302), held to no border, replacing the crossings fill and the typical factor? Sized: world long trips abroad
  at x1.0 go from 14.12M to 13.65M a day. Test on 5,061 known pairs of that kind: similar pair x2.1, the fill x5.1 (5 times
  too high), the typical factor x9.7.
- Her review of the 40 hand figures: artifacts/trainworld/scratch/t6730-plan/r7_zero_pairs.md.
- The multiplier (last).

## Running or just back (all files in artifacts/trainworld/scratch/t6730-plan/)
- Like-for-like check of the official counts (Opus helper): writes r8_counts_verdict.md and r8_official.json. Inputs:
  r4_hotspots.md, r6_counts_europe.md, r6_counts_seasia.md, r6_counts_mideast.md, r6_counts_samerica.md, r2_sources.md.
- Similar-pair method sized: r7_general.md, r7_similar_all.csv, r7_zero_pairs.md (scripts r7_*.py).
- The final run so far: r2_neigh4-eufar-guard-official.txt, r2_final_pairs.csv, made by r2_neigh.py (earlier passes kept as
  r2_neigh_pass1.py to _pass3.py).

## Next steps
1. When the like-for-like check is back: one table of counts with a verdict each for her; replace the plan's 10 official
   counts with the ones that pass (r8_official.json).
2. With her answer on the similar-pair rule: one more run of r2_neigh.py (a fifth pass) with the checked counts, the
   similar-pair figures (r7_similar_all.csv) and Andorra out; then the plan's tables, totals and A2 landing brought into line,
   and a short re-check of the changed parts.
3. Then the multiplier with her, on the final totals.
4. Then tell the world data orchestrator (the session that started this one) that the plan is ready to schedule.

## For the build, found along the way (put in the plan at the next edit if not there yet)
- Syria, Jordan and Lebanon are missing from border_factors.json, so the prototype skipped their GTMD figures on pairs that
  don't touch (230 pairs get 4,502 legs a day instead of 18,263). The fit must cover every country in the field.
- Fills from crossings also distort the typical factor (Algeria's is set by its Spain fill): take filled values out of the
  medians.
- The similar-pair method is weak under 800 km and for emigrant ties (Serbia to Germany), and one big neighbour can swamp a
  region's count (South Africa to Tunisia), hence the hold at no border.
- Everyday trips over borders are added up wrongly in the old everyday.py (fixed copy: r2_everyday.py); details are in
  T-7559.md.
- WebSearch budget for this session is nearly used (about 150 of 200).
