# T-6730 planning session: where it stands (12-23, late evening)

For whoever picks this up. Her calls are the table at the top of T-6730.md, with her words; the plan is T-6730-plan.md;
its third check is T-6730-check.md (pass with fixes, fixes made). This file is only the state.

## Wanted again: one update with domestic and holiday places (12-24, late)
Relayed by the T-7600 session (her words at the top of T-6730.md). This replaces "on hold" below: the design is to be finished
with her and built; domestic, trips abroad and holiday places switch on together. What I sent T-7600 for the joint order (my
view, not her word):
- **Landings that move no trip** (may go to master when ready): A1, A2 (in); a new fit landing for her design calls (density,
  distance, the yardstick; pipeline only, the game reads none of it); B (the sim accepts the two world sums, unread); C (the
  pipeline writes them, the fit counts from the rows; the pass writes new arrays beside the old ones); D (sandbox values above 1).
  **Switches:** F, and the visitors switch. **After:** G.
- **E is not built twice:** T-7600's landing B adds the same "which side is this pair on" helper; it should return both rates
  (nearby and faraway). At a joint switch the faraway rate abroad needs no second field: domestic stops reading `t` and abroad's
  moves to the world sum in the same step. Only the nearby rate needs two (`g` on today's sum for domestic, `g_ab` on the world sum).
- **Dropped from B, C, F:** `zone_ag`, `zone_at`, `--abroad`, `dep`, `place_elsewhere_split`, `country_parts.py` ("elsewhere"
  goes in T-7600's landing 0). **G keeps** the four border numbers in `longhaul.json` and `market_zones.Field` (domestic's
  nearby share reads them); only the registry rule and the game lose them.
- **One data pass** (2.5 to 3 h of machine time) serves the world sums and visitors if it runs after the visitors layer and her
  design calls exist, since both world sums depend on them (visitors inside the sum, density averaged, the distance power).
- **Still hers, in order:** (1) what "no borders" means now that country levels are gone; my leaning: the domestic rules with
  the whole world as one country (numbers being run, r14 "World as one country"); this replaces the two-world-numbers question.
  (2) density abroad as domestic (none leaving, 0.75 arriving, shared inside the destination country): taken as hers, a confirm.
  (3) faraway distance abroad as strong as domestic (1.4 against 0.703): the counts are country to country, so they can only
  say whether border numbers still trend with distance; in the same run. (4) visitors' share from abroad per place (a draft
  list from me). (5) the multiplier, last. Not in this update unless she says: everyday trips over borders (T-7559).

## On hold, and not final (12-23, about 23:05)
Relayed by world data orch 22 (which now runs world data), not said to this session: "none of the new long trips stuff is
finalized, we aren't looking at that yet. just go ahead with resolving with no cut when u can". So:
- Nothing after landing A2 gets built. A1 (T-7577) and A2 change no trips in the game; B to G wait for her.
- Nobody asks her to look at the trips abroad figures (the "Before and after" tab included) until she picks it up.
- Everything under "Settled" below is what she agreed in the 12-23 design talk; treat it as the standing draft she may
  reopen, not as a closed design. The plan's own text is unchanged.
- Owed to her when she comes back, not before: A2's real world total, expected about 1% above 15.89M (an estimate).
- Also for then (12-24, relayed by the T-7600 session; her words and the list are at the top of T-6730.md): three ways
  domestic and abroad would differ under T-7600's model, which she agreed should all be addressed. The one that moves
  this plan's figures is the density term at half strength abroad too: the fit is run again on it. T-7600 accepted my
  answers (abroad stays as today, the near level pinned, the open-area list kept). Open there: one nearby pot shared by
  domestic and abroad; if she takes it, nearby trips abroad stay on today's shared sum and landings B, C and F need a
  second look for the ground part.

## Agreed with her in the 12-23 design talk (see "On hold" above)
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
2. Her look comes twice, both only once she has picked the design up again (see "On hold"): the twtrips "Before and
   after" tab that A2 rebuilds, and at F the top rows for five countries she picks.
3. T-7559 (everyday trips over borders) is the follow-on: its notes hold her idea (long plus everyday adds up to all
   visits), the join with this plan (the hold at all visits on 14 busy borders), and the faults found in how everyday trips
   over borders are added up.
4. T-7600 (domestic long trips) ties in through the origin's domestic level, which sets "no border". What holds is in the
   plan's "Simplest model", last bullet: A1 keeps today's four far numbers as the fit's own, F goes out in the same update
   as T-7600's change, and one world far number (about 2.25) is kept as a later tidy-up, not asked of her.
   The evening of 12-23, in order, so nobody repeats it:
   - T-7600's session asked what the level is; answered (the fit needs a level without the country's size in it).
   - It sent rough levels, 0.899 near and 1.1 far for every origin; the fit rerun gave 14.55M at x1.2 (-8.4%). It then
     withdrew them (a slip in its script).
   - It settled a home design with her that had no far level per unit of reach and a world near level of 0.90; I put two
     yardsticks to her (one world pair 0.90 / 2.4, or the four blends). She then withdrew the near part of that design
     ("shorter long trips are all spent at home" is not what she meant), so that question to her is moot as asked.
   - Words she asked for: "domestic" or "inside the country", and "trips abroad"; not "stay home" or "at home".
   - 12-24, evening: T-7600's second session reported the model she chose there (two pots; domestic trips compete only
     inside the country, nearby by reach and faraway by share of the country, one world number each; the per-country
     levels kR, kT go). It asked what that means for the fit. My answers, a view and not her word:
     - Abroad keeps today's stored sums and today's budget and weights, used for trips abroad only, so trips abroad and
       the fit's unit legs do not move (the fit uses today's rates times today's sum over the world sum, which is
       budget over the world sum). No new sum over foreign places only: a border factor would then cancel for every
       country, the Bangladesh fault everywhere. The world sum of this plan replaces today's at F, when she picks
       trips abroad up again.
     - The far level is already the fit's own (landed, 38a267d6b). If the rule's levels go, the near level is pinned
       the same way (0.856, open area 1.149, US 0.910, Japan 0.802) and the open-area list kept; figures then hold
       exactly. Two world numbers (near 0.90, far 2.4, run f24) give the same 15.89M and would match "nothing per
       country"; hers to choose when she comes back to trips abroad.
     - What assumes levels: border_fit.py's read of the rule's near level and open-area list, and its domestic legs in
       "today's legs"; in the unbuilt landings, the text "at home: today's rule, untouched", the border weight kept as
       the weight at home, E's helper and G's "a scenario is levels only". B, C, D, F do not.
   - 12-24, late: T-7600's session asked, at her request, how holiday places would work for trips abroad (its lean: a
     boost that multiplies a place's draw, same shape as the density boost, nearby and faraway). My answers, a view:
     - Her 12-17 calls already cover it and say "add", not "multiply" (T-6730.md "Her 12-17, on resorts"; this plan's
       "L2. Visitors"; T-6846): visitors added to a place's draw, nearby and faraway both, one count per place with a
       share from abroad. Asked that session to show her those words, since she may want something different now.
     - Inside the sharing, so it moves trips and adds none. Between two counted countries the total is the real count
       either way; holiday places decide where in the country the trips land. Border numbers into holiday countries
       fall after a refit; only uncounted pairs and the lift move in trips. Not measured.
     - Order: any, as long as the border fit is rerun in the same update as a change to the weights abroad. A rerun
       is not a second round of design. She had doubted the "tuning abroad twice" claim; I agree with her doubt.
   Reruns: scratch `r11_levels.py <tag> <near, or -1 to keep> <far>` then `r11_compare.py`, about 10 s each; output
   r11_compare.txt. The ninth pass's own files are untouched.

## Limits this session worked under
Edits and commits only to trainworld/notes/T-6730*.md and T-7559.md, by explicit path; no push. Scripts on one core in the
scratch folder. WebSearch for this session is nearly used up (about 150 of 200).
