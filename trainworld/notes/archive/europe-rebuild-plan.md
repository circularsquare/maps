# The Europe rebuild plan

The rule and what is still open for the whole world: notes/no-cut-plan.md (it wins where the two differ).
Anita's name for this round (12-11): "the europe rebuild plan". Plain summary for her; the working plan with queue
jobs and code detail is notes/T-5548-europe-plan.md (with its check and notes/T-5548-europe-speed.md). Keep this file
current when a piece is added, dropped or done.

## What it changes for players

1. **Commuting inside each country fits real life.**
   - No more halving of commutes at zone lines inside a country (done for Japan already).
   - Trip-distance curves fitted to each country's travel survey: the Netherlands (ODiN 2019), England (NTS 2019),
     Germany (MiD 2017), France (EMP 2019), Italy (Audimob 2019). Targets landed 12-11 (T-6173).
2. **Commuting across borders.**
   - Open European land borders go from 0.05 to 0.07 (her 12-11 "ok yeah 0.07 is fine"; fit T-6174). The same factor
     covers everyday outings across the border. Italy-Slovenia stays 0.05; the rest of the world stays 0.05.
   - The hotspots get their published counts as named rows: Luxembourg (about 229k cross-border workers, about 6k in
     the game today), Geneva, Basel, Ticino (414k across the Swiss cantons).
3. **Fixes that ride along:** about 20 European airports' staff figures; Munich airport (Erding) moves into Munich's zone.
4. **Every European zone rebuilt on today's code**, unless the Morocco test (T-6177) shows full rebuilds can be skipped.
5. **Long trips, side by side (her 12-11: "the 5960 should go in as you suggested, run beside."):** T-5960 refits the long-trip pull on all-mode counts and adds a
   check of the cross-border long-trip factor (0.5 today, never checked against counts). It stays its own task; if its
   values are in before Europe's final join they ride along, otherwise one market-only pass picks them up later.

## Not in it

- The one-way cross-border flows (into the Netherlands from Germany and Belgium, from France into Belgium): the game
  keeps them too even. Would need named rows like Luxembourg's; not planned.
- Bangladesh and Peru: held until after Europe (her 12-11), though Bangladesh may fill an idle gap.

## Steps, in order

1. Survey targets (T-6173, done 12-11) and the open-border factor (T-6174, done 12-11; 0.07 approved).
2. Morocco test (T-6177): can full rebuilds be skipped? Her call on the result. Ran 12-11 14:50: the merged-pack
   solve came out identical to the full one, every commute between every pair of zones the same to the person
   (15.8M commuters, 55 steps both). It saves the detailed rebuilds, not solve time (the solve itself was 7% slower).
   Her 12-11 ~15:00: "sure", skip them. Europe's rebuilds run with `--merged-solve` (about 12-15 h on 6 cores).
3. Measure the game against the surveys now (E2), then fit the curves (E3).
4. Her yes, country by country: each country's before and after; what to do with European countries that have no
   travel survey; Italy, if no curve brings its commuting near its census.
5. One settings change for all of it (no cut, the curves, 0.07, dropping old border lists) (E4).
6. A small dry test on Switzerland and Luxembourg (E5).
7. The rebuilds: Switzerland and Luxembourg first and whole, then the other countries built without their own join,
   then one Europe join. About 26-34 h on 6 cores, or about 12-15 h if the Morocco test lets most rebuilds go.
   Switzerland and Luxembourg ship first; the rest of Europe arrives together. No publish freeze in between.
8. Check against the published border counts (T-5549), on two-way totals.
