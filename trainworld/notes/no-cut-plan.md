# The no-cut plan

Plain summary for Anita, one page: the plan of record for taking the commuter cut off. When anything below changes,
change it here first; the working detail (queue jobs, code) is notes/T-5548-europe-plan.md, the Europe steps in
notes/europe-rebuild-plan.md, the rule history in DECISIONS.md Demand (12-07, 12-12).

## The rule (decided)

- No commuter cut between a country's own zones, anywhere in the world (her 12-07; again 12-12: "i basically never
  want to rebuild a region with cuts"). Zone lines are the game's own, so they shouldn't hold commuters back.
- A solve with a cut is a point of comparison only. No region is rebuilt or re-solved to ship with one once the switch
  below lands, and a country that misses its census gets another function, never a cut under another name (Italy).
- Instead of the cut, a commute curve (how fast commuting falls off with distance) is fitted, so that a country's trips
  by distance match its travel survey and its commuters between zones match its census.
- Country borders keep a factor: 0.05 by default, 0.07 on Europe's open land borders (her 12-11), 0.08 Mexico-US,
  0 where a border is closed.

## Done

- Japan: no cut, curve pow 1.0 at 10 km with no flat near end; shipped 12-10.
- Europe's survey targets and open-border factor (12-11); full rebuilds skipped for Europe, re-solving the existing
  zones instead (her yes to the Morocco test, 12-11).
- Europe's curve measured with zones solved alone: pow 1.0 at 16 km, no flat near end (12-12, notes/T-5548.md L).

## Open, in the order they get answered

1. **Europe with no cut** (T-6263, running): every surveyed country's trips by distance and census commuters, solved
   with no cut. These are the figures her yes rests on, not the zones-alone ones.
2. **One curve for the world?** Japan fits at 10 km, Europe at 16 km, same shape. More countries (US, India, one more
   developing country; T-6293) on a fit board with one number per country (T-6292) to see whether one curve works or
   its length follows something simple.
3. **Italy** (T-6294): about 3x its census's commuters between zones with no cut; looking for the real cause.
4. **US state lines**: borders.json still cuts commuting across them (0.23; the 12-07 decision raised it to 0.3 but
   kept it). Under "no cut inside a country" they would go to 1, unless she counts state lines as real borders.
5. **When the rest of the world takes no cut.** The switch (below) takes the cut off everywhere at once, but a country
   only gets it when its zones are solved again. Her 12-07 answer ("yes should follow with the rest of the world")
   left open whether that is a world re-solve straight after, or each country at its next rebuild.
6. **Until the switch, rebuilds outside Europe still ship with the old cut** (Bangladesh, Peru on 12-12; Egypt and ten
   others running). They take no cut at their next re-solve, which is a solve, not a rebuild.

## Order from here

1. Measure (1-3 above), then her yes on the curve(s) and Italy.
2. One settings change for the whole world: no cut between a country's own zones, the fitted curves, the open-border
   factor; the old tools that softened the cut go (the continuous-city list, the near-line fade, per-country cut values).
3. Europe re-solved: Switzerland and Luxembourg first, then the rest of Europe together, then the check against the
   published cross-border counts.
4. The rest of the world re-solved, by her answer to 5.
