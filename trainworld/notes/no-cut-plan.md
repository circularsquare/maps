# The no-cut plan

Plain summary for Anita, one page: the plan of record for taking the commuter cut off. When anything below changes,
change it here first; the working detail (queue jobs, code) is notes/T-5548-europe-plan.md, the Europe steps in
notes/europe-rebuild-plan.md, the rule history in DECISIONS.md Demand (12-07, 12-12).

## The rule (decided)

- No commuter cut between a country's own zones, anywhere in the world (her 12-07; again 12-12: "i basically never
  want to rebuild a region with cuts"). Zone lines are the game's own, so they shouldn't hold commuters back.
- US state lines count as zone lines: their cut goes too (her 12-12, "lets remove the state boundaries").
- A solve with a cut is a point of comparison only. A country that misses its census gets another function, never a
  cut under another name (Italy).
- Instead of the cut, a commute curve (how fast commuting falls off with distance) is fitted, so that a country's trips
  by distance match its travel survey and its commuters between zones match its census.
- **A country ships with no cut only after its no-cut solve has been looked at** (her 12-12): against its travel
  survey, each number within 40%, where it has one; otherwise checked for reasonableness against comparable countries
  (how, still open: item 5 below). The fit board (T-6292) is where it is looked at.
- Country borders keep a factor: 0.05 by default, 0.07 on Europe's open land borders (her 12-11), 0.08 Mexico-US,
  0 where a border is closed.

## Done

- Japan: no cut, curve pow 1.0 at 10 km with no flat near end; shipped 12-10.
- Europe's survey targets and open-border factor (12-11); full rebuilds skipped for Europe, re-solving the existing
  zones instead (her yes to the Morocco test, 12-11).
- Europe's curve measured with zones solved alone: pow 1.0 at 16 km, no flat near end (12-12, notes/T-5548.md L).
- Fit board designed, mockup at http://localhost:8800/twfit/ (12-12, T-6292).

## Open, in the order they get answered

1. **Europe with no cut** (T-6263, running): every surveyed country's trips by distance and census commuters, solved
   with no cut. These are the figures her yes rests on, not the zones-alone ones.
2. **One curve for the world?** Japan fits at 10 km, Europe at 16 km, same shape. More countries (India found; the US
   waits on her download; T-6293) on the fit board to see whether one curve works or its length follows something simple.
3. **Italy** (T-6294): about 3x its census's commuters between zones with no cut; looking for the real cause.
4. **The fit board's numbers and when it holds a rebuild** (her asks a-2026-12-12-30, -31).
5. **Checks for a country with no travel survey** (her yes 12-12): required, its census commuting between zones where
   the census publishes one, and each fit-board number inside the range of surveyed countries of similar income and
   density; a warning, a zone sending an implausible share of its workers to one other zone, or an average commute far
   outside any surveyed country's. Which sources, and how far the ranges reach, is still to settle.

**Like for like, always** (her 12-12): every comparison sets the same kind of thing side by side: commutes against
commutes (a census of workers, India's distance to work), all trips against all trips (a travel survey), people
against people or trips against trips, and the same day (average or weekday). Where a source can only be matched
roughly, the fit board says so beside the number.

## How countries switch

Each country switches to no cut on its own, when it has been looked at (not one switch for the world). Until then a
country keeps the old cut, and a rebuild of it ships with the old cut (the airport rebuilds of 12-12, her OK) and
takes no cut at its next re-solve after it is looked at. A re-solve recalculates commuting on the zones already built;
it is not a rebuild.

## Order from here

1. Measure (open items 1-3), then her yes on the curve(s) and Italy.
2. One settings change: the fitted curves, the open-border factor, and the country-by-country switch; the old tools
   that softened the cut go (the continuous-city list, the near-line fade).
3. Europe re-solved: Switzerland and Luxembourg first, then the rest of Europe together, then the check against the
   published cross-border counts.
4. The rest of the world, country by country as each is looked at; the US with its state lines.
