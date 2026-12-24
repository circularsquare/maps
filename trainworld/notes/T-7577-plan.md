# T-7577 plan: landing A1 of T-6730, by itself

The whole plan is notes/T-6730-plan.md; this file holds its first landing only, so that a builder claims only its files.
Written by the world data orchestrator 12-23. The text below is copied from that plan unchanged; where the two differ,
that plan holds. Its check (notes/T-6730-check.md) passed with this verdict, on the whole plan:

VERDICT: simplest

The bullet about the far level was added after the check, on 12-23, for T-7600 (Anita 12-23 18:12: "i dont understand why
dampening affects abroad. i think it prob shouldnt"). Nothing A1 changes reaches the game: `border_factors.json` stays as it is.

## Landing

- **A1. The fit's legs are the game's** (world data; pipeline; about 70 min). `Field._sum_parts` also returns the
  trips' own terms (the ground formula with its fade past 300 km) and the unweighted sums; `border_fit.py` takes its
  unit legs, today's legs and "no border" from them (each place's legs times today's normaliser over the world one,
  ground and far formula apart, at the place centre for now), keeps `closed_share` as it is (a tenth on the factor
  and on the room), holds the lift as two stored numbers (0.07527 and the power 0.5, on the `gdp` in
  world_field.countries.json over the US's, at most 1) and the multiplier 1.2 as a third, applied last (`fit_lambda` and the
  world total it aimed at go). It also checks how the fit and the game treat small places whose coarse cell belongs to a
  neighbour (Hong Kong, Macau, Luxembourg, Bahrain): where the game makes trips to them, the fit must have unit legs. A worker may run `border_fit.py --dry` only; writing
  `border_factors.json` is the orchestrator's run.
  - *The far level is the fit's own* (added 12-23; T-7600's landing L1 is ordered after this and stops without it).
    `Inputs` reads `[kR, kT]` from the registry's rule (`domestic`, `domestic_by_country`; border_fit.py lines 223-226),
    and master's registry already carries the 0.5.1 dampening (506280699: far 1.2 or 1.3 for eight countries), so a
    fit run before this would already move figures (15.67M against 15.89M in the prototype). `self.kT` becomes four
    stored numbers beside the lift's: 3.899 for the rule's open-area countries, 2.001 US, 1.833 Japan, 1.917 for the
    rest. That covers every use: `lift_room` and the report's "no border" (lines 379, 494), and the domestic legs at
    line 239 that feed the home ratio until A2 drops it. `kR` stays read from the rule. Check: the pinned `kT` equals,
    country by country, the one read from the registry as it was before 506280699, and the `--dry` table is the same
    with tonight's registry and with that one.

Done when: notes/T-6730-plan.md "Done when", the A1 line, and the far level's check above.

## Production files

- `trainworld/pipeline/market_zones.py#Field#_sum_parts#normalisers#r5_terms`
- `trainworld/pipeline/border_fit.py#Inputs#fill_missing_units#lift_room#at_level#fit_lambda#report#main`
- `trainworld/pipeline/test_border_fit.py#*`
