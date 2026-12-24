# T-7609 plan: landing A2 of T-6730, by itself

The whole plan is notes/T-6730-plan.md; this file holds its second landing only, so that a builder claims only its files.
Written by the world data orchestrator 12-23. The text below is copied from that plan unchanged; where the two differ,
that plan holds. Read there first: "How a pair's target is set", "Known weak points", "Prototype", "Deletes" (the A2 line).
Its check (notes/T-6730-check.md) passed with this verdict, on the whole plan:

VERDICT: simplest

Since that plan was written, A1 landed (38a267d6b; notes/T-7577.md): a coarse cell shared by several countries is read at its
finer cells, so small places such as Hong Kong now have unit legs from far away. `Field.trip_terms` took the place of
`_sum_parts`. The world total is expected about 0.15M to 0.2M over 15.89M for that reason; name any other cause.

## Landing

- **A2. The new targets, and the preview** (world data; pipeline, tools; about 150 min, a guess).
  - *The look-ups are done* (r9_lookups.md, r10_counts_verdict.md). Still worth a re-read if a source turns up, holding nothing
    up: Iran to Iraq and Argentina to Paraguay. Not looked up yet: Croatia to Bosnia, Russia to China. The 30 largest rule 2
    pairs hold 47% of its targets. A new count is checked for like against like as in those files.
  - *Inputs.* `border_targets.json`: `overnight` keeps the surveys (StatCan, INEGI); a new block `official`, copied from
    r10_official.json without Andorra's two rows (kind `overnight` or `all`, the counts, year, source, read at
    source or not); `under15`, the World Bank's SP.POP.0014.TO.ZS for 2019 (a copy of the download is r2_pop0014_2019.json). No other new source.
  - *`border_fit.py`*: the curve's two numbers with their sources; the ladder in its order; the similar pair as
    r7_noun.py does it (`matched_far`, `less`, `pick`; way c2, the origin itself left out of the totals); 0 for a touching
    pair with no real figure. The flights split stays as it is, and the crossings fill stays for it alone. Every country
    in the field gets rows, Syria, Jordan and Lebanon too. The home ratio, the 0.86 land share and the typical factor go.
    It reads no everyday files. Macau joins the land list.
  - *The multiple* is worked out per cell, with no distance bands: `Field._sum_parts` returns, beside each pair's unit
    legs, the same legs weighted by the curve at each cell's distance; the multiple is the first over the second.
  - *Flights*: every pair that does not touch takes the larger of its target and its flights figure, Eurostat pairs too, the
    hand table's not.
  - As in A1, a worker runs `border_fit.py --dry` only: the orchestrator runs `border_fit.py` to write
    `border_factors.json`, then `gtmdview_plan.py` to rebuild `plan-countries.json` for the twtrips "Before and after" tab.

## Done when

- A2: every pair with an overnight count at the count x its own day-trip multiple, held to all visits and never under the
  count; the multiples printed (the run, touching pairs: 1.14 to 3.89, median 1.78); every rule 2 pair at the lower of
  GTMD and no border; every official count in with its kind, year, source and whether it was read there; no target from
  the crossings fill or the typical factor; every pair with no real figure at its similar pair, never above
  no border unless its flights are, or at 0; every touching pair with no real figure at 0; no pair that doesn't touch under its
  flights figure, the hand table apart; Syria, Jordan and Lebanon in the table; China and Macau touching; no
  everyday file read. The world totals printed beside today's (targets, with the lift, with the multiplier) and, on the
  same counts, within 3% of the ninth run's 10.54M, 13.24M and 15.89M (x1.2). The table above printed
  again from the fit, with nothing in it a player would call obviously wrong.

## Production files

- `trainworld/pipeline/border_fit.py#Inputs#land_targets#rules#read_gtmd#read_air#read_overnight#report`
- `trainworld/pipeline/market_zones.py#Field#trip_terms`
- `trainworld/pipeline/border_targets.json#*`
- `trainworld/pipeline/test_border_fit.py#*`
- `trainworld/pipeline/border_table.py#FIXED_LINKS`
- `trainworld/pipeline/test_crossunit_borders.py#*`
- `trainworld/pipeline/border_factors.json#*`
- `trainworld/tools/gtmdview_plan.py#countries#main`
- `trainworld/tools/gtmdview/plan-countries.json#*`
- `trainworld/docs/data-register.md#*`

Notes on the files: `border_factors.json` and `plan-countries.json` are written by the orchestrator's runs, not by the
builder. FIXED_LINKS gains Macau, with its comment (this one is not a link over water). docs/data-register.md, "Trips
abroad by border": the sources the plan's Production files list names under A2.
