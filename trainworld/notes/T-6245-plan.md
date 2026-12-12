# T-6245 plan: airports just off a zone's coast

World data orch 14, 12-11. Her words (12-11, after hearing Naha is missing): "yeah lets fix that airport rule and
rebuild just okinawa, i think its by far the most prominent case."

## The fault

`enrich_airports.airports_in(boundary)` keeps an airport only when the zone's boundary covers its OurAirports point.
Coastlines are cut from land data, so an airport on reclaimed land or a beach can sit just outside every zone. It
then belongs to no zone and has no ground trips anywhere, and nothing says so. Found 12-11 (world data orch 14,
scratch scan of every scheduled airport against every `data/packs/*.boundary.geojson`):

| Airport | Zone | Outside by |
|---|---|---|
| ROAH Naha (OKA), about 21M passengers a year | oka | 18 m |
| TNCM Princess Juliana (SXM) | sxm | 44 m |
| IN-0308 Itanagar Hollongi (HGI) | lki | 217 m |
| WBGS Sibu (SBW) | sib | 329 m |
| LXGB Gibraltar (GIB), territory GI | cad (Spain) | 372 m |
| EGPR Barra (BRR) | hih | 398 m |
| UTDT Bokhtar (KQT) | bkd | 589 m |

Okinawa's pack has 6,794 airport outings a day today, all from its nine small island airports. Naha alone should
give about 21M / 2 / 366 = about 28,700 (O&D share 1, pack share near 1).

## The rule (the invariant)

Every scheduled airport belongs to exactly one zone when a zone of its own country lies within `NEAR_M` = 1 km of
its point: the zone that covers it, else the nearest such zone. One owner per airport, so no airport is counted
twice and none is dropped by a few metres of coastline.

- Covered by a zone's boundary: that zone, as today (no change for every airport that is already in a zone).
- Covered by none: the nearest registered zone whose country (registry `country`) is the airport's `iso_country`,
  if its boundary is within NEAR_M. Gibraltar (GI) next to Cadiz (ES) stays out, as it should.
- A zone deciding whether to take an uncovered airport must know the other zones' boundaries near it: take the
  registry's zones whose `box` is within NEAR_M of the point, read their `data/packs/<id>.boundary.geojson`, and take
  the airport only if this zone is the nearest. Read-only; no new file. (If the boundary files are not all present
  in a tree, a zone without one is skipped; say so in the log line.)
- One place decides this: `airports_in` (its four callers: tier0.airports, tier0's airport staff step,
  airport_jobs.py, enrich_airports.main all go through it). It needs the zone's id or country to do so; change its
  signature once, not per caller.
- The airport's terminals already snap to a cell within 3 km (SNAP_M), so a point just off the coast places fine.
  Check that Naha's terminals land on oka cells.
- `world_plan.py airports` (`airport_misfits`, T-5571's check) also lists every scheduled airport over 1M passengers
  that no zone takes under this rule and that has a zone within 10 km, so the next case shows up in the check
  instead of in a player's question.

## Done when

- `airports_in` on oka's boundary returns Naha (ROAH) with its nine island airports; the other six cases above come
  out as the rule says (five taken by their zone, Gibraltar not), shown by a read-only call, no pack written.
- Naha's boardings figure and its source (national table or Wikidata, which year) are in the report; flag it if it
  is far from 21M passengers a year.
- The pipeline tests pass (`test_world_plan_airports.py` gains the no-zone case), ruff clean.
- `docs/demand-worldwide.md` "School, airport, medical and attractions" and `docs/demand-sources.md` airport text say
  the rule in one sentence each.

## Not in this task

- No pack is built in the tree, and nothing in `data/packs` is written: the beta's freeze hold is on. Okinawa's
  rebuild is a queue job the orchestrator adds (`world_run.py run --rows oka --rebuild T-6245`, Japan's unit joins),
  held until the beta's `--verify` passes. The other five zones get Naha's fix at their next rebuild (her 12-11:
  only Okinawa now).
