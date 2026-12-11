# Why the registry's localTrips fell 2-9% after 12-09 (read-only diagnosis, 12-11)

Scripts: scratchpad `localtrips/cmp.py` (registry at two revs, by country) and `walk.py` (each registry commit since 5182b3fad).

**One commit did it.** 1b9082205 (world run 20261210-031946, "sync game json from freeze 20261210-042451")
changed localTrips for all 4,892 cities at once, median x0.912; every other registry commit since 5182b3fad moves
only the cities its run rebuilt (0-174, median ~1.000). 5182b3fad -> HEAD: 4,872 down, 19 up, 0 unchanged.
By country (median ratio): US 0.969, JP 0.954, KR 0.955, GB 0.932, FR 0.923, DE 0.912, CN 0.928, RU 0.905,
TH 0.909, IN 0.905, ID 0.912, MX 0.889, EG 0.870, AF 0.813, MN 0.775. NYC 68.80M -> 67.00M (-2.6%).
Countries no run rebuilt (US, DE, FR) fell like the rest, so the packs are not the cause.

**What changed:** the sim code the count runs. `pipeline/zones.py local_trips()` runs `sim/src/bin/zone_summary.rs`
over every pack; it reports `2 * (DemandApi commuters + EverydayApi outings)`, from the same constructors the game
uses when a city opens. zone_summary.rs and zones.py are unchanged since 12-04. Two sim landings before that run
changed what the constructors count:
- 96c4694b2 T-5980 (landed 12-09 23:15): no local trip under 500 m straight line, commutes and everyday alike, cut
  once when a city opens. Tokyo calib at landing: trips a weekday -2.35%, mostly walking (notes/T-5980.md).
- 427d0a53d T-6031 (12-10 01:22): those cut everyday trips are no longer re-spread onto the home's longer trips,
  so the cut really removes them (it was partly hidden before).
The run started 03:19, after both. Places with more short trips (dense, short everyday trips) lose most; car
countries (US) least.

**In play, or only the count?** In play. An opened city loses the same trips (DemandApi::new applies `drop_short`;
the everyday sampler drops cut draws), so a player sees fewer trips, nearly all short walking legs; rail riders
barely move and transit share rises slightly (Tokyo +0.8 points). The registry now matches what an opened city
computes; the unopened-zone bubble, Cities tab country rows and the worker's per-city weights read it.

**Intended.** T-5980 (an approved plan, notes/T-5980-plan.md) plus its fix T-6031. Not a mistake. The only thing
nobody wrote down is the world-wide size: about -9% local legs by median, up to -22% (Mongolia).
