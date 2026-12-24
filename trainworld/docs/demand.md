[Back to the spec](../SPEC.md)

# 4. Demand: local trips (index)

**Principles** (every demand task reads these first):

- **Simple on purpose**: sensible and fun over fitting real cities. The targets are Anita's two ceiling tests: rail's share of rail
  plus car, walking left out, if a straight train ran between every pair of places, with a 3 minute walk at each end and
  a train every 5 minutes. **A**, at 140 km/h and free: at least 85%. **B**, at 100 km/h for $1.50 plus $0.05 a km: at
  least 50% (`checks/ceiling/`, notes/T-636.md). A complicating factor gets an ack; the work doesn't wait for it.
- **Every task has a "done when"**, stated before the first run: the numbers that end it, plus "would a player see something obviously
  wrong?". Stop when it is met, and never relax it to declare victory. Performance tasks get a looser one.
- **General sources**: global datasets, or a method any census can feed; a one-city source only if very easy.
- **Local demand factors** (by country, region or city kind) are allowed where a worldwide rule misses a real gap and published figures show
  it. A place that already looks right (the US intercity) keeps the worldwide rule.
- **Look outward** for how other games and map makers solve it, and write what you find in notes/ or research/.
- **A demand rule change updates** `docs/demand-worldwide.md`, and the wiki page that states the rule.

The local demand spec was split by area on 2026-10-17 (T-335). Older notes, archive entries and code
comments that cite "docs/demand.md" with a section number or a paragraph name find it here:

| File | Holds (the old section and paragraph names) |
|---|---|
| [demand-sources.md](demand-sources.md) | 4.1 Where trips come from: tiers, cells, res 8 where it is sparse, jobs data, people in institutions, people who work at home, everyday outings, parks, trips below 500 m, school attendance, university attendance, airport ground trips, medical visits, attractions |
| [demand-timing.md](demand-timing.md) | 4.2 Time of day: kinds of day, the average day |
| [demand-mode.md](demand-mode.md) | 4.3 Mode choice and catchment: generalised cost, the ratio curve between rail and the car (T-918), cost damping, walking, driving, parking, routed walking and driving, the interface, lookup, access and egress, walking to a station, riding to a station |
| [demand-kernel.md](demand-kernel.md) | 4.4 Cost of computing it: commuting does not enumerate cell pairs, and steps 1 to 7 (gravity between zones, access per cell, access subzones, station-to-station times, mode choice per subzone pair, loading, crowding) |
| [demand-runtime.md](demand-runtime.md) | 4.4: which cities are open, bare zones, everyday warm-up, the pool and the bubbles' chain, clusters |
| [demand-market.md](demand-market.md) | 4.4: the world market, a composition opens without its zone pairs, the market's distances are on the ground |
| [demand-views.md](demand-views.md) | 4.4: loads by purpose, transfers, the trip explorer |
| [../notes/demand-measurements.md](../notes/demand-measurements.md) | numbers only: 4.4 cost, accuracy of subzones, cost on the real combined network, memory follow-up; the figures behind 4.1's sources, the workers' opening and bare zones, the world market and the trip explorer |

Other demand files: [demand-worldwide.md](demand-worldwide.md) (each rule's worldwide basis, country
by country), [regional.md](regional.md) (the regional layer). In plain words, with figures filled in
from the code: `wiki/index.md` "People and their trips".
