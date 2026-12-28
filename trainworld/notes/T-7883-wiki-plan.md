# Cable cars stage 6: docs and wiki, with maglev and a page on picking a mode (plan, 12-28)

Stage 6 of notes/T-7883-track-design.md, joined with the modes' wiki pages promised for 0.6. Written by the new modes' planning
session. **After stage 5** (notes/T-7883-trips-plan.md) **and T-8002, T-8137**: the wiki waits until what it describes has landed. Before 0.6.

## What is missing

- The docs follow each landing already (track-and-service.md, track-rules.md, ui-map.md have cables; stages 4 and 5 change their
  own sections). This task only reads them against the code.
- The wiki has monorail, rubber-tired metro, Metro and Intercity in its tables. It has **nothing on cable cars or maglev**, and no
  page that says what each mode is good for.

## 1. A new page, `wiki/cable-cars.md`

Shaped like `ferries.md`. Figures as markers, read from the code when it is written. What it says, in this order:

- A cable car line is a cable with small cabins going round all day, one every few seconds. Nobody checks a timetable: half the
  gap is the wait.
- **Building it.** Draw it like track. It is always two cables, one each way, up in the air. Each click puts a tower. The price a km is
  the same over flat ground, hills and water, towers included. It goes over roads, buildings and other track at another level.
- **One line a cable.** No branches, no other line on it, and it joins only other cable. At the end stations cabins go round to the
  other cable.
- **Slow, and that's fine.** Top speed, time in a station. A few km in a dense or steep place is where people ride it.
- **Riders.** Cabin size, most cabins an hour, so most riders an hour each way. No minutes for boarding or leaving, unlike a
  train ([[perceived-minutes]]). Usual fares. No fans.
- **What it costs to run**: cabin price, per cabin-km, the track's upkeep ([[upkeep]]).

Nothing on hills slowing walkers or cars: the game doesn't do it (Anita, 12-27: left as it is).

## 2. A new page, `wiki/picking-a-mode.md`

One idea: what each mode is for. One line each, no table of figures (the Modes window has it, and [[train-speed]] and
[[train-length-and-cars]] have the rest): Train, Metro, Intercity, High speed, Tram, Monorail, Rubber-tired metro, Maglev, Cable car, Bus and
BRT, Ferry. Then two short paragraphs:

- **What can share track.** Train, Metro and Intercity run on train track and may run on high-speed track; High speed needs its
  own; tram, monorail, rubber-tired metro, maglev and cable each keep to themselves. Checked against `join_group` and `fit_kind`
  before writing, not from this plan.
- **Turning a mode on.** Some modes start switched off. The gray plus after the last icon opens the Modes window, where you tick them.

## 3. Pages that gain a row or a sentence

| Page | Adds |
|---|---|
| train-speed.md | maglev and cable rows in the type table; their track's speed cap, tightest bend and ramps |
| train-length-and-cars.md | maglev and cable rows in both tables |
| levels-and-tunnels.md, terrain.md, water.md, upkeep.md | maglev's multiples; a cable's one price anywhere |
| fares.md | maglev's fare multiple beside high speed's |
| perceived-minutes.md, walking-to-stations.md | cable cars beside buses and ferries wherever boarding minutes are named |
| waiting-and-changing.md, full-trains.md | cable cars beside buses and ferries: no minutes for getting on; a cabin holds its own number |
| line-capacity.md | cabins don't wait for each other; the closest they run |
| station-upgrades.md | whether maglev and cable stations take each upgrade, read from the code |
| index.md | the two pages; `ferries` and `buses` lines stay |

A page that has no sentence on the thing for monorail either gets none for these two.

## How

- `wiki/RULES.md` and `docs/text-style.md` first. Track is never "street".
- A marker reads named constants and struct fields only. If a cable's price a km sits inside the level list, name it as a
  constant in `params.rs` and use it there: the one code change allowed, and no value changes.
- `python trainworld/tools/wiki_build.py`, then `--check`. Read the built pages once in `wiki/read/`: every figure plausible, no
  "0", no long decimals.
- Docs: read "Cable" in track-and-service.md, R115 and R116 in track-rules.md, "Cable cars" in ui-map.md, the tool's section in
  ui-building.md, the mode lists in ui-panels.md and SPEC.md's list of modes against the code. Fix what is stale ("no button draws one yet", the old price, the 1 km over water).
- T-8181 (straight cables) and T-8182 (running costs) may land after this. Bends, corner speeds and running costs are therefore
  markers only, with no sentence on how a cable bends. Whichever lands later builds `wiki/read/` again (`--check` fails until it does).
- The changelog item for cable cars is stage 4's; none here.

## Strings for Anita

None in the game. Wiki text isn't listed for her review (wiki/RULES.md).

## Budget and size

Text: `wiki_build.py --check` and the typecheck if `params.rs` changed. No screenshot, no game run. 60 minutes, Sonnet. It can
run beside anything that isn't editing the same docs.

## Done when

A player reading the wiki can find what a cable car and maglev do, cost and carry, and which mode to pick; every figure is a
marker; no doc says anything about cables that the code doesn't do.

## Production files

- `trainworld/wiki/cable-cars.md`
- `trainworld/wiki/picking-a-mode.md`
- `trainworld/wiki/index.md`
- `trainworld/wiki/train-speed.md`
- `trainworld/wiki/train-length-and-cars.md`
- `trainworld/wiki/levels-and-tunnels.md`
- `trainworld/wiki/terrain.md`
- `trainworld/wiki/water.md`
- `trainworld/wiki/upkeep.md`
- `trainworld/wiki/fares.md`
- `trainworld/wiki/perceived-minutes.md`
- `trainworld/wiki/walking-to-stations.md`
- `trainworld/wiki/waiting-and-changing.md`
- `trainworld/wiki/full-trains.md`
- `trainworld/wiki/line-capacity.md`
- `trainworld/wiki/station-upgrades.md`
- `trainworld/wiki/read/`
- `trainworld/sim/src/track/params.rs#CABLE_TRACK`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/track-rules.md`
- `trainworld/docs/ui-map.md`
- `trainworld/docs/ui-building.md`
- `trainworld/docs/ui-panels.md`
- `trainworld/SPEC.md`
