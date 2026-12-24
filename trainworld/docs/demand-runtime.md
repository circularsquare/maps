[Back to the spec](../SPEC.md) | [Demand index](demand.md)

# Demand: workers, zones and clusters (4.4)

Which packs a worker holds, bare zones, warm-up, the worker pool and clusters.

## Which packs a worker holds

**Which cities are open** (T-149). A worker holds only the city packs the game needs: the viewed
city and every city with a built station inside its footprint or within 4.5 km of it (the 3 km
walk plus a margin for edge cells and pack frames, `app/src/workers/cityReach.ts`). The reach
follows from the stations' positions alone, so an edit that moves no station (a timetable, a train
count) reuses the last one worked out, unless a zone's footprint failed to download then. The ride's
15 km does not widen it: a pack's trips run between two stations of its own pack and the work or
activity end walks, so a station only a ride from the pack carries none of its riders (T-394; the
regional market carries riders between zones). Any
other city has no subzone with a station, so all its trips walk or drive and it adds nothing to
any line's load, fare or crowding: leaving it unloaded changes no number elsewhere (checked
bit-identical, notes/T-149.md). An inactive city (T-7505, track-and-service.md 6.5) opens no pack at all, full, bare or
market, even in view or with an active city's station in reach, and its stations are left out of the network demand gets. Packs arrive in `open` messages after the
WASM starts, the viewed city's first; a solve covers the cities open when it starts, and the
client sends one only when every city its network needs is open in its solving holders (the dedicated aux worker
holds only zones on or near screen, plus zones open bare, and under `?split=0` every solving worker holds every zone). A city that
construction reaches later joins at the next solve, which the client sends at once; a city only
viewed or on screen opens bare instead (below). Opening a commute pack is cheap; the cost is each
city's everyday purposes (timings: notes/demand-measurements.md). A zone's **market pack** (T-377, `<id>.market.json`) opens in the
solving workers once the zone is reached, a built station lies within 30 km of its box (T-396's
rule, per zone), or the zone is selected (a zone selection, or a bubble selection in it); never for
viewing alone (T-801: tens of MB in every solving worker); before that no solve waits for it or covers it,
and a solve sent without a market pack open since is sent again. While a game load's network is on its way no solve
is sent (T-4199): the network in hand is the last game's, and a solve of it with the packs opened ahead ended the
load's focus pool at its final; the load's own solve covers them. The workers compose the market
from the packs they hold (`MarketPacks.market`) whenever packs open or close: since T-1204 a
composition is 15-90 ms natively for one to seven packs (the first a worker composes 0.3 s more),
and the page still sends the
market packs downloaded together in one `open` once none is still downloading, and a worker opens
the market packs waiting for it together, one composition for them all (T-889), and city packs one
at a time (T-1533, "The zone in view first" below). **Packs close when
nobody needs them** (T-301): a zone that is
neither viewed, beside the view nor reached by a station (nor a market's) closes in every
worker (bare or not) once it has been so for 60 s, or at once when more than two such zones are
open (the least recently needed first); a zone's market pack closes 60 s after the zone is in none
of those sets and no station is in its reach. A closed zone carries no rider on any line, so the shown
figures stand (a bare zone's city figures stay shown); the next solve leaves it out, and a worker
solving with it closes it when that solve ends. It reopens as it first opened (download, mostly
from the browser's cache, and opening). The bare copy of a zone that a shown solve covers closes at
once, after a load's final; on a phone, whose one solving worker holds the bare copies too, as soon as a shown round
of the load covers it, before the next round (T-4433). WASM memory never shrinks, so closing bounds a worker's peak (the freed space takes the next
pack) rather than lowering it. A recomposition (a market
pack opened or closed) frees the old composition before composing, unless a market part still
holds it, and a part composed of the same packs serves again without composing (T-1198). A
composition holds its open places' pair rules and zones, 12-25 MB for a few places, and shares the
world's corridor figures (34 MB, worked out at the worker's first composition and kept, T-1204,
[demand-market.md](demand-market.md)). A new game
opens only New York; a save with construction in several cities pays
each of their openings once, in its holders (every worker under `?split=0`). Only the cells with a budget for a purpose hold its
destination samples and their pair indices (T-395; about half of all cells x purposes have none),
and a cell holds one sample per 8 of its trips (T-397), a school or university one per 30, at most
100 (T-1874). A zone opened coarse (`DemandApi::at_level`,
T-1222, notes/T-1206.md) holds one per 64, 1 to 8 (airports, medical and attractions 1), and deals
its commute pairs under 1 trip a period in chunks; the same model at a lower sample density, each
cell's expected trips to each destination, and so its rail, on average its fine figure's (T-5984). Which zones are fine is "Levels of detail" below. A sample's
pair index is held only once a network gives its layer a pair, written in place on the next
network, and the pairs are found through a 4-byte-a-slot table sized from the last network's count
(T-398). A city's everyday layer is opened beside its commutes (`EverydayApi::beside`, T-399) and
shares their cells, zone grid, gravity and routes; its own are the zones' sums of residents and
jobs, and the station access and subzones built on those weights (not the commute weights), so
each network sets up the two layers' subzones separately (memory: notes/T-399.md).
Zone centres sit on the zone grid, so the everyday destination gravity's decay comes from one
table per purpose by grid offset (T-172), and the long loops of the opening and of `set_network`
run in functions called once per zone or per 16k samples, because a browser optimises a
WebAssembly function only between calls (a single long call stays in the baseline compiler
throughout). Startup timings: notes/T-172.md, notes/T-174.md.

## Bare zones

**Bare zones** (T-325, T-336). A zone viewed or on screen beside the view (above zoom 7.5, T-871)
that no built station reaches opens **bare**: its pack goes to the auxiliary worker alone (on a phone, the solving worker), which sets its commute and
everyday layers on an empty network and solves every period once. With no station in reach every
trip walks or drives, so these are exactly the figures any solve gives it. No solving worker opens
it and no solve is started or waited for, so a pan never re-solves. The `opened` reply carries
each period's city summary and purpose parts, from which the page builds the zone's city view as
from a solve's results. Bubbles ask the auxiliary worker (`bare`): commuters by mode, and the
everyday legs once per solving worker's periods (`cell_modes_mask_day`), added up in period order
as a solved zone's are. A bubble click asks it `bareFlows` (the commuters' far end, and per
solving worker's periods the work timing and everyday far end: `purpose_timing_mask_day`,
`selection_sparse_mask_day`) and `bareSquares` (the selection as the market's 600 m squares), which
go with `icSel` to the solving workers, holding the market, for longer trips and commutes between
zones. `checks/t325-bare-check.mjs` finds every one of these equal to the bit to the same zone
solved with no station in it.

- **At startup** (T-351) the viewed zone's pack downloads before the network's reach (the first
  network and the footprints) is known, and is sent once downloaded: bare if the reach is known by
  then and leaves the zone out, else to every worker. A new game (`?new=1`) has no station, so its
  reach is known at once: the viewed zone opens bare, the solving workers open only the market and
  solve it (under 0.1 s), and the loading card and held clock go when the bare figures arrive,
  which are final as they come (`holdDone`). The city figures and bubbles are identical to
  the bit to the full solve's; the network's own totals leave the bare zone out, as after a pan.
  A saved game's network arrives after its viewed pack has downloaded, so a save's viewed pack
  goes to every worker; waiting for the reach would cost every save that reaches its viewed zone
  more than it saves. In a game load's hold, a zone sent that way that the network, once known,
  neither reaches nor views (the last game's place, a save opened from a file) closes before the
  load's solve (`closeStrays`, T-2579), so the load's figures are the same however the page started;
  a cached result read ahead of the network leaves such a zone out of the zones it must cover (T-2588).
  The same holds for a game loaded into a running one (T-4505): the first time the load's reach is known, every zone
  open in every worker that it neither reaches nor views, every market pack it does not want and every bare copy
  beside none of those closes (`closeOldGame`), since `sweep` does not run in the hold and a solve covers every
  zone open in every worker.
- **The first station** (T-351): with no station in the game, picking the track, station or
  blueprint tool opens the bare viewed zone in every solving worker as well (`prefetchViewed`),
  with no solve started for it, so a first line's solve need not wait. Timings: notes/T-351.md.
- A station built within reach opens the pack in every worker. This needs another download unless
  the page still holds the pack. On a save load with a plan across multiple workers, the page keeps
  each header and packed .bin until the first re-deal decision so moved zones can open from those bytes.
  The solve waits for the pack and covers it from then on. Its bare figures serve until a
  shown solve covers it. A zone with no figures shown yet (reached before any bare opening of it)
  opens bare in the auxiliary worker first, from the same download and ahead of its open in every
  worker there (T-4051, `bareFirst`), so the solve covering it finds its figures and runs as any
  edit's solve, not round by round with a barrier (`newZones`: 3.5x the wait on a big game); never a
  loading save's zones, which open ahead of its network and are solved with the barrier anyway (T-4433).
  While a zone a station reaches shows figures of no solve covering it (`solvedShown`: the solve shown's, its cluster's
  final, the focus pool's), its bare copy answers for it (`isBare`). Its trips with other places come from the solving
  workers at their next break, of the last final ("The bubbles of a zone on screen" below).
  A bare copy beside an open in every worker (T-4051's, or one opened for "The first drawing" below) closes once a
  solve's figures show and the zone's bubbles have their full answer (at the next sweep or final), or as a spare zone's (60 s after its bubbles leave the map, at most 2 kept); one that fails to
  download or open is dropped alone, the zone staying open in every worker, and asked for again 10, 30, 60 s later.
  Memory and timings of a pan with bare zones: notes/demand-measurements.md.
- **Zones track crosses** (T-1047, `openCrossed`): a zone built track crosses (game/trackZones.ts)
  that no station reaches opens bare too, outside a load's card and only while no other bare
  opening is under way, one at a time, nearest the view's centre first. Nothing keeps it open: it
  closes as any spare zone does, its figures still shown (`bareKept`).
## Levels of detail

**Levels of detail** (T-1223, `workers/demandLod.ts`, design notes/T-1206.md). Each zone the solves
cover is open fine or coarse in the solving workers (the dedicated aux worker opens only zones on or near screen,
fine, closing spare ones after 60 s with at most 2 kept, and sets a newly visited zone's subzones up on demand for
`cellModes` from the recent solve networks; on a phone `auxShared` keeps worker 0 as both). The page keeps a fine set, checked when the view settles,
on a click, on an edit, when a load's card goes and every 30 s:
1. the zone in view, once in view 2 s (a pan refines nothing); on a phone or tablet (`phoneLoad`, T-4103) only a
   zone already fine: looking at a coarse zone leaves it coarse (a selection or an edit there still refines it), since
   that refine cost about 140 MB for a minute after a far jump for a few MB of detail;
2. the selected zones: a zone, a bubble selection (the zone in view), a station's zone, a trip's two ends;
3. zones edited in the last 15 minutes of wall time (stations added, removed or moved; a line's
   stops added or dropped, or its trains or cars changed: the zone in view if the line stops there);
4. other zones with bubbles on screen (`nearbyZones`);
5. every other zone reached.

Zones in 1-3 are always fine. A fine zone in none of 1-3 for 10 minutes is no longer wanted fine, whatever the
memory; past the budget the lowest fine zone goes first (5 before 4, the least recently in 1-3
first); never one made fine within 5 minutes. **Nothing is solved again only because time passed** (T-7621): a zone
open fine and no longer wanted so waits (`leaving`) and goes coarse in the next idle refresh (below), or at once, with an
ordinary solve, when the zones really open fine are over the budget. Looked at again before that, it needs no solve.
The save's list is the wanted set, waiting zones left out. The zones of the last two builds (a station placed or
a stop added; one edit's zones are one build; `builtKeep`, T-2005, T-2153) are spared both, however
long ago: they stay fine however long left alone, and go only when nothing else droppable is left
over the budget, the latest build's last of all. The save keeps them (`demandBuilt`), so a reload
spares the same zones. A coarse zone goes fine only by entering 1-3. While the player's edits
settle for the edit note (`editsSettling`, T-2180, [ui-map.md](ui-map.md) "Edit note") no check
runs and every fine zone counts as just looked at, so the held changes go at the next check after
and a zone's ten minutes left alone start from then. A zone
reached since the last check opens fine (a station was just built there); in a game load's hold, a zone
an edit reaches opens fine too, while the other zones the load reaches stay coarse (T-4191). A zone selected
before the load's solve is sent opens fine, or opens again fine if it opened coarse, so the solve covers it fine
(T-2458, `selectedInLoad`); one selected after the solve is sent is refined by the first check after the hold. The budget is the zones'
memory a solving worker may hold, by T-1197's rate (`memoryCheck.ts`) with a coarse zone at 0.7 of
a fine one: 1.5 GB on a device reporting 8 GB, less in proportion below (a phone or tablet that
reports nothing counts as 4 GB, `deviceGB`). A game's first fine set is
the save's (`demandFine` in its header, kept current by the page), else every zone that fits the
budget, the zone in view first, then the zones on screen, then the nearest. A level change is a
close and reopen: the pack downloads again (the browser's cache) and each solving worker opens it at
its new level (the aux worker keeps its copy, so the zone's cells are kept and asked of it meanwhile, T-4265), one whose solve in hand covers the zone once that solve ends; the shown figures stay
until a solve covers it at its new level (`flush` sends one as for a zone newly opened), the zone
counting as open for the loading bar meanwhile. Zones changed in one check reopen together, so one
solve covers them. Except in the idle refresh, that solve is a **local refine** (T-1609, notes/T-1609.md):
in a solve without the barrier, a cluster whose network its other populations hold solved and
whose only new populations are zones opened at another level (at most half its populations, never
a market part) solves those alone, each period through its rounds and the capacity fit, crowding on
the other populations' loads round by round as their last solve was priced on (T-1733's `trail`;
without one, as that solve left them before its capacity fit) plus their own; the others keep
their figures, so lines carry the new zone's riders beside the others' as they were, and `plan`
names only the refined zones; when every cluster solved is one, the other zones' bubbles' sums are
the last solve's, sent again. Its periods are never kept as a whole solve's (T-124): an edit that goes on to a whole solve (an
intercity one) solves the cluster whole at once; a city edit ends at its local result, and the idle refresh (below) solves the
cluster whole 2 minutes later. Every solve records which of its zones were coarse (`Solve.coarse`); the zones
shown from a coarse solve are `roughZones` (stars and goals count them as any other, T-4117: every region's
share within 0.01 points of fine on the Tokyo saves, notes/T-4086.md), and the zone in view
shown rough while fine is on its way is `refiningZone` (the status tag,
[ui-demand-views.md](ui-demand-views.md)). The demand cache's key marks each coarse zone's pack. `?lod=fine` opens
every zone fine and `?lod=coarse` every zone coarse, and neither changes them after.

**Calculate trips in less detail** (T-4117, `display.coarseDemand`, [ui-panels.md](ui-panels.md) Performance): every
zone coarse, the zone in view, the selected and the edited ones too, so none is ever refined. Per browser, on by
default on a phone or tablet (`mobileDevice`), off on a computer. Trips are calculated a third to two thirds faster
after a load or an edit on a phone's pool, about a fifth faster on a computer's four workers (notes/T-4117.md); totals move by sampling noise only (T-5984), lines up to about 7%, small stations up to about 20% (T-4086). The memory
estimate before a load (`memoryNeed`) counts the biggest zone coarse too. Changed mid-game, it takes effect at the next
check (at once, or once the edit note or a load's card is done): on, every open zone opens again coarse; off, the
fine set is made afresh as a game's first (the save's `demandFine` while this game has made none) and those zones
open again fine. Either way it is a level change as above: the figures shown stay until the solve covering it lands,
the status tag counts the zones ("Calculating trips in 5 cities", or "Calculating trips here" while the zone in view
is refined), and the figures change in one step.

## Warm-up and the worker pool

**Everyday warm-up** (T-173). Several workers opening a big everyday layer at once from the
browser's baseline code each take several times as long as one alone. So worker 0 opens a small
synthetic everyday layer first (`warm.rs`, 22,500 cells), and the client holds the other solving
workers' city packs until it is ready (`demandClient.ts` `held`). Compiled code is shared by a
page's workers, so they all open on optimised code. Timings in
notes/T-174.md and notes/demand-measurements.md.

**The pool and the bubbles' chain** (T-119). The pool is half the logical cores less one, at most
5, at least 1 workers that solve, and one more that holds no period ([architecture.md](architecture.md) 7). On a phone or
tablet (`phoneLoad`, T-4103), whose pool is one solving worker, there is no such aux worker: the solving worker opens
the bare zones too (`bareToo`) and answers the aux worker's questions between its populations, as the focus pool's
does (65-80 MB less; a bare zone's figures and every drawing of the bubbles, the first too, wait behind a population there; identical to the bit,
`t325-bare-check.mjs` with one shared worker, notes/T-4103.md). A solving worker that runs out of memory
(a failed WASM grow; `memoryShort`) halves the pool, the focus pool ends, and the same solve is sent again to the rest with
no figure changed; the smaller count is kept for the tab's session (`sessionStorage`, so the reload of "Play without
intercity trips" keeps it) and caps every later pool unless `?demandWorkers` says (T-2867, T-3072). Only the last solving
worker running out shows the out of memory notice (during a load that ran more than one, the page first saves and
opens the game again with half: T-3933, [ui-panels.md](ui-panels.md) "Loading"). **Split zones and the holding plan** (T-3373 B, `workers/demandPlan.ts` `Holding`; `?split=0` keeps the old
unsplit pool). Each zone and the regional market is assigned to one solving worker (costliest first to the least
loaded worker within each worker's room), so adding a solving worker costs only `SPLIT_EXTRA` (0.2 GB for its JS
isolate and WASM floor) instead of another full copy of every pack. Solving workers together may take `SPLIT_SHARE`
(25% of `memBudget`, 2 GB on a reported 8 GB; `SOLVING_SHARE` 17.5% under `?split=0`), and the 3.5 GB
per-worker refusal (`memoryCheck.ts`) judges the largest solving worker under the plan. When a dominant city or the
market leaves the busiest worker more than 15% over the even share and room allows, the planner copies that unit onto
another solving worker and splits its five periods by `PERIOD_COST` (`planAll`). A copy costs the unit's held bytes
plus its solve's working memory (`Holding.noteWork`: each worker's heap peak over its heap after the solve, given to the
unit of its costliest pass), so Auto's 25% stops copies of a heavily built zone while a count picked on the Cores slider
(no share) still splits it. Auto copies a zone only once a solve or the save supplies the size of a whole copy
(`Holding.capped`, `PlanUnit.unsized`). A picked count copies freely. Measured per-population pass times, opening times and copy bytes are saved in the save
header (`demandCosts`) so a reloaded save plans before packs open. Only a whole solve of the game's own network
supplies costs. Each of the five periods saves at least 1 ms. A row with a zero or untimed period loads as a guess.
Between solves, `maybeRedeal` re-deals when the busiest worker is over 25% above the even share and the new plan
shortens it by at least 8%, deferring `close` messages until a newer non-rough final is published so queries on the
shown solve still reach its old holders. A phone's 1-worker pool (`phoneLoad`) skips `Holding` so it keeps `auxShared`.
At each solve every solving worker receives the `SplitPlan` (zones in registry order with their boxes and holders, the
market's holder(s), and any per-period `solver` maps), solves only the `(population, period)` pairs assigned to it,
exchanges per-round loads (`loads`) and local-edit facts (`facts`) through the page, and sends one `result` part per
period (`addParts`). Questions go by the shown solve's plan (`demandQueries.ts` `splitRoute`): a zone's own questions
to its holder(s), the market's to its holder(s), transfers to every solving worker, and `covered` accepts a set of
answers only when they cover every requested population and period once.
The periods an edit calculates locally are dealt evenly over the workers that already hold the zone (`evenOut`), since
the plan's deal balances them against a market the edit leaves frozen. A whole calculation uses the planner's deal.

**Exact sums** (T-3373 B, `workers/exactSum.ts`, on by default with the split pool; `?split=0` returns to f32
sums unless `?exactSum=1` is set). Every cross-population sum (round loads, capacity-fit inputs, riders coming,
per-node result arrays, purpose blocks, summaries, `fareRaw`, `addParts`, and transfer pairs) rounds each term to a
whole number of power-of-two steps held in a `Float64Array` (`2^-20` of a rider for loads, boardings, transfers and
summaries; `2^-24` of a dollar for fare extras; `2^-32` for `load_of_crush`), adding exactly in any order while totals
stay under `2^53` steps and rounding once to f32. Figures are therefore identical to the bit across worker counts,
holding plans and population orders.

**Unsplit fallback and a market set apart** (`?split=0`; T-124, T-1607, `periodsOfWorker`, `marketsOfWorkers`). Under `?split=0`, every solving worker holds every zone and the market, and periods go to
workers by index (worker i of n: periods q with q mod n = i, or level by level for 2 workers: 0, 1, 2, 3, 4 to 0, 1,
0, 1, 0). With 3 workers in a barrier solve (never a rough solve), the evening's market may run on the worker holding
the evening peak alone (`marketsOfWorkers`), exchanging `loads` and `result` parts through the page (`forget_period`).
The bubbles ask for the
commuters by mode right after a round is published, when every worker is already part way into
the next round and cannot answer a question about the round before from its live state. So each
worker sends its subzone sums for a round (`sub_sums`, per city) unasked, from the moment all its
periods had that round and ahead of its last result for it; the client adds them up when the
round is published. Only the zones on screen's go (`view`; T-2596: all 82 of a big save's took each worker
about 4 s a round; T-3493: every zone's at the last round was 1.3 GB of the page's 2 GB of buffers in 10 minutes on all-China). The
others' are kept in the worker (`keepSums` `quiet`) for a question: the page asks for a zone's when it is first shown
(`cellModes`), and a zone first shown mid-solve gets it at the worker's next break, from the last final (T-7552; "The first drawing" below shows it meanwhile). The sums
are the day shown's (`sub_sums_day`, the average day by default, T-1904, notes/T-1904.md), and for the
zone in view and the nearby zones (`view`, sent by the page whenever they or the day shown change)
the weekday's too. The page keeps them until the next solve is sent. The commuters by mode per cell (`cell_modes`) read only those sums and the
network's subzones, so the worker with no periods answers them whatever round the others are in.
Stations, selections, transfers, trips and longer-trip queries read a period's state, so a worker
answers them only at a round all its periods hold; a selection's far end spread (`flows`) reads
the sums it is handed and the matching layout at any round. A worker answers one question at a time, so a
bubble selection's longer trips (`icSel`, seconds at most) are asked only once its far end's `flows`
is posted (at most 1 s later while a solve runs), and not at all once the selection is gone (T-2746). While the running solve's estimates are
shown (startup, a zone just opened), a cached result of the same network is, or nothing is shown
yet, the client asks about the round after the published one (round 0 before any), marked `wait`:
a worker short of that round keeps the question and answers it the moment it reaches the round,
just before that round's last result, so the client holds every answer when it publishes the
round. Such a solve is sent with `barrier`: a worker starts a crowding round only on `go`, which
the client sends to every solving worker as it publishes the round before, so a worker with fewer
periods (the default pool splits five periods 2, 2, 1) waits at the boundary holding its round
instead of running ahead past the round asked about (rounds counted per group of clusters, T-402:
"Clusters" below). That costs the final about 0.7 s and changes
no figure; solves after an edit run without it. A click then waits at most one stage, and its
figures are at most one crowding round ahead of the bubbles; the answer for the next round is
asked for at once, so each publish finds its answer waiting, and the final replaces it as always.
A worker already past the round asked about answers nothing and the question goes to the newer
round. After an edit most questions about a zone being solved wait for its final (the workers hold a
network the map does not show yet); others are answered at once ("Clusters" below). T-327, notes/T-327.md.
The bubbles of a zone on screen at that final don't change meanwhile (T-4265, notes/T-4265.md). Asked for again, or for a zone
first shown, they come from the solving workers, which answer at their next break from the last final each keeps (T-7552,
`KEPT_SELECTION`): the sums, the trips by one purpose, and the trips with other places (`regLegs`, `airLegs`, the airports'
across the zone line included). The aux worker maps the sums onto cells while the zone's network has the subzones of
that final (every network it was set on since its layout last changed, `demandLayoutSpan.ts`, Rust
`layout_kept`; a span stretches over skipped versions only from the network of its newest, so a zone the aux worker
set up for an older version, T-5382, is set up again). The trips with other places are asked of the one solve whose market is on screen (`marketVersion`, else the
view's), since an edit's local result and the focus pool solve no market. A worker answers them from every market part of that
solve or not at all, never from some parts or from two solves. A zone's legs are whole or there are none: when the workers can't
give these trips, a zone on screen keeps its last bubbles, and one first shown its first drawing, until they can. That is so after an
edit that opens another market pack (T-4640 frees the old parts), while some of a solve's market clusters are final and others not,
and over a kept result. Only the focus pool's estimates during a load go without them, until the final. Networks on screen are not dropped from
the workers however many newer ones follow (`onScreen`, `pruneVersions`). After a kept result, a worker restart or a refused
solve there is no last final, and the train share waits for the next.
For a bubble selection (T-6924, T-6925), each population keeps its last final's selection figures until its next final.
At a pass's yield the worker answers from them when both the commute and any everyday layer match the final on
screen. An untouched city can still answer directly from its own final during another city's local edit in
the same cluster. This covers the local far end and purposes (`flowRail`, `purposes`, `flows`). Longer trips (`icSel`)
use each market part's rail figures and pair tables for that final. Airport squares come from the matching everyday
layer, on the zone's holder (`bareSquares`) for a split solve. A missing part or zone causes a retry. Split solves use
the shown version's holders and require coverage of all periods as for a live answer.
A station's riders and a zone's trips by length still wait.

## The first drawing

T-7552, `game/cityBubbles.ts`, Anita 2026-12-23. The first drawing of a city's bubbles never waits
for a solving worker, whatever the workers do and whatever it costs in memory. The full answer (`cellModes`: train share,
trips with other places) is asked for at once, and again (after 1 s, doubling to 8 s) while it comes back empty. When it is
not in after 1 s and the map shows no bubbles of the city, `firstModes` asks the aux worker alone for the city's trips with
no train in them, from its bare copy, opened for this beside the zone's other opens if it must be (`bubbleCopy`): the
city in view's at once, then those of the cities beside it one at a time; one that can't be had holds up no other, and one
no longer wanted when its download arrives is not opened. The full
answer replaces that drawing. Where the newest network reaches the city, or its reach isn't known yet, the train share is
unknown, not 0 (`CellModes.noShare`): those bubbles are gray under every color scheme, their hover says "Transit share still
calculating" in the mode bar's place, and a selection's totals stay empty. A first drawing (`CellModes.first`) is never
cached or kept for a return, and never replaces full bubbles. It waits only for the pack's download and the aux worker's
own queue; under a game load's card there is none, until a kept result shows. `cityBubbles.test.ts` holds the rule: its
solving workers never answer. The recorder's `dm-tag` entries say how far the bubbles in view are drawn (`demandTrace.ts`).

## Clusters

**Clusters** (T-326, `workers/demandClusters.ts`). Each worker splits the network into clusters
that share no rider and solves each on its own sub-network: the cluster's stations (in snapshot
order) and its lines, with their own route nodes, mapped back to the whole network's in every
result and answer. A cluster is joined up from populations, stations and lines: a line joins its
stations; a station complex joins its stations; stations within 1 km join (merged platforms are
100 m, walking transfers 300 m); a city joins every station within 30 km of its cells' bounding box
(the 3 km walk and the 15 km ride from a home group's centre); the regional market, when open,
joins each of its own 6 km zones to every station within 30 km of the box of that zone's sites
(its rides reach about 17 km; `MARKET_REACH_M`, `IntercityApi.zone_boxes`), one node per zone, so
every station in a zone's access lists is in that zone's cluster, and two networks meet through
the market only where one 6 km zone reaches both (T-409). Clusters are
worked out afresh for every network, so a station or a population that reaches two of them merges
them. Each cluster the market reaches holds a part of the market of its own (`IntercityApi.beside`,
sharing the composition's sites and zones, kept by the cluster's market zones' world ids; a part
keeps the composition it was made from while its key lasts, so a pack opened elsewhere re-solves
nothing), set on the cluster's network alone: its pairs are those between zones its own stations serve, and a pair whose ends lie
in two clusters is in neither, its trips fixed in the pack's totals like any other pair with no
rail path. The market's figures are its parts' added up: rail from each, the trips, pairs and
corridor trips (which need no network) once, from the composition of every open pack, which is what a reload
composes every part from: a part of it if one holds it, else the composed market itself, answering as on no
network (`bare_summary`, T-4192). A part of an older composition carries no rail to the places opened since. The corridors (place pairs with longer trips or
commutes) are a table no network or period changes: each pair's places, its longer trips and
commute legs a day, and its shares by plane and by car. Nobody holds it whole (T-2136: 8.5M rows on
the New York save, 118 MB on the page and as much again to make in a worker, growing with the square
of the places). The page has each market's book (game/demand.ts `CorridorBook`: the row count, a
key over every row, each place's longer trips, commute legs and longer trips by plane with every
other place, and each place's own row's longer trips and commute legs, which a zone's Trips within
reads (T-3509, `withinOf`), `IntercityApi.table_summary`), sent once by the worker holding period 0's market (after
`corridorsAgain`, any worker's next result sends it again); a view that needs one place's or a few
places' rows (the zone inspector, the city view's selected zone, the trip graph's far end, the trip
panel's pair, the selection's own modes, achievements) asks every solving worker (`rows`, game/demand.ts
`rowsOf`), takes the first answer, made from the composition's own figures (`place_rows`), and keeps
the last 48 asked; the zone in view's and up to 16 built zones' are asked as a market's book comes,
since a worker solving answers only at its next break (up to 2.5 s on the New York save). Each period's result carries the key, the period's factors of the trips and legs
and the rows with rail, each with its two places and share by plane. A kind of day's corridors are
the book times the day's scales plus its rows with rail, so no publish or view walks every zone pair
(T-789, T-1008). A cached result brings the rows the page held when it was written (the zone in
view's first, up to 16 places); any other place's wait, as a loading zone's figures do, until a worker
sends the market's book (`rowsCanCome`). Rows asked when a worker is replaced, grown or shrunk end empty at once (the ask may be lost), and are asked again when a replaced worker's first result comes. A market zone no station reaches is in no cluster;
with none reached the market is a cluster of its own with no lines, solved once and kept. Lines and
stations no population reaches are in no cluster and carry nobody. Under the split pool, the page sends every open zone's
box with the plan and relays the market holder's zone boxes at solve start so every worker splits
clusters identically without holding every pack.
Every population of a cluster crowds on the cluster's own loads, which are the whole network's
there, since no other population puts a rider on its lines; so the figures are the same as one
solve of everything. A worker keeps what each population last solved, and a cluster whose
sub-network, populations and rounds are unchanged since keeps its result untouched: after an edit
only the clusters it touched are solved, and the others' figures are read from their populations
as they stand. A cluster whose lines moved only by noise keeps its result too (T-1862): the
same `shape` (the cluster's stations, complexes, upgrades, passages, bus stretches, fare multipliers,
stops, cars and hop km, its cities, market key, rounds, fares and frame), the same population
objects each holding this worker's periods from a whole solve (none from a local refine), every run
time within 0.5 s and trains an hour within 0.2% of the network the cluster was last solved on (not
the network before, so drift cannot add up), and its span exactly that network's. The settle moves
lines no edit touched by about that much (T-1850); one train more on a line is past 0.2%. Such a
cluster is re-keyed to the new network unsolved (`held`, `heldQ` and its capacity-fit ratios under
the new `sig`); one last solved with its market apart (T-1607) is re-keyed and then kept apart as
below. Every worker splits
the same way from the same inputs.

## Each population on its reach

**Each population on its reach** (T-756, `reachView` in `workers/demandClusters.ts`). Within a
cluster a city's commutes and everyday layer are set on their own network: the stations within
30 km of the city's cells' box (`CITY_REACH_M`, the test that joins it to the cluster: past the
15 km ride from a home group's centre up to 9 km off its cell, and the work and activity ends walk),
and each of the cluster's lines with a stop among them from the stop before its first such stop to
the stop after its last, every stop between kept (a line that leaves the reach and comes back needs
no change of trains). The stops outside are those pads alone, where none of the city's riders
board. The regional market's part solves on the whole cluster, since its longer trips ride across
it. Every round each population is given the cluster's loads, all populations' summed on the whole
network's route nodes, on its own route nodes; at a pad its boardings are the riders already
aboard (the line's load leaving the pad), since the left-behind model runs each train from its
run's first stop. So a city's search, tables and passes grow with its own reach, not the cluster's.
Each population's crowding rounds stop when its own loads settle (T-434).

**The market's pass by a window of zones** (T-1545, `IntercityApi::pass_window`). A zone pair's
logsum reads the route costs from its home stations to its destination zone's stations, and fills
those stations' columns of trips (a commute's or outing's trip home fills its home stations'). So
the pass goes through the destination zones in the order of their centres' x. A station's route
costs, the same with the planned first wait (T-1430) and its fare km (T-1286) are held from the
first zone that reads them to the last; its columns of trips (longer trips, their lean, commutes,
each everyday purpose) from the first zone that touches it to the last, when they are assigned
along its strategy and dropped. The strategy, searched at the first read, is kept to then within
192 MB (`WINDOW_STRATEGY_BYTES`, T-782, the stations assigned soonest first), else searched again. No
station x station table is held: on all of Japan (9,253 stations) at most 197 stations' route costs
and 1,954 stations' trips at once, the trips home of commutes making the long spans. A station's
loads are its column's, added in the window's order (rounding apart, the figures of one table of
every pair). On a small
cluster the strategies and route costs come from the table the cities share (`with_skims`,
T-119). When every destination's strategy would pass 256 MB (`MARKET_STRATEGY_BYTES`) and no
population on the worker has searched the period's graph (T-761), each destination is searched as
the window first needs it (`pass_searched`), the cities' cached tables dropped first
(the market solves last in its cluster). The longer trips' zone pairs are dealt in chunks
([regional.md](regional.md) 5.1, T-780), so the logsums and the far-zone table shrink with the
pairs; the far-zone table a station click reads (`station_flows`) holds only the entries a station's
zones can fill (`StPattern`, a tenth of all on Japan), and the zone pairs are counted before their
table is made, so it is never grown by doubling. While a pass runs, the table's start half (trips
starting at a station, by destination zone) is filled one zone's column at a time, in a second array
after the table (`StPattern::zoff`, `zst`, `zrow`, `zix`: each column's start stations and each start
entry's place in its column, made with the pattern once per network, 36 MB on Japan, plus 24 MB for
the second copy during a pass), and copied back to row order when the pass ends; every entry gets the same adds in the
same order, so the table is the same to the bit, and a zone's longer trips and commutes add into one
short column instead of a row per start station (T-2653). The commutes' and outings' trips home look
a station's entry up once a pair.

## Solving clusters

Within a cluster that is solved, a period whose own inputs are unchanged keeps its result too
(T-124). Periods share no rider and each reads only its own demand level's run times and trains an
hour (the trips home in a period go back by that period's own station pairs; the day's money, the
purposes and the weekend are worked out from the five periods' results afterwards), so a change to
one level's trains leaves the other levels' periods exactly as a fresh solve would give them. The
populations decide it themselves (`set_network`, `Service::same_periods`): with stations, lines, stops,
cars and complexes unchanged they keep station access and subzones, and every period whose level's
run times and trains an hour are unchanged; `set_fares` with the same fare keeps them as well. The
worker keeps a period only when every population of the cluster kept it and each holds it from a whole
solve of the cluster's period with the same inputs (`psig`, per period like `sig`), since the crowding
is the cluster's; the other periods are solved from free flow. A train-count change at one level
re-solves that level's periods (three at high, one at medium or low), a new station or a fare change all five.

**Figures with a hole never replace finished ones, and are never cached** (T-7606, notes/T-7606.md). A worker reading out a period says so
when a population it counts holds no solve of it (`holeIn`: those riders would read as 0) or a total is not a number. The
market's period another worker solves is no hole, nor is a city that was solved and has no trips. The page also refuses a
complete set of periods in which a zone is in some and missing from others; one missing from all five is shown and
counted on twstats. A refused network is asked for again once with nothing kept (`fresh`: every cluster, every period).
If that has a hole too, the last finished figures stay, "calculating trips" ends and a waiting edit goes; the page counts
that solve as over, and lets its workers run to its end (`go`) so nothing waits for their job. On a first load, with
none of this game's to keep, the solve goes on and shows what it has: whatever is missing or not a number counts and
pays as 0 (`holeAsZero`), until a later solve. A hole in a rough solve waits for the whole solve that follows, one in a
side pool ends the pool. Each solve with a hole sends twstats one line (`figuresHole`). A cached result with a total
that is not a number is a miss.

After an edit (a solve without the round barrier) the clusters to solve go one after another, the
zone in view's first (T-393), then the city view's zone's (T-2453), each to its last round. The zone in view's goes
period after period (T-2624; periods
share no rider, so the figures are the same): when no local result of the solve was shown (none solved, or a solve
restarted by T-3925), each period runs through two crowding rounds first (`EARLY_ROUND = 2`, T-2879) and sends that
early result as each period lands (`cluster.step`), then refines through round 3 and the capacity fit to the final
(bit-identical to running all rounds at once). Where no local
result of the solve was shown, the page shows them as the local
result's steps (below), a line priced at other fares than shown (a fare edit) keeping its shown figures until the final (T-3303). A
zone of that cluster no shown solve covers (reached since, its bare copy's figures with no rail: `solvedShown`) takes
the preview in its own view, then each step's periods over the preview's others (`fillNewZones`, T-4614; never final,
so a star waits). These views are marked as estimates, so the zone still needs figures of its own and the focus pool
takes it when it comes into view. Its bubbles stay those of its bare copy until the focus pool shows figures for it
or a final covers it. Each cluster but the last is sent as soon as it is
done, as one result per period with that cluster's figures alone (`result.cluster`), and the page
puts its lines, their stations, its zones' views and, if the market is in it, the regional market's
into the shown result at once. The network-wide totals wait for the solve's final: once every
cluster is done, the solve's result for every round is the final figures, read once (after an
edit only the final is shown, and new lines take round 0's, T-324). A cluster's network
is set up only when its turn comes, so until then it still holds the shown result's. A worker keeps
the clusters of its last six networks, and answers a question about any of them at once while the
asked zone's cluster holds that network solved to its last round, whatever it is solving
meanwhile: a click in a zone whose cluster is kept, or already published, needs no wait. Questions
about a published cluster's zones go to its solve. The top bar's faded split and "before your
last change" speak only for a zone still being solved (`plan`, `demandSolving`); the status tag shows
while any solve runs, its step (`demandStep`) the local solve then the whole one after an edit, the
rounds with the barrier (T-1790, docs/ui-panels.md "Status").
**The local solve after an edit** (T-1733, notes/T-1733.md): before those
whole solves, each cluster the edit touched is solved locally first when its market part and its
untouched cities still hold what they last solved: only the city populations whose view changed (a
station or stop of theirs added, removed or moved, their lines' trains changed; run times within 1%,
trains an hour within 5% and a stop's service span (the share of riders with a train due) within 0.06,
one train a day more or less, count as unchanged, and so do the trains, run times, span and gaps of a line that only
crosses the view, 3 stops or fewer in it and running on past it, T-1764), through their rounds and the capacity fit. A
period every population of the cluster holds from its last solve on the same inputs (setUp's test, T-124, or held
from a local solve, T-2188), and that has the same inputs in every touched one's own view as when it was last set up (`setOn`,
T-7598: a zone an edit did not count for is marked up to date without a set-up, and its next set-up drops the periods
that moved in its view; one moved elsewhere in the cluster stays kept), is not solved locally: it
keeps its figures and its `trail`, and the whole solve after
keeps it too when it was a whole solve's, so a train change at one level costs that level's periods twice at most, not all five
(T-3512). For an intercity edit (below, T-2188), a worker whose touched populations took 35% or more of its changed
periods' passes in the cluster's last whole solve (`passMs`, `LOCAL_SHARE_MAX`) skips the local solve and goes straight
to the whole one: a one-city game's city is most of its cluster, and the local solve then only put the final later; a
city edit keeps its local solve, which is its final. The page then sends `whole` at once, and
a worker still solving locally stops at its next pass, since its local result can no longer be shown
(dev `?localShare=a,b` sets each solving worker's share, to make two disagree). A population opened
again at another level has no timed passes until its next whole solve, so the edit after a re-level
keeps its local solve. Each
round crowds on the others' loads as that round of their last solve was priced on (kept per
population, period and round, `trail`; a shared period's market loads per round as the other worker
sent them), plus their own, so with nothing changed it repeats the whole solve; the market's are
read through its old route nodes, carried to the new network's by line and station ids
(`solve.ids`). Each is sent as a cluster result marked `local`, its cities the touched zones, after
those zones' subzone sums (marked `local`, kept apart on the page until the whole solve's of the same
round are all in, T-2532), so their bubbles follow the figures: the page
puts its lines (not one shown at other fares, T-3303), their stations and those zones' views in (never the market's own figures) and
clears the lines' pending label ("calculating...", ui-inspectors.md). **Period by period** (T-2624, notes/T-2624.md): each period runs through two crowding rounds first (`EARLY_ROUND = 2`, T-2879) and sends that
early result as each period finishes (the page shows it without clearing the pending label or settling `cityVersion`),
then refines through round 3, the market window and the capacity fit to the final. Each period's result goes as its period is solved, the periods whose trains an hour changed
on one of the cluster's lines first (an edit's trains can change nothing at a level, a line at its most trains an
hour) and the others together with the last, else in period order, the morning peak first (the order changes no
figure); the last goes after the zones' sums as above. While every solving worker solves locally and `whole` has not gone, the page shows each step before
the last (`localStep`, workers/demandSteps.ts): the cluster's lines take the solved periods' figures; an unsolved
period keeps the figures shown before the first step, except on a line the edit changed (its stops, trains or
cars), where it gets the change of its level's solved periods in proportion, gaining at most as many riders an hour as
they did (T-7419); riders a day and boardings by stop are
summed from the periods and the lines' stations move by their change. Zones, purposes, bubbles and the pending
label wait for the last step, which is the local result above to the bit. A worker then waits for the page's `whole`, sent 8 s after the
local results are shown, or at once when a worker solves nothing locally, so an edit following
within that time is solved locally too; the whole solves follow as above and replace everything.
**A city edit ends at its local result** (T-2188, notes/T-2188.md): an edit is an
intercity one when, against the network the market part last solved on, it changes what the market's trips pay (the
fares, a line's own multiple or distance fare, a station's fare zone), switches a line on or off at some level, adds or
drops a stop on a run of 20 minutes or more, or moves a line's run time end to end by 3 minutes or more in some period (`RUN_SHIFT_MIN`; a train-count edit's dwell
and shared-track changes stay under it); any other edit is a city edit. One that touches no population past the views' tolerance (more trains on a line at its most trains
an hour) ends at once with nothing solved. A worker whose edited clusters are all a city edit's says so in its
`plan` (`final`), and its local solve opens no window (below: the market stays frozen). Once every solving worker has
said so, the page sends `endLocal` instead of `whole`: each edited cluster keeps its local result as solved on the new
network (every population's periods solved locally marked `LOCAL`, the market read through the route nodes it last
solved on), the solve's final goes at once, and the zones it did not touch keep their bubbles' sums. A worker that
solves nothing locally makes it `whole` as before. So a city edit's "calculating trips" ends with its local result. The lie: until a whole solve, the zones
the edit did not touch and the market keep the loads they last solved, so they do not react to the edit's crowding,
and the market keeps its routes. A later local solve takes a period held from a local solve as it is when its inputs
are unchanged (`keptOf`); the whole solve's period keeping (T-124) never does.
**The idle refresh** (T-2188) is owed when a solve ends with a local result shown (a city edit's or a T-1609 refine's) or
with zones waiting to go coarse ("Levels of detail"). It waits 2 minutes (`REFRESH_IDLE_MS`) after the last edit or
that solve's end, whichever came later. Showing a cached local result at load also starts that wait. With nothing
waiting to be solved and the game running (or "Recalculate trips while paused" on), the waiting zones open again coarse, and once they
have, the page solves the same network again (`refresh`): each cluster holding a
period from a local solve or a zone gone coarse is solved whole in those periods, never locally. It is quiet: no status, no
clock cap, its figures replacing the shown ones when it lands. An edit during it goes as during an edit's whole solve
(T-3925 below: under 40% done it stops it, and its own solve is then whole, with no local stage; past that it waits
for the refresh, which then shows as a whole solve does).
**Stations on no line** (T-2410) are left out of the network demand solves
(`serviceFromSnapshot`; passages with an end among them too), so building stations ahead of their
line changes no key and starts no solve; their positions still reach zones, whose packs open ahead
of the line. The line then comes as one edit against the last solve, solved locally like any other.
**The market's pairs in a window** (T-1735, notes/T-1735.md): when the
edit's longest changed run (between a line's first and last changed stops: a stop added or dropped,
or a hop's run time past 1%, trains an hour not counted; the edit diffed against the network the
market part last solved on) is at least 20 minutes, the local solve also re-solves
the market's pairs with an end in a window of zones, in a population of their own beside the
frozen market (`IntercityApi.set_window`): the zones with a changed station in an access list, then
the zones whose nearest station is within that run's minutes by rail at free flow (at most 180),
ranked by demand per new station decayed by distance (`(pop + 2 * jobs) / ((d + 20)^2 * new_stations)`,
T-1760), while the window's stations stay within 9% of those the market searches or 800, whichever is
more (zones whose stations are already in the window are included free). A line whose trains at some
level go to or from none (switched on or off)
opens the window too, its stations counted as changed, with no reach past the zones that have one of
them in an access list unless a 20-minute run also changed (T-3600, notes/T-3600.md). Each pair is
searched towards its end in the window alone: a pair starting there and ending outside is priced on
the route costs the other way, a leg ending outside (a trip home, or the trip out of a pair kept
under its home) is assigned as the leg the other way turned around onto the same lines (with longer
trips boarding at planned waits in both directions, T-1760). It is solved
against the rest of the network (the touched cities' last round plus the frozen non-window market,
less the window's old loads from `window_loads`) over up to 2 crowding rounds (skipping when uncrowded),
then held to the trains' room with them; the result's loads are the frozen market's less those old
loads plus the window's, each purpose to its own. Whatever is counted on the market's riders (fare extra, base
extra, load of crush, lean) keeps the share of them the window leaves at each route node, and riders it adds
bring none until the whole solve (`applyWindow`, workers/marketWindow.ts). A shorter edit (a city line, a train count) leaves the whole
market frozen, and so does a city edit (above), whose result is final. The
window's pairs are taken from the market part's own tables when the new network serves the same
zones and joins them by track the same way (`set_network_ll_beside`, T-2878), else dealt from
nothing. **After a market recompose** (T-4640, notes/T-4640.md): when an edit opens new market
packs so the market is composed again, `assignParts` keeps any solved old-composition part whose
6 km zone gids match a newly assigned cluster key 1-to-1 in `spareParts` through the local stage
(freeing it before the whole solve begins, or on `dropMarkets` / a border-table change, while keeping it
across a superseded local stage). The local solve freezes that old part (`c.part` swapped
temporarily) while running the T-1735 window on the new composition, translating window zone
indices between compositions through each 6 km zone's global id (`zone_boxes`) and mapping station
masks through `stLocal` (`marketSt` for the old part). It never ends at the local stage (`ends` is
false), so the whole solve on the new composition always follows.
**An edit's solve runs to its end** (T-1734, notes/T-1734.md): from when the
page sends a solve without the barrier until its final is shown, a newer network (an edit, a zone
opened or at another level) is held on the page, not sent, and goes the moment that final shows,
solved locally on top of it. The one gap is those 8 s before `whole`: a network that arrives in them
goes at once. One held since before them (an edit made during the local solve) goes at the local
result too while the first edit since a whole solve last started was sent at most 60 s before
(`LOCAL_CHAIN_MS`, T-3616, notes/T-3616.md), and waits for the final after
that, so edits coming faster than a slow local solve (all of Japan's, about 2 minutes) never keep a
whole solve from starting. For the first 10 s of the local solve (`HOLD_QUIET_MS`) a network held
behind it is taken to go at its local result: no zone is refined aside, no edit is solved aside (T-4220) and the time
left counts no second solve; after that both as for any hold. A worker replaced meanwhile still re-solves at
once. **A newer edit stops a whole solve under 40% done** (T-3925, notes/T-3925.md): once an edit's whole solve has started (`whole` sent, or no worker has a local stage), a network that differs
from its own (an edit; not a zone opened or at another level) is sent at once, cutting it short, while under 40% of
it has run (time since sent against that plus the time left by its units, `unitsLeft`; while that can't be told, it
waits) and the edits solved one after another without a final (`restartFrom`) began less than that solve's length
ago. So building steadily a final still lands within about two solves of the first edit. Past 40% the held edit's
local result on top of that final shows its lines sooner than a restarted solve would: the workers stop between
population passes, as for any newer network, and the cut solve has already put the edited cluster on its network,
so the restarted solve has no local stage and its lines and zones wait for its final (worked out aside meanwhile,
T-4220, below). Its figures equal one solve of the newer network to the bit (`checks/t3925-restart-solve.mjs`).
The status tag's bar starts from 0 with each restarted solve (`solveRestarted`). So building steadily, a whole solve lands about every local solve plus whole
solve (a line a minute on 2 workers: all of China every 60-90 s, all of Japan every 19-26 minutes), and an edit made
during one past that point shows its figures when it has landed and the local solve on top is done (worked out
sooner aside, T-4220, below). A solve with the barrier (a load, a zone just opened) is still cut short by any newer
network.
**An edit solved aside** (T-4220, notes/T-4220.md). A whole solve without the barrier first
sends what each solving worker holds of the figures on screen (`shown`, each worker its own periods; the page keeps it
in `ShownStore`, merged by population and period with one copy of each view, until a final). With several solving
workers a local stage first copies its touched populations, and sends that copy in their place when `whole` came as the
plans did, or came before that cluster's local result was shown (one worker solves nothing locally, so no local result shows); the copies are dropped once that is decided, and a snapshot of one worker's every period is not merged for sharing. An edit made during it, held behind it (`firm`,
not one taken to go at its local result) or its own network when it shows no local result (after a T-3925 cut, an edit
solved whole at once, or a worker with no local stage sending all to the whole solve), is solved in a pool of its own
(`apool`, one worker however many solve in the main pool, up to `ASIDE_MAX_ZONES` 5 zones): its touched zones, every
period they need, against stand-ins of the rest made from that snapshot, the main pool's solves untouched.
It starts `ASIDE_QUIET_MS` (1 s) after the last edit, once the running solve's snapshot is in from every solving worker
and its time left is known; one at a time, for the newest network, so edits arriving together, or during one, share the
next. Refused, the wait staying as before: a small or
address-limited device, the split pool (default; active under `?split=0`), fares changed since the figures on screen, an intercity edit, more than 5 zones
fresh, a fresh zone held at another level now, an edit that joins or splits clusters, memory (the pool's worker, the
snapshot and the fresh zones' `zoneGB` past 95% of the budget, as `memShort` counts), and an expected time (the
snapshot's pass times of the periods it solves, plus opening its zones) not under 0.7 (`ASIDE_GAIN`) of the main
pool's to the edit's lines (the solve's time left, and for a held edit its local stage after). The pool stays across
edits while a whole solve runs and it holds a zone; a final shown, or a side job ending, with no whole solve running
ends it, as do a game load, the main pool showing a final of the side job in hand's network or a newer one (with none in
hand, the last one's: its figures could no longer be shown, so a hung or slow side job ends there too), and T-2605's
refine wanted while no side job is in hand or about to be decided. It answers no question. After the pool fails, none
starts until the next whole solve's snapshot; after `ASIDE_FAILS` (2) failures, none until another game.
**Its figures** go on screen at its end over the main pool's, which the page keeps apart (`mainDays`: every publish
of the main pool merges there and goes under them): in each of its clusters the lines a fresh zone's population sees
(its `reachView`) and any the figures on screen have none for on their stops, trains and cars, with their stations
and purpose entries, and the fresh zones' own views; lines its network removed go. The totals, the market's figures,
the other zones and lines, the bubbles, questions (a station's panel, the trip planner: still the main pool's) and
"Calculating trips" stay as they are; its lines read as worked out. Not shown when a newer network came meanwhile (an
undo or another edit: the next side job covers it), another game came, or the main pool has already shown a final of
its network or a newer one in that cluster. They stay over the main pool's results of older networks (the running
solve's final included) and go, cluster by cluster, once the main pool shows a final of their network or a newer one
there; a later side job's replace them whole, and a newer network's plan that finds one of their fresh zones as on
screen (the edit there undone) takes that cluster's away at once. Once a newer network's side job is decided and shows
nothing (refused, failed, or not shown with that network still the newest), they all go: they may be of an edit since
undone or changed again, and nothing else would replace them before the main pool's result (T-4307). They go too when
the kinds of day made change (a superholiday near or gone). Money, the boarding account's riders and points use
the main pool's figures (`mainDemandByDay`). Achievements, stars and goals use the current network's whole final
before any zone overlays (`settledDemand`). So while a side job's figures
show, a line's riders are the side job's, and its income and the score the main pool's.
With the barrier
(startup, a zone just opened) the clusters to solve go in two groups when there are two or more and
the first ranked zone's is one of them (T-402; the zone in view's, else the city view's, "The zone
in view first" below; the city view's first while the focus pool solves the zone in view, T-2459): that cluster alone first, through every round, each
round sent as its own cluster result and shown where the solve's estimates are (a view of the
cluster alone when nothing else is shown, else only its final, put in as after an edit); then the
other clusters together, round by round, whose results are the solve's, with the first group's
figures read from its populations. Each group counts its own rounds: `go` names the group
(`plan.ahead` tells the page which cluster is first), and a worker tells which group a question
means by its zone, so a question about a zone in the second group waits for that group's round
and one about the first group's zone after its final is answered at once. Otherwise all clusters
step through the rounds together. The worker adds
cities up in the registry's order, never the order their packs opened in, so a network's figures
are the same to the bit however it was loaded. T-392, T-393, notes/T-326.md.

## The zone in view first

**The zone in view first** (T-1533, notes/T-1533.md). Every queue the zone in view passes through
takes it first. Its pack downloads at high fetch priority, ahead of the markets and the other zones
(`ensure`, `stationsAhead`); each worker opens it ahead of the packs waiting (`open.first`, and a
`first` message moves it up when the view reaches a zone whose pack is already queued); a worker
opens city packs one at a time and market packs together after them, and the page sends a game's
market packs only once its city packs are in, since composing China's 370 holds a worker for a
minute; the aux worker opens one pack at a time, so the bubbles' questions are answered in
between. While a whole solve waits for packs still downloading or opening, the zone in view, once
open in every worker and with no figures yet, is solved alone with no market (`solve.only`, a
**rough solve**): it starts ahead of the opens waiting, which wait for its
free-flow round, and its rounds show as estimates (never final: the card, the held clock and the
cache wait for the whole solve, whose figures replace them): over the whole view while nothing final
is shown, and over a final result in that zone's own view alone, no line's figures (T-2793: its riders
per line are that one zone's, so a long line would read near zero). Behind the loading card the main
workers skip this estimate unless a cached result is showing. An estimate can fill a gap in that
result and let the card close sooner. After
an edit the zone in view's cluster sends its free-flow round as soon as it has it, which gives new
lines their first figures (T-324) without waiting for its last round, over a rough solve's or an older preview's (T-4614); only when a line is new or has other stops
than the shown figures' solve gave it (T-2624, `noPreview`).
**The city view's zone next** (T-2453, notes/T-2453.md). A zone selected in
the city view, when it is not the zone in view, comes second in each of those queues: its pack
downloads and opens right after the zone in view's (`firstZones`; a `first` message when it is
selected with its pack already queued), and a solve names it in `next`, so the worker orders the
clusters to solve the zone in view's, then its, then the rest, and with the barrier solves its
cluster alone first when the zone in view's needs no solving. **Its cluster goes ahead of the zone
in view's** (T-2459, `focused`) when a solve with the barrier is sent while
the focus pool (below) has the zone in view in hand, solving or shown: the zone in view's figures come
from the focus pool to its last round meanwhile, so a selected zone in another cluster (an island, a
country beside a big one) shows from its own cluster's rounds instead of waiting for all the rest. The
loading card and the held clock in this case wait for the focus pool's last round of the zone in view
(or the solve's `HOLD_ROUND` = 2, if sooner), as they go at the zone in view's cluster's `HOLD_ROUND` (two crowding rounds, T-2879) otherwise (T-421), while round 3 refines to the final in the background.
While a load's other figures are
shown (the focus pool's, the game before's), each round of a cluster solved ahead that has it
gives it that round's figures (`selectedRound`), and the zone in view the same when no focus pool
shows it (a small device, a focus pool that stopped; T-2476); the
cluster's lines and other zones still wait for its final. Its trips by length (the city view's graph, `tripLengths`) are asked where the views'
questions go (`target`): while a solve with the barrier steps through the rounds, of the round after
the one shown for a zone with no settled figures, whatever version the view is of; of the focus pool
for a zone shown from it. A worker past a round answers nothing of it, so the page asks for the city
view's zone at each round's start (`lengthsAhead`; a focus solve of that zone, of its round 0 as it is
sent, T-2476) and hands the graph the round shown's answer when it opens on it, with the next round's
asked at once (a question that waits for a round is kept by its solve and round, whatever view is shown
meanwhile); a round put in without the shown version or round
changing bumps `demandAskTurn`, and the graph and the top bar's hover ask again. A zone selected while
a solve runs reorders the opens at once, but the solve itself only from the next one.
**The focus pool** (T-6594, `workers/demandFocus.ts`, `?perfOff=focus` disables it). The zone in
view gets a pool on demand (except on a phone, tablet or
device of 4 GB or less, `smallDevice`, where its workers would be a few hundred MB more in a tab of about
2 GB, T-2122):
one solving worker (`FOCUS_WORKERS`, `?focusWorkers=n` for more, never more than the main pool's),
holding every period, and no aux worker of its own. The
questions an aux worker answers go to its first solving worker, between its populations. It opens the zone in view's
pack. Before the network arrives and while the loading card is up, only a zone with cached figures
can request this pool for questions. Once the card closes, a viewed or selected zone needing figures
can get its own solve. It runs like a rough solve (no market, the free-flow round from
one period in parts and estimates), but through every round and the capacity fit, kept as solved
(`solve.keep`). The main pool goes on solving and opening meanwhile, so the zone takes about its own
time, however big the save (holding the main pool's workers meanwhile settled the zone little
sooner and put the load's final much later, notes/T-2045.md). Each round shows as the zone's figures and its lines' (`onlyLines`):
alone while nothing else is shown, else put in the shown result as a cluster solved ahead is, and
the load's own estimates keep them wherever the focus solve is as far on or done (`withFocus`). Its
last round ends that city's bar and wait (`focusZones`). Outside the hold, the load in hand
counts only the viewed set, so other zones and markets open in the background. The card and clock
still follow the game load rules above.
**The city view's zone** (`focusTarget`). The pool solves the reached zone in view first, then a
selected city that has no figures or only an estimate. Moving the view can supersede the current solve.
A side job in progress or about to start takes precedence. An idle side pool gives way.
Questions about a zone shown from the focus pool go to its workers (`ask`, `target`, `cellModes`).
It holds at most three zones (`FOCUS_MAX_ZONES`), oldest closed first. Figures survive eviction,
and revisiting the zone reopens it for questions.
**With a cached result shown**, only zones covered by the cache keep its figures. For those zones
the pool answers questions from round 0 (`focusAsked`) until the main pool has a round of the
zone. Other zones still get every focus round, including when the cache arrives mid-solve.
When neither view needs the pool, it finishes its current solve and outstanding questions before
closing (`retireFocus`). The main final replaces focus figures. A network change or worker
failure also ends the pool. The figures it shows leave
out the regional market's longer trips and the riders other zones put on shared lines, so the whole
solve's final moves them a little (notes/T-2045.md); that solve itself is untouched and its figures
are the same to the bit.
**The zone in view aside** (T-2605, `refineAside`). Outside a load, while a whole
solve without the barrier runs (`firm`), the zone in view gone fine waits for that solve's final, which covers it
coarse. On a big game that is a minute or more (an edit held meanwhile is solved aside by T-4220, above; an edit of the
zone in view whose side job shows nothing is refined here, as before T-4220). So a focus pool of one worker is started for that zone alone, solving it with
the newest network (fine), each round shown as the zone's figures and bubbles, and as the figures of lines
the shown result has none at all for (T-2793: new ones only; a line whose stops changed keeps its shown figures,
carried onto the new stops). Every other line and station keeps the shown figures (`withZone`, `aside`):
from the zone alone their riders read lower than the shown ones (on Anita's day-383 save, Salt Lake City's two
lines 50,400 a day against 67,800; a 1,068 km Hikari 36,600 a day against 589,000, fares 98% down, T-2793),
whatever an edit held meanwhile did to them.
Those figures stay over any solve that covers the zone coarse or is of an older network, its final included,
and the pool ends when a solve of the main pool of that network shows the zone (its local result or final), at a
newer edit, or as an edit's side pool starts (T-4220); it waits while a side job is in hand or about to be decided, and
ends a side pool kept for a later edit. They carry the same lie as during a load; the main pool's solves are untouched.
**One period first** (T-1538). A worker holds two or three of the five
periods (the pool is at most 3), and on a big network each period's free flow takes seconds. So
in a rough solve, and in that free-flow round after an edit, a worker solves its first period
and estimates its others from it (`DemandApi::estimate`, `EverydayApi::estimate`, a few ms a
population): the period's own network and graph, the first period's mode choice, loads and places
scaled by the two periods' trips (commutes by the periods' shares, everyday trips purpose by
purpose); the market, which has no estimate, is solved (accuracy: notes/T-1538.md). After an edit the estimates go out as the preview, then the worker solves those periods, which
replaces them whole, so the cluster's rounds and final are the same to the bit. A rough solve
crowds on from its estimates, and is never kept for a whole solve to reuse.
**One period in parts** (T-1543, unsplit fallback `?split=0` only). Under the split pool every
solve is sent whole with its holding plan (each worker solves its own populations' free flow in
parallel, and copied populations already split their periods). Under `?split=0` with two or
more solving workers, both free-flow rounds shown first are instead one period (the morning peak)
solved by every solving worker together, each a part of its origins:
the commutes' origin zones and the everyday layer's pairs dealt round-robin (`set_part(k, n)`,
`kernel::mode_choice_part`), every other period estimated from each part, and each part's figures
sent as a `result` with `part` for every period; the page adds a period's parts up (`addParts`).
Every figure is a sum over origins, so the parts add up to the whole period's: the trips and the
walking with no rail are the first part's, the market's figures (solved whole, in each worker's own
periods) its holder's, the local fare reach worked out again from the added sums (`fareRaw`), and
the bubbles' sums of a rough round sent by every worker over all five periods. Each worker then
drops the other periods and solves its own as before (a rough solve its first period and
estimates; after an edit every one), so the rounds after and the final are the same to the bit;
its own round-0 figures stand in for a period whose parts did not all come (a worker that kept a
period sends none) and change nothing once the parts are shown. Each part still finds every
station's strategies, so a part costs a little over half a whole period, not a third. While a solve steps through
its rounds, the bubbles' sums for a day not sent with the round or for one purpose, which only the
live state holds, are asked of the next round and answered on reaching it (T-327), and bubbles overtaken by a newer
round still show while the zone has none.
