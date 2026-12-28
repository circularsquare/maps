[Back to the spec](../SPEC.md) | [Demand rules](demand-rules.md)

# Demand: workers, zones and clusters (4.4)

The cells, kinds of day, how the zones are shared out over the workers, which packs a worker holds, bare zones, levels of detail, warm-up,
clusters, and the order in which everything is solved.

## The cells

**Cells** are the unit of local demand: H3 resolution 9 (about 0.1 km², 170 m edge), only cells with people or jobs. Resolution 8
(about 0.74 km²) is too coarse for walking to a station: half a cell is about 4 minutes. Each census block is spread over the cells
its polygon covers, by land area (T-013). Grain matters most in city centres (Anita), so cells are res 9 where it is dense and
**res 8 where it is sparse** (T-044, `pipeline/merge_cells.py`, the last pipeline step). Trip ends are commutes and everyday outings a
weekday, both ends, on the res-9 pack:

- A res-8 parent under 2,500 trip ends becomes one cell, sitting at its cells' trip-end-weighted centre with the parent's index and
  every weight summed.
- In a busier parent, the children under 1,250 that touch each other merge into one cell with their busiest child's index;
  the busy children stay at res 9 (T-466).
- A cell under 1,250 that neither rule merged joins, across its parent's edge, the touching merged cell with the fewest trip
  ends; such cells that touch only each other merge among themselves (T-510). It is one pass (no cell joins a joiner), and no group a
  lone cell joins reaches more than 700 m from its centre: past that it gives up its farthest joiners.
- A group stays unmerged if its centre falls on water or outside its zone square.
- Last, any cell still under 50 trip ends joins the nearest cell of its zone at or over 50, which keeps its index and its
  place; a zone with none becomes one cell at its busiest (T-850b).

Cells merge only inside one 2 km zone square, so every zone's sums, the gravity and the routes are those of the res-9 pack, and a parent
cut by a zone edge gives two cells with one index. A walk part (`walk_part`, a zone's cells split by river bank, T-700) and a land part
(`part`, T-2213) each count as a zone in all of this: no merged cell spans two, every zone keeps all its parts, which the walk
table's layout needs, and a parent merged in two parts of one zone gives each its busiest child's index (T-725). The pack carries each
zone's res-9 cell count (`zone_cells9`), which the sim takes as the zone's land. Enrichments and routes run on the res-9 pack, kept in
`data/built/res9/`.

## Kinds of day

The rules and their figures are in [demand-rules.md](demand-rules.md) "Calendar"; this is how the days are worked out.

**Only a weekday is solved.** Each period is solved on its own schedule level's trains, with its own shares and busiest-hour factor, so the
three periods of high demand are three solves on the same trains. The solve has no clock: demand's period q is every region's own
period q. Without crowding a trip's mode and route depend on its period's service only, and the solve keeps each period's loads, boardings and
alightings and each city's trips, rail and walking by purpose (T-158). So any other day's riders of a purpose in period q are the weekday's times
`rate x (the day's outward + return share) / (weekday outward + return share)` (`sim/src/demand/days.rs` `load_factor`). The views
are built from those on the main thread, and every query (bubbles, catchments, selections, longer trips, transfers) weighs its
periods the same way in the workers, by direction where it reads directions.

**Which trains a day's riders meet.** The boarding account works out each kind of day's crowding from its scaled riders on that kind's trains
(`Boarding::kind_row`), and running cost follows them. The solve stays on the weekday trains.

**Lean and touristy pairs.** A superholiday's going-out and coming-back days and the weekend's trips to touristy places change place pairs
unequally, so the market's loading pass fills columns for them: the longer trips' loads times their pair's lean, and times its
touristiness (both ends' added), on the same routes and modes (`IntercityApi::lean_loads`, whose third column, the holidays', no day
reads). A going-out day's longer trips are the weekday's plus the lean's, a coming-back day's those less it, and a
weekend's those plus the day's tilt times the touristiness column, before the day's factor. Queries (selections, a station's far zones,
the trip explorer, the trip counter's long trips) weigh each pair by the same weight (`Market::day_weight`; the counter by the tilt
alone, as the lean cancels over a pair's two ways). The rules for a pair's lean and touristiness: [demand-market.md](demand-market.md)
"A superholiday's lean and the zone pairs". A city's and the market's day totals keep the plain rate.

**The average day** (T-464) is taken on each purpose's rate and period shares (`days.rs` `AVERAGE`), so every figure linear in them is the
same blend; it takes the weekend's share of the touristy tilt, so its daily total is exact and its timing is the average's. It is the demand
views' default; the clock, the money and the boarding account know only the six kinds of day (`DAY_KINDS`). Demand days are
weekday 0, Saturday 1, Sunday 2, away 3, going out 4, coming back 5 and the average 6. Saturday and Sunday bubbles are asked for only while shown.

## Split zones and the holding plan

**The pool.** On Auto the pool is 3 workers that solve from 12 threads, 2 from 6, else 1, fewer on a small device; a
picked count goes to half the threads, at most 5. One more holds no period ([architecture.md](architecture.md) 7). On
a phone or tablet (`phoneLoad`), whose pool is one solving worker, there is no such aux worker: the solving worker
opens the bare zones too (`bareToo`) and answers the aux worker's questions between its populations, as the focus
pool's does, to save memory (a bare zone's figures and every drawing of the bubbles, the first too, wait behind a
population there; identical to the bit, notes/T-4103.md). A solving worker that runs out of memory (a failed WASM
grow; `memoryShort`) halves the pool, the focus pool ends, and the same solve is sent again to the rest with no figure
changed; the smaller count holds for the page. Only the last solving worker running out shows the out of memory notice
(during a load the page instead saves and opens the game again one step lighter: [ui-panels.md](ui-panels.md) "A game
that stops").

**The holding plan** (`workers/demandPlan.ts` `Holding`, notes/T-3373.md; `?split=0` keeps the old unsplit pool). Each
zone and the regional market is assigned to one solving worker (costliest first to the least loaded worker within each
worker's room), so adding a solving worker costs only `SPLIT_EXTRA` (0.2 GB for its JS isolate and WASM floor) instead
of another full copy of every pack. Solving workers together may take `SPLIT_SHARE` (25% of `memBudget`, 2 GB on a
reported 8 GB; `SOLVING_SHARE` 17.5% under `?split=0`), and the 3.5 GB per-worker refusal (`memoryCheck.ts`) judges
the largest solving worker under the plan. When a dominant city or the market leaves the busiest worker more than 15%
over the even share and room allows, the planner copies that unit onto another solving worker and splits its five
periods by `PERIOD_COST` (`planAll`). A copy costs the unit's held bytes plus its solve's working memory
(`Holding.noteWork`: each worker's heap peak over its heap after the solve, given to the unit of its costliest pass),
so Auto's 25% stops copies of a heavily built zone while a count picked on the Cores slider (no share) still splits
it. Auto copies a zone only once a solve or the save supplies the size of a whole copy (`Holding.capped`,
`PlanUnit.unsized`). A picked count copies freely. Measured per-population pass times, opening times and copy bytes
are saved in the save header (`demandCosts`) so a reloaded save plans before packs open. Only a whole solve of the
game's own network supplies costs. Each of the five periods saves at least 1 ms. A row with a zero or untimed period
loads as a guess.

Between solves, `maybeRedeal` re-deals when the busiest worker is over 25% above the even share and the new plan
shortens it by at least 8%, deferring `close` messages until a newer non-rough final is published so queries on the
shown solve still reach its old holders. A phone's 1-worker pool (`phoneLoad`) skips `Holding` so it keeps
`auxShared`.

At each solve every solving worker receives the `SplitPlan` (zones in registry order with their boxes and holders, the
market's holder(s), and any per-period `solver` maps), solves only the `(population, period)` pairs assigned to it,
exchanges per-round loads (`loads`) and local-edit facts (`facts`) through the page, and sends one `result` part per
period (`addParts`). Questions go by the shown solve's plan (`demandQueries.ts` `splitRoute`): a zone's own questions
to its holder(s), the market's to its holder(s), transfers to every solving worker, and `covered` accepts a set of
answers only when they cover every requested population and period once. The periods an edit calculates locally are
dealt evenly over the workers that already hold the zone (`evenOut`), since the plan's deal balances them against a
market the edit leaves frozen. A whole calculation uses the planner's deal.

**Exact sums** (`workers/exactSum.ts`, on by default with the split pool; `?split=0` returns to f32 sums unless
`?exactSum=1` is set). Every cross-population sum (round loads, capacity-fit inputs, riders coming, per-node result
arrays, purpose blocks, summaries, `fareRaw`, `addParts`, and transfer pairs) rounds each term to a whole number of
power-of-two steps held in a `Float64Array` (`2^-20` of a rider for loads, boardings, transfers and summaries; `2^-24`
of a dollar for fare extras; `2^-32` for `load_of_crush`), adding exactly in any order while totals stay under `2^53`
steps and rounding once to f32. Figures are therefore identical to the bit across worker counts, holding plans and
population orders.

**Unsplit fallback and a market set apart** (`?split=0`; `periodsOfWorker`, `marketsOfWorkers`). Only with this
switch, for comparing: every solving worker holds every zone and the market, and the periods are dealt out over the
workers. With 3 workers in a barrier solve (never a rough solve), the evening's market may run on the worker holding
the evening peak alone. The free flow shown first is one period in parts: every solving worker solves its share of the
morning peak's origins, each estimates the other periods from its part, and the page adds the parts up (`set_part`,
`addParts`); then each drops them and solves its own periods, so the rounds after and the final are the same to the
bit (notes/T-1543.md).

## Which packs a worker holds

**Which cities are open**. A worker holds only the city packs the game needs: the viewed city and every city with a
built station inside its footprint or within 4.5 km of it (the 3 km walk plus a margin for edge cells and pack frames,
`app/src/workers/cityReach.ts`). The ride's 15 km does not widen it: a pack's trips run between two stations of its
own pack and the work or activity end walks, so a station only a ride from the pack carries none of its riders (the
regional market carries riders between zones). Any other city has no subzone with a station, so all its trips walk or
drive and it adds nothing to any line's load, fare or crowding: leaving it unloaded changes no number elsewhere
(notes/T-149.md). An inactive city (track-and-service.md 6.5) opens no pack at all, full, bare or market, even in view
or with an active city's station in reach, and its stations are left out of the network demand gets. Packs arrive in
`open` messages after the WASM starts, the viewed city's first; a solve covers the cities open when it starts, and the
client sends one only when every city its network needs is open in its solving holders (the dedicated aux worker holds
only zones on or near screen, plus zones open bare, and under `?split=0` every solving worker holds every zone). A
city that construction reaches later joins at the next solve, which the client sends at once; a city only viewed or on
screen opens bare instead (below). Opening a commute pack is cheap; the cost is each city's everyday purposes.

A zone's **market pack** (`<id>.market.json`) opens in the solving workers once the zone is reached, a built station
lies within 30 km of its box, or the zone is selected (a zone selection, or a bubble selection in it); never for
viewing alone (each is tens of MB); before that no solve waits for it or covers it, and a solve sent without a market
pack open since is sent again. While a game load's network is on its way no solve is sent: the network in hand is the
last game's, and a solve of it with the packs opened ahead ended the load's focus pool at its final; the load's own
solve covers them. The workers compose the market from the packs they hold (`MarketPacks.market`) whenever packs open
or close. The page sends the market packs downloaded together in one `open` once none is still downloading, and a
worker opens the market packs waiting for it together, one composition for them all, and city packs one at a time
("The zone in view first" below).

**Packs close when nobody needs them**: a zone that is neither viewed, beside the view nor reached by a station (nor a
market's) closes in every worker that has it (bare or not) once it has been so for 60 s, or at once when more than two
such zones are open (the least recently needed first); a zone's market pack closes 60 s after the zone is in none of
those sets and no station is in its reach. A closed zone carries no rider on any line, so the shown figures stand (a
bare zone's city figures stay shown); the next solve leaves it out, and a worker solving with it closes it when that
solve ends. It reopens as it first opened (download, mostly from the browser's cache, and opening). During a load, the
same spare limits apply to the helper's offscreen bare and full copies separately. The solving workers keep their
packs. A bare copy no reader needs closes once a shown solve covers it. On a phone, whose one solving worker holds the
bare copies too, it closes as soon as a shown round of the load covers it, before the next round. WASM memory never
shrinks, so closing bounds a worker's peak (the freed space takes the next pack) rather than lowering it.

A recomposition (a market pack opened or closed) frees the old composition before composing, unless a market part
still holds it, and a part composed of the same packs serves again without composing. A composition holds its open
places' pair rules and zones, and shares the world's corridor figures (fetched as one file, worked out at the worker's
first composition only where a build has none, and kept, [demand-market.md](demand-market.md)). A new game opens only
the zone it starts in, bare. A save with construction in several cities pays each of their openings once, in its
holders.

**What an open pack holds.** Only the cells with a budget for a purpose hold its destination samples and their pair
indices: one per 8 of the cell's trips a day, 2 to 16 (T-397); a school's or university's homes one per 30, 2 to 100 (T-1874);
airports, medical visits and attractions 2, being a handful of places. A zone opened
coarse (`DemandApi::at_level`, notes/T-1206.md) holds one per 64, 1 to 8 (airports, medical and attractions 1), and
deals its commute pairs under 1 trip a period in chunks; the same model at a lower sample density, each cell's
expected trips to each destination, and so its rail, on average its fine figure's. Which zones are fine is "Levels of
detail" below. A city's everyday layer is opened beside its commutes (`EverydayApi::beside`) and shares their cells,
zone grid, gravity and routes; its own are the zones' sums of residents and jobs, and the station access and subzones
built on those weights (not the commute weights), so each network sets up the two layers' subzones separately. The
long loops of the opening and of `set_network` run in functions called once per zone or per 16k samples, because a
browser optimises a WebAssembly function only between calls (a single long call stays in the baseline compiler
throughout).

**How the samples stand for the draw** (the rules: [demand-rules.md](demand-rules.md) "Who travels and where to"). A cell's samples are
stratified over the zones by draw, the dense centres' part last, then each picks a cell in its zone by attraction; same-zone distance is 1.04 km.
A sample's share is not equal: it takes a factor uniform in 0.5-1.5, seeded from the cell's H3 index, the purpose and the
sample's place, scaled so the cell's total holds (T-1874). It is then weighed by its own cells' distance over the zone pair's
(T-5953) and divided by its part's mean weight over 8 draws of its own (T-5984, T-6007), so trips end nearer home and the cell sends as
many on average. Draws under 500 m count in that mean, then drop, so the kept ones gain nothing (T-6031). The mean never comes from
the cell's own samples, so a zone opened coarse only adds noise. Airports and attractions are not weighed: each site keeps its
own total exactly. The samples are the same across networks and reloads. The draw runs over the home's own pack, and each zone's budget is multiplied by the
share it keeps (`everyday_kept_<purpose>`, [zones.md](zones.md) 4a). Trips from 25 to 80 km are in both this layer and
the longer trips; the local draws leave under 0.3% of errand, social, school and medical outings past 20 km, and the market
places no trips at airports (T-276).

**From samples to subzones.** After station access is rebuilt, eligible cell edges aggregate into purpose-specific subzone pairs, keeping weighted
length and walking shares. Each period's outward and return choices run on its own directed graph with the fares, access, road costs and
frozen combined crowding of all other demand. Bubbles count **trip legs** (a commuter is two); commute station catchments count commuters.

**A pack without a purpose's sites.** The layer runs for any pack that carries the arrays (`errand_jobs` and the rest); one without them opens
commute-only. A purpose whose arrays hold no sites (a school or university pair with either side zero) is an empty slot with no trips;
with no leisure sites, social uses residents (and parks) alone. Residents must be positive, and a pair with only one of its two
arrays is an error. Attractions are not in the pack: at opening the demand worker hands the everyday layer those in its box
(`EverydayApi.beside_with`), and each goes to its nearest cell.

## Bare zones

A zone viewed or on screen beside the view (above zoom 7.5) that no built station reaches opens **bare**: its pack
goes to the auxiliary worker alone (on a phone, the solving worker), which sets its commute and everyday layers on an
empty network and solves every period once. With no station in reach every trip walks or drives, so these are exactly
the figures any solve gives it. No solving worker opens it and no solve is started or waited for, so a pan never
re-solves. The `opened` reply carries each period's city summary and purpose parts, from which the page builds the
zone's city view as from a solve's results. Bubbles and bubble clicks ask the auxiliary worker (`bare`, `bareFlows`).
A click's longer trips and commutes between zones come from the workers holding the market (`icSel`), which take the
selection as the market's 600 m squares (`bareSquares`). `checks/t325-bare-check.mjs` finds every one of these equal
to the bit to the same zone solved with no station in it.

- **At startup** the viewed zone's pack downloads before the network's reach (the first network and the footprints) is
  known, and is sent once downloaded: bare if the reach is known by then and leaves the zone out, else to its holders.
  A new game (`?new=1`) has no station, so its reach is known at once: the viewed zone opens bare, no solving worker
  opens a pack, and the loading card and held clock go when the bare figures arrive, which are final as they come
  (`holdDone`). The city figures and bubbles are identical to the bit to the full solve's; the network's own totals
  leave the bare zone out, as after a pan. A saved game's network arrives after its viewed pack has downloaded, so a
  save's viewed pack goes to its holders; waiting for the reach would cost every save that reaches its viewed zone
  more than it saves. In a game load's hold, a zone sent that way that the network, once known, neither reaches nor
  views (the last game's place, a save opened from a file) closes before the load's solve (`closeStrays`), so the
  load's figures are the same however the page started; a cached result read ahead of the network leaves such a zone
  out of the zones it must cover. The same holds for a game loaded into a running one: the first time the load's reach
  is known, every zone open in its holders that it neither reaches nor views, every market pack it does not want and
  every bare copy beside none of those closes (`closeOldGame`), since `sweep` leaves solving packs alone in the hold
  and a solve covers every zone open in its holders.
- **The first station**: with no station in the game, picking the track, station or blueprint tool opens the bare
  viewed zone in its holders as well (`prefetchViewed`), with no solve started for it, so a first line's solve need
  not wait.
- A station built within reach opens the pack in its holders. This needs another download unless the page still holds
  the pack. On a save load with a plan across multiple workers, the page keeps each header and packed .bin until the
  first re-deal decision so moved zones can open from those bytes. The solve waits for the pack and covers it from
  then on. Its bare figures serve until a shown solve covers it. A zone with no figures shown yet (reached before any
  bare opening of it) opens bare in the auxiliary worker first, from the same download and ahead of its open in its
  holders (`bareFirst`), so the solve covering it finds its figures and runs as any edit's solve, not round by round
  with a barrier (`newZones`), which waits far longer on a big game; never a loading save's zones, which open ahead of
  its network and are solved with the barrier anyway. While a zone a station reaches shows figures of no solve
  covering it (`solvedShown`), its bare copy answers for it (`isBare`). Its trips with other places come from the
  solving workers at their next break, of the last final ("The bubbles of a zone on screen" below). A bare copy beside
  an open in its holders (this one, or one opened for "The first drawing" below) closes once a solve's figures show
  and the zone's bubbles have their full answer (at the next sweep or final), or as a spare zone's (60 s after its
  bubbles leave the map, at most 2 kept); one that fails to download or open is dropped alone, the zone staying open
  in its holders, and asked for again 10, 30, 60 s later.
- **Zones track crosses** (`openCrossed`): a zone built track crosses (game/trackZones.ts) that no station reaches
  opens bare too, outside a load's card and only while no other bare opening is under way, one at a time, nearest the
  view's centre first. Nothing keeps it open: it closes as any spare zone does, its figures still shown (`bareKept`).

## Levels of detail

(`workers/demandLod.ts`, design notes/T-1206.md) Each zone the solves cover is open fine or coarse in the solving
workers (the dedicated aux worker opens only zones on or near screen, fine, closing spare ones after 60 s with at most
2 kept, and sets a newly visited zone's subzones up on demand for `cellModes` from the recent solve networks; on a
phone `auxShared` keeps worker 0 as both). The page keeps a fine set, checked when the view settles, on a click, on an
edit, when a load's card goes and every 30 s:

1. the zone in view, once in view 2 s (a pan refines nothing); on a phone or tablet (`phoneLoad`) only a zone already
   fine: looking at a coarse zone leaves it coarse (a selection or an edit there still refines it), since the refine
   takes far more memory for a minute than its detail is worth;
2. the selected zones: a zone, a bubble selection (the zone in view), a station's zone, a trip's two ends;
3. zones edited in the last 15 minutes of wall time (stations added, removed or moved; a line's stops added or
   dropped, or its trains or cars changed: the zone in view if the line stops there);
4. other zones with bubbles on screen (`nearbyZones`);
5. every other zone reached.

Zones in 1-3 are always fine. A fine zone in none of 1-3 for 10 minutes is no longer wanted fine, whatever the memory;
past the budget the lowest fine zone goes first (5 before 4, the least recently in 1-3 first); never one made fine
within 5 minutes. **Nothing is solved again only because time passed**: a zone open fine and no longer wanted so waits
(`leaving`) and goes coarse in the next idle refresh (below), or at once, with an ordinary solve, when the zones
really open fine are over the budget. Looked at again before that, it needs no solve. The save's list is the wanted
set, waiting zones left out.

The zones of the last two builds (a station placed or a stop added; one edit's zones are one build; `builtKeep`) are
spared both, however long ago: they stay fine however long left alone, and go only when nothing else droppable is left
over the budget, the latest build's last of all. The save keeps them (`demandBuilt`), so a reload spares the same
zones. A coarse zone goes fine only by entering 1-3. While the player's edits settle for the edit note
(`editsSettling`, [ui-map.md](ui-map.md) "Edit note") no check runs and every fine zone counts as just looked at, so
the held changes go at the next check after and a zone's ten minutes left alone start from then.

A zone reached since the last check opens fine (a station was just built there); in a game load's hold, a zone an edit
reaches opens fine too, while the other zones the load reaches stay coarse. A zone selected before the load's solve is
sent opens fine, or opens again fine if it opened coarse, so the solve covers it fine (`selectedInLoad`); one selected
after the solve is sent is refined by the first check after the hold. The budget is the zones' memory a solving worker
may hold, by the rate of `memoryCheck.ts`, with a coarse zone at 0.7 of a fine one: 1.5 GB on a device reporting 8 GB,
less in proportion below (a phone or tablet that reports nothing counts as 4 GB, `deviceGB`; 0.6 GB in a 32-bit
browser). A game's first fine set is the save's (`demandFine` in its header, kept current by the page), else every
zone that fits the budget, the zone in view first, then the zones on screen, then the nearest.

A level change is a close and reopen: the pack downloads again (the browser's cache) and each solving worker opens it
at its new level (the aux worker keeps its copy, so the zone's cells are kept and asked of it meanwhile), one whose
solve in hand covers the zone once that solve ends; the shown figures stay until a solve covers it at its new level
(`flush` sends one as for a zone newly opened), the zone counting as open for the loading bar meanwhile. Zones changed
in one check reopen together, so one solve covers them.

Except in the idle refresh, that solve is a **local refine** (notes/T-1609.md): in a solve without the barrier, a
cluster whose network its other populations hold solved and whose only new populations are zones opened at another
level (at most half its populations, never a market part) solves those alone, each period through its rounds and the
capacity fit, crowding on the other populations' loads round by round as their last solve was priced on (`trail`;
without one, as that solve left them before its capacity fit) plus their own; the others keep their figures, so lines
carry the new zone's riders beside the others' as they were, and `plan` names only the refined zones; when every
cluster solved is one, the other zones' bubbles' sums are the last solve's, sent again. Its periods are never kept as
a whole solve's: an edit that goes on to a whole solve (an intercity one) solves the cluster whole at once; a city
edit ends at its local result, and the idle refresh (below) solves the cluster whole 2 minutes later. Every solve
records which of its zones were coarse (`Solve.coarse`); the zones shown from a coarse solve are `roughZones` (stars
and goals count them as any other), and the zone in view shown rough while fine is on its way is `refiningZone` (the
status tag, [ui-demand-views.md](ui-demand-views.md)). The demand cache's key marks each coarse zone's pack.
`?lod=fine` opens every zone fine and `?lod=coarse` every zone coarse, and neither changes them after.

**Calculate trips in less detail** (`display.coarseDemand`, [ui-panels.md](ui-panels.md) Performance): every zone
coarse, the zone in view, the selected and the edited ones too, so none is ever refined. Per browser, on by default on
a phone or tablet (`mobileDevice`), off on a computer. Trips are calculated faster (notes/T-4117.md); totals move by
sampling noise only, lines up to about 7%, small stations up to about 20%. The memory estimate before a load
(`memoryNeed`) counts the biggest zone coarse too. Changed mid-game, it takes effect at the next check (at once, or
once the edit note or a load's card is done): on, every open zone opens again coarse; off, the fine set is made afresh
as a game's first (the save's `demandFine` while this game has made none) and those zones open again fine. Either way
it is a level change as above.

## Warm-up and the worker pool

**Everyday warm-up**. Several workers opening a big everyday layer at once from the browser's baseline code each take
several times as long as one alone. So worker 0 opens a small synthetic everyday layer first (`warm.rs`, 22,500
cells), and the client holds the other solving workers' city packs until it is ready (`demandClient.ts` `held`).
Compiled code is shared by a page's workers, so they all open on optimised code.

**The bubbles' chain.** The bubbles ask for the commuters by mode right after a round is published, when every worker
is already part way into the next round and cannot answer a question about the round before from its live state. So
each worker sends its subzone sums for a round (`sub_sums`, per city) unasked, from the moment all its periods had
that round and ahead of its last result for it; the client adds them up when the round is published. Only the zones on
screen's go (`view`), since every zone's would take each worker seconds a round and fill the page's buffers
(notes/T-3493.md). The others' are kept in the worker (`keepSums` `quiet`) for a question: the page asks for a zone's
when it is first shown (`cellModes`), and a zone first shown mid-solve gets it at the worker's next break, from the
last final ("The first drawing" below shows it meanwhile). The sums are the day shown's (`sub_sums_day`, the average
day by default, notes/T-1904.md), and for the zone in view and the nearby zones (`view`, sent by the page whenever
they or the day shown change) the weekday's too. The page keeps them until the next solve is sent. The commuters by
mode per cell (`cell_modes`) read only those sums and the network's subzones, so the aux worker answers them whatever
round the others are in. Stations, selections, transfers, trips and longer-trip queries read a period's state, so a
worker answers them only at a round all its periods hold; a selection's far end spread (`flows`) reads the sums it is
handed and the matching layout at any round. A worker answers one question at a time, so a bubble selection's longer
trips (`icSel`, seconds at most) are asked only once its far end's `flows` is posted (at most 1 s later while a solve
runs), and not at all once the selection is gone. While the running solve's estimates are shown (startup, a zone just
opened), a cached result of the same network is, or nothing is shown yet, the client asks about the round after the
published one (round 0 before any), marked `wait`: a worker short of that round keeps the question and answers it as
it reaches the round, so the client holds every answer when it publishes the round. Such a solve is sent with
`barrier`: a worker starts a crowding round only on `go`, which the client sends to every solving worker as it
publishes the round before, so a worker with less to solve waits at the boundary holding its round instead of running
ahead past the round asked about (rounds counted per group of clusters: "A solve with the barrier" below). That costs
the final a little time and changes no figure; solves after an edit run without it. A click then waits at most one
stage, and its figures are at most one crowding round ahead of the bubbles; the answer for the next round is asked for
at once, so each publish finds its answer waiting, and the final replaces it as always. A worker already past the
round asked about answers nothing and the question goes to the newer round. After an edit most questions about a zone
being solved wait for its final (the workers hold a network the map does not show yet); others are answered at once
("The whole solve after an edit" below). notes/T-327.md.

The bubbles of a zone on screen at that final don't change meanwhile (notes/T-4265.md). Asked for again, or for a zone
first shown, they come from the solving workers, which answer at their next break from the last final each keeps
(`KEPT_SELECTION`): the sums, the trips by one purpose, and the trips with other places (`regLegs`, `airLegs`, the
airports' across the zone line included). The aux worker maps the sums onto cells while the zone's network has the
subzones of that final (every network it was set on since its layout last changed, `demandLayoutSpan.ts`, Rust
`layout_kept`; a span stretches over skipped versions only from the network of its newest, so a zone the aux worker
set up for an older version is set up again). The trips with other places are asked of the one solve whose market is
on screen (`marketVersion`, else the view's), since an edit's local result and the focus pool solve no market. A
worker answers them from every market part of that solve or not at all, never from some parts or from two solves. A
zone's legs are whole or there are none: when the workers can't give these trips, a zone on screen keeps its last
bubbles, and one first shown its first drawing, until they can. That is so after an edit that opens another market
pack (which frees the old parts), while some of a solve's market clusters are final and others not, and over a kept
result. Until the view is final, estimated bubble colors count local trips alone, even when the market's cluster
finishes early. This applies to totals and every purpose so the parts agree with the whole. The final asks again with
trips to and from other places. The station and trip tools also replace their estimates even if the view's version,
round and day stay the same. Networks on screen are not dropped from the workers however many newer ones follow
(`onScreen`, `pruneVersions`). After a kept result, a worker restart or a refused solve there is no last final, and
the train share waits for the next.

For a bubble selection, each population keeps its last final's selection figures until its next final. At a pass's
yield the worker answers from them when both the commute and any everyday layer match the final on screen. An
untouched city can still answer directly from its own final during another city's local edit in the same cluster. This
covers the local far end and purposes (`flowRail`, `purposes`, `flows`). Longer trips (`icSel`) use each market part's
rail figures and pair tables for that final. Airport squares come from the matching everyday layer, on the zone's
holder (`bareSquares`) for a split solve. A missing part or zone causes a retry. Split solves use the shown version's
holders and require coverage of all periods as for a live answer. A station's riders and a zone's trips by length
still wait.

## The first drawing

(`game/cityBubbles.ts`, Anita 2026-12-23) The first drawing of a city's bubbles never waits for a solving worker,
whatever the workers do and whatever it costs in memory. The full answer (`cellModes`: train share, trips with other
places) is asked for at once, and again (after 1 s, doubling to 8 s) while it comes back empty.

For each city and purpose filter drawn, including nearby cities, `LastBubbles` keeps the last full final trip legs in
this game. Matching version, day and source give the full answer immediately. Otherwise the last colours stand in at
once, even across a change of day. Under Purpose the bubble worker rebuilds each end from its last work and school,
errands and leisure, and other trips per cell. The split, sizes and hover stay together until the new split arrives.
An end without a saved split starts gray. Switching back to mode colours uses the latest available legs by mode.

If the cells are still loading, the drawing retries. A different cell count invalidates the entry. The oldest entries
go first at the [byte limit](memory-breakdown.md#major-in-memory-caches).

Without those legs or bubbles on screen, if the full answer is still missing after 1 s, `firstModes` asks the aux
worker alone for the city's trips with no train in them, from its bare copy, opened for this beside the zone's other
opens if it must be (`bubbleCopy`): the city in view's at once, then those of the cities beside it one at a time; one
that can't be had holds up no other, and one no longer wanted when its download arrives is not opened. The full answer
replaces that drawing. Where the newest network reaches the city, or its reach isn't known yet, the train share is
unknown, not 0 (`CellModes.noShare`): those bubbles are gray under every color scheme, their hover says the share is
still being calculated in the mode bar's place, and a selection's totals stay empty. A first drawing
(`CellModes.first`) is never cached or kept for a return, and never replaces full bubbles. Both the city in view and
nearby cities can have it before any figures are published, even after a worker fails (with no published days
`addBareViews` adds nothing). During a load, nearby bubble and full helper copies wait for both the save's city and
market downloads and the first frame with the viewed city's bubbles (`afterPaint` after `setBubbles`). The wait
follows the camera. It ends if no local drawing is needed or possible, including a failed first attempt. The viewed
city can retry while the helper starts nearby copies. The helper uses the bytes from a city download already underway.
A full copy waiting for other downloads is discarded if the city leaves the view. Solving workers can still be opening
their packs when the helper starts those copies. A copy no reader needs closes once this game's network is in and a
shown solve covers the city, even during the load. On a phone one worker solves and draws, so copies wait for a kept
result or the end of the load (`phoneLoading`). `cityBubbles.test.ts` holds the rule: its solving workers never
answer. The recorder's `dm-tag` entries say how far the bubbles in view are drawn (`demandTrace.ts`).

The station and trip tools use the same first drawing and retry rules as the bubbles, for all purposes
(`map/cellLegs.ts`). The station count sums both ends across the zones its circle touches ([Placement
help](ui-building.md)). Trip snapping uses only the focused zone. The helper copy stays open until the last reader has
its full answer or stops. An attraction's hover says its transit share is still being calculated while it waits for
its zone's, including when a bare answer has no share.

## Whose figures they are

The figures shown belong to one numbering of one game's lines. As the lines are numbered again (a load, or a repair after
a crash; never a side switch), the figures in hand are put away in the same moment, so what reads them checks nothing.
Their network comes a moment later: if it is the one they were worked out for, they come back; otherwise they go, and
their solve is stopped. A game's kept result shown before its lines are numbered is in the new numbers already and stays
for that one numbering (the next load or repair drops it); the last game's figures and solve go as it shows. It is not
shown for the network in hand, whose figures come back. All of it is in `workers/demandClientPublish.ts` (`putAway`,
`judgeAway`, `forgetFigures`). The clock worker gets the figures shown again under each new `gameStamp`.

## Clusters

(`workers/demandClusters.ts`) Each worker splits the network into clusters that share no rider and solves each on its
own sub-network: the cluster's stations (in snapshot order) and its lines, with their own route nodes, mapped back to
the whole network's in every result and answer. A cluster is joined up from populations, stations and lines: a line
joins its stations; a station complex joins its stations; stations within 1 km join (merged platforms are 100 m,
walking transfers 300 m); a city joins every station within 30 km of its cells' bounding box (the 3 km walk and the 15
km ride from a home group's centre); the regional market, when open, joins each of its own 6 km zones to every station
within 30 km of the box of that zone's sites (its rides reach about 17 km; `MARKET_REACH_M`,
`IntercityApi.zone_boxes`), one node per zone, so every station in a zone's access lists is in that zone's cluster,
and two networks meet through the market only where one 6 km zone reaches both. Clusters are worked out afresh for
every network, so a station or a population that reaches two of them merges them.

Each cluster the market reaches holds a part of the market of its own (`IntercityApi.beside`, sharing the
composition's sites and zones, kept by the cluster's market zones' world ids; a part keeps the composition it was made
from while its key lasts, so a pack opened elsewhere re-solves nothing), set on the cluster's network alone: its pairs
are those between zones its own stations serve, and a pair whose ends lie in two clusters is in neither, its trips
fixed in the pack's totals like any other pair with no rail path. The market's figures are its parts' added up: rail
from each, the trips, pairs and corridor trips (which need no network) once, from the composition of every open pack,
which is what a reload composes every part from: a part of it if one holds it, else the composed market itself,
answering as on no network (`bare_summary`). A part of an older composition carries no rail to the places opened
since.

The corridors (place pairs with longer trips or commutes) are a table no network or period changes: each pair's
places, its longer trips and commute legs a day, and its shares by plane and by car. Nobody holds it whole, since it
grows with the square of the places (notes/T-2136.md). The page has each market's book (game/demand.ts `CorridorBook`:
each place's totals with every other place, and its own row), sent once by the worker holding period 0's market (after
`corridorsAgain`, any worker's next result sends it again); a view that needs one place's or a few places' rows (the
zone inspector, the city view's selected zone, the trip graph's far end, the trip panel's pair, the selection's own
modes, achievements) asks every solving worker (`rowsOf`), takes the first answer and keeps the last 48 asked; the
zone in view's and up to 16 built zones' are asked as a market's book comes, since a worker solving answers only at
its next break. Each period's result carries the key, the period's factors of the trips and legs and the rows with
rail, each with its two places and share by plane. A kind of day's corridors are the book times the day's scales plus
its rows with rail, so no publish or view walks every zone pair. A cached result brings the rows the page held when it
was written (the zone in view's first, up to 16 places); any other place's wait, as a loading zone's figures do, until
a worker sends the market's book (`rowsCanCome`). Rows asked when a worker is replaced, grown or shrunk end empty at
once (the ask may be lost), and are asked again when a replaced worker's first result comes.

A market zone no station reaches is in no cluster; with none reached the market is a cluster of its own with no lines,
solved once and kept. Lines and stations no population reaches are in no cluster and carry nobody. Under the split
pool, the page sends every open zone's box with the plan and relays the market holder's zone boxes at solve start so
every worker splits clusters identically without holding every pack.

Every population of a cluster crowds on the cluster's own loads, which are the whole network's there, since no other
population puts a rider on its lines; so the figures are the same as one solve of everything. A worker keeps what each
population last solved, and a cluster whose sub-network, populations and rounds are unchanged since keeps its result
untouched: after an edit only the clusters it touched are solved, and the others' figures are read from their
populations as they stand. A cluster whose lines moved only by noise keeps its result too: the same `shape` (the
cluster's stations, complexes, upgrades, passages, bus stretches, fare multipliers, stops, cars and hop km, its
cities, market key, rounds, fares and frame), the same population objects each holding this worker's periods from a
whole solve (none from a local refine), every run time within 0.5 s and trains an hour within 0.2% of the network the
cluster was last solved on (not the network before, so drift cannot add up), and its span exactly that network's. The
settle moves lines no edit touched by about that much; one train more on a line is past 0.2%. Such a cluster is
re-keyed to the new network unsolved (`held`, `heldQ` and its capacity-fit ratios under the new `sig`); one last
solved with its market apart is re-keyed and then kept apart. Every worker splits the same way from the same inputs.

## Each population on its reach

(`reachView` in `workers/demandClusters.ts`) Within a cluster a city's commutes and everyday layer are set on their
own network: the stations within 30 km of the city's cells' box (`CITY_REACH_M`, the test that joins it to the
cluster: past the 15 km ride from a home group's centre up to 9 km off its cell, and the work and activity ends walk),
and each of the cluster's lines with a stop among them from the stop before its first such stop to the stop after its
last, every stop between kept (a line that leaves the reach and comes back needs no change of trains). The stops
outside are those pads alone, where none of the city's riders board. The regional market's part solves on the whole
cluster, since its longer trips ride across it. Every round each population is given the cluster's loads, all
populations' summed on the whole network's route nodes, on its own route nodes; at a pad its boardings are the riders
already aboard (the line's load leaving the pad), since the left-behind model runs each train from its run's first
stop. So a city's search, tables and passes grow with its own reach, not the cluster's. Each population's crowding
rounds stop when its own loads settle.

**The market's pass by a window of zones** (`IntercityApi::pass_window`). A zone pair's logsum reads the route costs
from its home stations to its destination zone's stations, and fills those stations' columns of trips (a commute's or
outing's trip home fills its home stations'). So the pass goes through the destination zones in the order of their
centres' x. A station's route costs, the same with the planned first wait and its fare km are held from the first zone
that reads them to the last; its columns of trips (longer trips, their lean, commutes, each everyday purpose) from the
first zone that touches it to the last, when they are assigned along its strategy and dropped. The strategy, searched
at the first read, is kept to then within 192 MB (`WINDOW_STRATEGY_BYTES`, the stations assigned soonest first), else
searched again. No station x station table is held (measured on all of Japan: notes/T-1169.md). A station's loads are
its column's, added in the window's order (rounding apart, the figures of one table of every pair). Each destination
is searched as the window first needs it (`pass_searched`), the cities' cached tables dropped first (the market solves
last in its cluster). The longer trips' zone pairs are dealt in chunks ([regional.md](regional.md) 5.1), so the
logsums and the far-zone table shrink with the pairs; the far-zone table a station click reads (`station_flows_day`)
holds only the entries a station's zones can fill (`StPattern`), and the zone pairs are counted before their table is
made, so it is never grown by doubling. While a pass runs, the table's start half (trips starting at a station, by
destination zone) is filled one zone's column at a time and copied back to row order at the end, the same to the bit
(notes/T-2653.md). The commutes' and outings' trips home look a station's entry up once a pair.

## Solving clusters

A solve covers the clusters whose network changed. What happens after an edit, in order:

1. **The local solve**: each touched cluster solves only the city populations the edit changed, on the others' last
   loads, and the page shows it. A city edit ends here.
2. **The whole solve**, for an intercity edit: each touched cluster is solved whole, one after another, the zone in
   view's first. It replaces everything the local solve showed.
3. **The idle refresh**, 2 minutes after the last edit: what is still local is solved whole, quietly.

A load, or a zone just opened, has no local solve: its clusters step through the crowding rounds together ("A solve
with the barrier"). While any of these runs a newer edit waits, or cuts it short ("A solve runs to its end").

### What an edit leaves as it is

Within a cluster that is solved, a period whose own inputs are unchanged keeps its result too. Periods share no rider
and each reads only its own demand level's run times and trains an hour (the trips home in a period go back by that
period's own station pairs; the day's money, the purposes and the weekend are worked out from the five periods'
results afterwards), so a change to one level's trains leaves the other levels' periods exactly as a fresh solve would
give them. The populations decide it themselves (`set_network`, `Service::same_periods`): with stations, lines, stops,
cars and complexes unchanged they keep station access and subzones, and every period whose level's run times and
trains an hour are unchanged; `set_fares` with the same fare keeps them as well. The worker keeps a period only when
every population of the cluster kept it and each holds it from a whole solve of the cluster's period with the same
inputs (`psig`, per period like `sig`), since the crowding is the cluster's; the other periods are solved from free
flow. A train-count change at one level re-solves that level's periods (three at high, one at medium or low), a new
station or a fare change all five.

**Stations on no line** are left out of the network demand solves (`serviceFromSnapshot`; passages with an end among
them too), so building stations ahead of their line changes no key and starts no solve; their positions still reach
zones, whose packs open ahead of the line. The line then comes as one edit against the last solve, solved locally like
any other.

### The local solve after an edit

(notes/T-1733.md) Before the whole solves, each cluster the edit touched is solved locally first when its market part
and its untouched cities still hold what they last solved: only the city populations whose view changed (a station or
stop of theirs added, removed or moved, their lines' trains changed; run times within 1%, trains an hour within 5% and
a stop's service span (the share of riders with a train due) within 0.06, one train a day more or less, count as
unchanged, and so do the trains, run times, span and gaps of a line that only crosses the view, 3 stops or fewer in it
and running on past it), through their rounds and the capacity fit. A period every population of the cluster holds
from its last solve on the same inputs ("What an edit leaves as it is", or held from a local solve), and that has the
same inputs in every touched one's own view as when it was last set up (`setOn`: a zone an edit did not count for is
marked up to date without a set-up, and its next set-up drops the periods that moved in its view; one moved elsewhere
in the cluster stays kept), is not solved locally: it keeps its figures and its `trail`, and the whole solve after
keeps it too when it was a whole solve's, so a train change at one level costs that level's periods twice at most, not
all five.

For an intercity edit (below), a worker whose touched populations took 35% or more of its changed periods' passes in
the cluster's last whole solve (`passMs`, `LOCAL_SHARE_MAX`) skips the local solve and goes straight to the whole one:
a one-city game's city is most of its cluster, and the local solve then only put the final later; a city edit keeps
its local solve, which is its final. The page then sends `whole` at once, and a worker still solving locally stops at
its next pass, since its local result can no longer be shown (dev `?localShare=a,b` sets each solving worker's share,
to make two disagree). A population opened again at another level has no timed passes until its next whole solve, so
the edit after a re-level keeps its local solve.

Each round crowds on the others' loads as that round of their last solve was priced on (kept per population, period
and round, `trail`; a shared period's market loads per round as the other worker sent them), plus their own, so with
nothing changed it repeats the whole solve; the market's are read through its old route nodes, mapped from the network
they were made on to the new one by line and station ids (`solve.ids`), never through the networks between (`Kept`,
demandWorkerNet.ts). Each is sent as a cluster result marked `local`, its cities the touched zones, after those zones'
subzone sums (marked `local`, kept apart on the page until the whole solve's of the same round are all in), so their
bubbles follow the figures: the page puts its lines (not one shown at other fares), their stations and those zones'
views in (never the market's own figures). At the completed local result those lines leave `linesPending`, releasing
their clock and payment holds and ending their contribution to `behindDays`. On an intercity edit they stay in
`linesCalculating` and keep the "calculating trips…" label until the whole result arrives
[[ui-inspectors.md](ui-inspectors.md)].

### Period by period

(notes/T-2624.md) Each period runs through two crowding rounds first (`EARLY_ROUND = 2`) and sends that early result
as each period finishes (the page shows it without clearing the pending label or settling `cityVersion`), then refines
through round 3, the market window and the capacity fit to the final (bit-identical to running all rounds at once).
Each period's result goes as its period is solved, the periods whose trains an hour changed on one of the cluster's
lines first (an edit's trains can change nothing at a level, a line at its most trains an hour) and the others
together with the last, else in period order, the morning peak first (the order changes no figure); the last goes
after the zones' sums as above. While every solving worker solves locally and `whole` has not gone, the page shows
each step before the last (`localStep`, workers/demandSteps.ts): the cluster's lines take the solved periods' figures;
an unsolved period keeps the figures shown before the first step, except on a line the edit changed (its stops, trains
or cars), where it gets the change of its level's solved periods in proportion, gaining at most as many riders an hour
as they did; riders a day and boardings by stop are summed from the periods and the lines' stations move by their
change. Zones, purposes and bubbles wait for the last step, which is the completed local result above.

A worker then waits for the page's `whole`, sent 8 s after the local results are shown, or at once when a worker
solves nothing locally, so an edit following within that time is solved locally too; the whole solves follow and
replace everything.

### The market's pairs in a window

(notes/T-1735.md) When the edit's longest changed run (between the unchanged stops either side of a line's changed
ones: a stop added or dropped, or a hop's run time past 1%, trains an hour not counted; the edit diffed against the
network the market part last solved on) is at least 20 minutes, the local solve also re-solves the market's pairs with
an end in a window of zones, in a population of their own beside the frozen market (`IntercityApi.set_window`): the
zones with a changed station in an access list, then the zones whose nearest station is within that run's minutes by
rail at free flow (at most 180), ranked by demand per new station decayed by distance (`(pop + 2 * jobs) / ((d +
20)^2 * new_stations)`), while the window's stations stay within 9% of those the market searches or 800, whichever is more
(zones whose stations are already in the window are included free). A line whose trains at some level go to or from
none (switched on or off) opens the window too, its stations counted as changed, with no reach past the zones that
have one of them in an access list unless a 20-minute run also changed (notes/T-3600.md).

Each pair is searched towards its end in the window alone: a pair starting there and ending outside is priced on the
route costs the other way, a leg ending outside (a trip home, or the trip out of a pair kept under its home) is
assigned as the leg the other way turned around onto the same lines (with longer trips boarding at planned waits in
both directions). It is solved against the rest of the network (the touched cities' last round plus the frozen
non-window market, less the window's old loads from `window_loads`) over up to 2 crowding rounds (skipping when
uncrowded), then held to the trains' room with them; the result's loads are the frozen market's less those old loads
plus the window's, each purpose to its own. Whatever is counted on the market's riders (fare extra, base extra, load
of crush, lean) keeps the share of them the window leaves at each route node, and riders it adds bring none until the
whole solve (`applyWindow`, workers/marketWindow.ts). A shorter edit (a city line, a train count) leaves the whole
market frozen, and so does a city edit, whose result is final. The window's pairs are taken from the market part's own
tables when the new network serves the same zones and joins them by track the same way (`set_network_ll_beside`), else
dealt from nothing.

**After a market recompose** (notes/T-4640.md): when an edit opens new market packs so the market is composed again, a
solved part of the old composition whose 6 km zones are exactly those of a new cluster is kept through the local stage
(`spareParts`) and freed before the whole solve begins. The local solve freezes that old part while running the window
on the new composition, matching zones by their global ids. It never ends at the local stage (`ends` is false), so the
whole solve on the new composition always follows.

### A city edit ends at its local result

(notes/T-2188.md) An edit is an intercity one when, against the network the market part last solved on, it changes
what the market's trips pay (the fares, a line's own multiple or distance fare, a station's fare zone), switches a
line on or off at some level, adds or drops stops where the run between the unchanged stops either side is 20 minutes
or more (one far stop is enough; at a line's end, to that end), or moves a line's run time end to end by 3 minutes or
more in some period (`RUN_SHIFT_MIN`; a train-count edit's dwell and shared-track changes stay under it); any other
edit is a city edit. One that touches no population past the views' tolerance (more trains on a line at its most
trains an hour) ends at once with nothing solved. A worker whose edited clusters are all a city edit's says so in its
`plan` (`final`), and its local solve opens no window (the market stays frozen). Once every solving worker has said
so, the page sends `endLocal` instead of `whole`: each edited cluster keeps its local result as solved on the new
network (every population's periods solved locally marked `LOCAL`, the market read through the route nodes it last
solved on, mapped straight from that network to this one, so a line or stop gone for a moment and back still has its
long trips' riders), the solve's final goes at once, and the zones it did not touch keep their bubbles' sums. A worker
that solves nothing locally makes it `whole` as before. So a city edit's "calculating trips" ends with its local
result.

The lie: until a whole solve, the zones the edit did not touch and the market keep the loads they last solved, so they
do not react to the edit's crowding, and the market keeps its routes. A later local solve takes a period held from a
local solve as it is when its inputs are unchanged (`keptOf`); the whole solve's period keeping never does.

### The whole solve after an edit

After an edit (a solve without the round barrier) the clusters to solve go one after another, the zone in view's
first, then the city view's zone's, each to its last round. The zone in view's goes period after period (periods share
no rider, so the figures are the same): when no local result of the solve was shown (none solved, or a restarted
solve), each period sends its early result (`cluster.step`) and refines as in "Period by period" above, and the page
shows them as the local result's steps, a line priced at other fares than shown (a fare edit) keeping its shown
figures until the final. A zone of that cluster no shown solve covers (reached since, its bare copy's figures with no
rail: `solvedShown`) takes the preview in its own view, then each step's periods over the preview's others
(`fillNewZones`; never final, so a star waits). These views are marked as estimates, so the zone still needs figures
of its own and the focus pool takes it when it comes into view. Its bubbles stay those of its bare copy until the
focus pool shows figures for it or a final covers it.

Each cluster but the last is sent as soon as it is done, as one result per period with that cluster's figures alone
(`result.cluster`), and the page puts its lines, their stations, its zones' views and, if the market is in it, the
regional market's into the shown result at once. The network-wide totals wait for the solve's final: once every
cluster is done, the solve's result for every round is the final figures, read once (after an edit only the final is
shown, and new lines take round 0's). A cluster's network is set up only when its turn comes, so until then it still
holds the shown result's. A worker keeps the clusters of its last six networks, and answers a question about any of
them at once while the asked zone's cluster holds that network solved to its last round, whatever it is solving
meanwhile: a click in a zone whose cluster is kept, or already published, needs no wait. Questions about a published
cluster's zones go to its solve.

The top bar's faded split and "before your last change" speak only for a zone still being solved (`plan`,
`demandSolving`); the status tag shows while any solve runs, its step (`demandStep`) the local solve then the whole
one after an edit, the rounds with the barrier (docs/ui-panels.md "Status and busy tags").

### The idle refresh

The refresh is owed when a solve ends with a local result shown (a city edit's or a local refine's), with zones
waiting to go coarse ("Levels of detail"), or when a non-rough, non-refresh solve is refused twice for holes. It waits 2 minutes (`REFRESH_IDLE_MS`) after the last edit or that solve's
end, whichever came later. Showing a cached local result at load also starts that wait. With nothing waiting to be
solved and the game running (or "Recalculate trips while paused" on), the waiting zones open again coarse, and once
they have, the page solves the same network again (`refresh`): each cluster holding a period from a local solve or a
zone gone coarse is solved whole in those periods, never locally. It is quiet: no status, no clock cap, its figures
replacing the shown ones when it lands. An edit during it goes as during an edit's whole solve ("A solve runs to its
end" below: under 40% done it stops it, and its own solve is then whole, with no local stage; past that it waits for
the refresh, which then shows as a whole solve does).

### A solve runs to its end

(notes/T-1734.md) A solve runs to its end, a load's as an edit's: from when the page sends it until its final is
shown, a newer network (an edit, a zone opened or at another level) is held on the page, not sent, and goes the moment
that final shows, solved locally on top of it. An edit made before a load's solve is sent (its packs still opening)
joins it. The load's card and held clock go at the load's own figures, whether or not an edit waits. A solve of the
game before a load holds nothing (`versionBeforeGame`), nor does one that lost a solving worker, which may never end
(`dead`): the newest network goes once the pool is whole again and its packs are open. A changed border table sends it
at once. After an edit the one gap is those 8 s before `whole`: a network that arrives in them goes at once. One held
since before them (an edit made during the local solve) goes at the local result too while the first edit since a
whole solve last started was sent at most 60 s before (`LOCAL_CHAIN_MS`, notes/T-3616.md), and waits for the final
after that, so edits coming faster than a slow local solve never keep a whole solve from starting. For the first 10 s
of the local solve (`HOLD_QUIET_MS`) a network held behind it is taken to go at its local result: no zone is refined
aside and the time left counts no second solve; after that both as for any hold.

**A newer edit stops a whole solve under 40% done** (notes/T-3925.md): once a whole solve has started (`whole` sent,
no worker has a local stage, or a solve with the barrier: a load, a zone just reached), a network that differs from
its own (an edit; not a zone opened or at another level) is sent at once, cutting it short, while under 40% of it has
run (time since sent against that plus the time left: a solve with the barrier's by its pieces, known from the start,
`wholeLeft`; an edit's by its units, `unitsLeft`, and while that can't be told, it waits) and the solves one after
another without a final (`restartFrom`) began less than that solve's length ago. So building steadily a final still
lands within about two solves of the first edit. Past 40% the held edit's local result on top of that final shows its
lines sooner than a restarted solve would: the workers stop between population passes, as for any newer network, and
the cut solve has already put the edited cluster on its network, so the restarted solve has no local stage and its
lines and zones wait for its final. Its figures equal one solve of the newer network to the bit
(`checks/t3925-restart-solve.mjs`). The status tag's bar starts from 0 with each restarted solve (`solveRestarted`).
So building steadily, a whole solve lands about every local solve plus whole solve, and an edit made during one past
that point shows its figures when it has landed and the local solve on top is done. While a whole solve holds an edit,
only the focus pool works on it, on the zone in view (`refineAside`, "The zone in view aside" below).

Whether the game has had a whole solve is `gameSolved`, true from the last pass of its first one: the shown view gets
that final a little later, and an edit sent in between is still an edit's solve, not the load's again. Achievements,
stars and goals use the current network's whole final before any zone overlays (`settledDemand`).

### A solve with the barrier

At startup and for a zone just opened the clusters to solve go in two groups when there are two or more and the first
ranked zone's is one of them (the zone in view's, else the city view's, "The zone in view first" below; the city
view's first while the focus pool solves the zone in view): that cluster alone first, through every round, each round
sent as its own cluster result and shown where the solve's estimates are (a view of the cluster alone when nothing
else is shown, else only its final, put in as after an edit); then the other clusters together, round by round, whose
results are the solve's, with the first group's figures read from its populations. Each group counts its own rounds:
`go` names the group (`plan.ahead` tells the page which cluster is first), and a worker tells which group a question
means by its zone, so a question about a zone in the second group waits for that group's round and one about the first
group's zone after its final is answered at once. Otherwise all clusters step through the rounds together. The worker
adds cities up in the registry's order, never the order their packs opened in, so a network's figures are the same to
the bit however it was loaded. notes/T-326.md.

When a whole load shows estimates, each worker starts each group with the cities whose morning it owns, after the
holders agree which periods to keep. As soon as a city's commutes and outings have their morning, it estimates
the remaining periods from it, leaving kept periods alone. It sends the city's figures and bubble sums to the
page and drops the temporary periods before answering questions. If any estimate fails, the city waits for the
ordinary round. The morning itself counts as that city's first pass, so the worker skips it in round 0.

### Figures with a hole never replace finished ones

(notes/T-7606.md) They are never cached either. A worker reading out a period says so when a population it counts
holds no solve of it (`holeIn`: those riders would read as 0) or a total is not a number. The market's period another
worker solves is no hole, nor is a city that was solved and has no trips. The page also refuses a complete set of
periods in which a zone is in some and missing from others; one missing from all five is shown and counted on twstats.
A refused network is asked for again once with nothing kept (`fresh`: every cluster, every period). If that has a hole
too, the last finished figures stay, "calculating trips" ends and a waiting edit goes; the page counts that solve as
over, lets its workers run to its end (`go`) so nothing waits for their job, and schedules one quiet refresh 2 minutes
later if the refused solve was not itself a refresh (a twice-refused refresh owes no other). On a first load, with none of this
game's to keep, the solve goes on and shows what it has: whatever is missing or not a number counts and pays as 0
(`holeAsZero`), until a later solve. A hole in a rough solve waits for the whole solve that follows, one in the focus
pool ends the pool. Each solve with a hole sends twstats one line (`figuresHole`). A cached result with a total that
is not a number is a miss.

## The zone in view first

For a load showing estimates, the city in view at dispatch and then the other requested cities go first within
their cluster. The page collects the cities' morning estimates as they arrive, so panning to one already calculated
can show its trips and local bubble colors even while its worker calculates trips between cities. These estimates
have round -1 and no line or station figures. They never release the clock or the loading card. Each group's
first round replaces its own estimates, including their bubble sums. A newer load or edit supersedes any
pending estimates from an older solve.

(notes/T-1533.md) Every queue the zone in view passes through takes it first. Its pack downloads at high fetch
priority, ahead of the markets and the other zones (`ensure`, `stationsAhead`); each worker opens it ahead of the
packs waiting (`open.first`, and a `first` message moves it up when the view reaches a zone whose pack is already
queued); a worker opens city packs one at a time and market packs together after them, and the page sends a game's
market packs only once its city packs are in, since composing China's holds a worker for a minute; the aux worker
opens one pack at a time, so the bubbles' questions are answered in between. While a whole solve waits for packs still
downloading or opening, the zone in view, once open in its holders and with no figures yet, is solved alone with no
market (`solve.only`, a **rough solve**): it starts ahead of the opens waiting, which wait for its free-flow round,
and its rounds show as estimates (never final: the card, the held clock and the cache wait for the whole solve, whose
figures replace them): over the whole view while nothing final is shown, and over a final result in that zone's own
view alone, no line's figures (its riders per line are that one zone's, so a long line would read near zero). Behind
the loading card the main workers skip this estimate unless a cached result is showing. An estimate can fill a gap in
that result and let the card close sooner. After an edit the zone in view's cluster sends its free-flow round as soon
as it has it, which gives new lines their first figures without waiting for its last round, over a rough solve's or an
older preview's; only when a line is new or has other stops than the shown figures' solve gave it (`noPreview`).

**The city view's zone next** (notes/T-2453.md). A zone selected in the city view, when it is not the zone in view,
comes second in each of those queues: its pack downloads and opens right after the zone in view's (`firstZones`; a
`first` message when it is selected with its pack already queued), and a solve names it in `next`, so the worker
orders the clusters to solve the zone in view's, then its, then the rest, and with the barrier solves its cluster
alone first when the zone in view's needs no solving. **Its cluster goes ahead of the zone in view's** (`focused`)
when a solve with the barrier is sent while the focus pool (below) has the zone in view in hand, solving or shown: the
zone in view's figures come from the focus pool to its last round meanwhile, so a selected zone in another cluster (an
island, a country beside a big one) shows from its own cluster's rounds instead of waiting for all the rest. The
loading card and the held clock in this case wait for the focus pool's last round of the zone in view (or the solve's
`HOLD_ROUND` = 2, if sooner), as they go at the zone in view's cluster's `HOLD_ROUND` (two crowding rounds) otherwise,
while round 3 refines to the final in the background. While a load's other figures are shown (the focus pool's, the
game before's), each round of a cluster solved ahead that has it gives it that round's figures (`selectedRound`), and
the zone in view the same when no focus pool shows it (a small device, a focus pool that stopped); the cluster's lines
and other zones still wait for its final. Its trips by length (the city view's graph, `tripLengths`) are asked where
the views' questions go (`target`): while a solve with the barrier steps through the rounds, of the round after the
one shown for a zone with no settled figures, whatever version the view is of; of the focus pool for a zone shown from
it. A worker past a round answers nothing of it, so the page asks for the city view's zone at each round's start
(`lengthsAhead`) and hands the graph the round shown's answer when it opens on it; a round put in without the shown
version or round changing bumps `demandAskTurn`, and the graph and the top bar's hover ask again. A zone selected
while a solve runs reorders the opens at once, but the solve itself only from the next one.

**The focus pool** (`workers/demandFocus.ts`). The zone in view gets a pool on demand (except on a phone, tablet or
device of 4 GB or less, `smallDevice`, where its workers would be a few hundred MB more in a tab of about 2 GB): one
solving worker (`FOCUS_WORKERS`, `?focusWorkers=n` for more, never more than the main pool's), holding every period,
and no aux worker of its own. The questions an aux worker answers go to its first solving worker, between its
populations. It opens the zone in view's pack. Before the network arrives and while the loading card is up, only a
zone with cached figures (for questions) or with an edit held behind the load ("The zone in view aside") can request
this pool. None is started once a worker or a save has run out of memory in the page (`ranOut`). Once the card closes,
a viewed or selected zone needing figures can get its own solve. It runs like a rough solve (no market, the free-flow
round from one period, in parts where the pool has more than one worker, and estimates), but through every round and
the capacity fit, kept as solved (`solve.keep`). The main pool goes on solving and opening meanwhile, so the zone
takes about its own time, however big the save (notes/T-2045.md). Each round shows as the zone's figures and its
lines' (`onlyLines`): alone while nothing else is shown, else put in the shown result as a cluster solved ahead is,
and the load's own estimates keep them wherever the focus solve is as far on or done (`withFocus`). Its last round
ends that city's bar and wait (`focusZones`). Outside the hold, the load in hand counts only the viewed set, so other
zones and markets open in the background. The card and clock still follow the game load rules above.

**The city view's zone** (`focusTarget`). The pool solves the reached zone in view first, then a selected city that
has no figures or only an estimate. Moving the view can supersede the current solve. Questions about a zone shown from
the focus pool go to its workers (`ask`, `target`, `cellModes`). It holds at most three zones (`FOCUS_MAX_ZONES`),
oldest closed first. Figures survive eviction, and revisiting the zone reopens it for questions.

**With a cached result shown**, only zones covered by the cache keep its figures. For those zones the pool answers
questions from round 0 (`focusAsked`) until the main pool has a round of the zone. Other zones still get every focus
round, including when the cache arrives mid-solve. When neither view needs the pool, it finishes its current solve and
outstanding questions before closing (`retireFocus`). The main final replaces focus figures. A network change or
worker failure also ends the pool. The figures it shows leave out the regional market's longer trips and the riders
other zones put on shared lines, so the whole solve's final moves them a little (notes/T-2045.md); that solve itself
is untouched and its figures are the same to the bit.

**The zone in view aside** (`refineAside`). While a whole solve runs (`firm`), the zone in view gone fine waits for
that solve's final, which covers it coarse; an edit of the zone in view held behind that solve waits as long. (While a
load's card is up only the edit counts: levels wait for the card.) So a focus pool of one worker is started for that
zone alone (for a held edit, 1 s after the last edit, `REFINE_QUIET_MS`, so edits arriving together start it once),
solving it with the newest network (fine), each round shown as the zone's figures and bubbles, and as the figures of
lines the shown result has none at all for, or only an earlier round's or network's from this pool (new ones only; a
line whose stops changed keeps its shown figures, carried onto the new stops). Every other line and station keeps the
shown figures (`withZone`, `aside`): from the zone alone their riders read lower than the shown ones, a long line's by
far the most (notes/T-2793.md), whatever an edit held meanwhile did to them. Those figures stay over any solve that
covers the zone coarse or is of an older network, its final included, and the pool ends when a solve of the main pool
of that network shows the zone (its local result or final) or at a newer edit. They carry the same lie as during a
load; the main pool's solves are untouched. With nothing of the game shown yet they wait for the load's first figures
(`refineShown`).

**One period first**. A worker may solve several of the five periods, and on a big network each period's free flow
takes seconds. So in a rough solve, and in that free-flow round after an edit, a worker solves its first period and
estimates its others from it (`DemandApi::estimate`, `EverydayApi::estimate`, a few ms a population): the period's own
network and graph, the first period's mode choice, loads and places scaled by the two periods' trips (commutes by the
periods' shares, everyday trips purpose by purpose); the market, which has no estimate, is solved (accuracy:
notes/T-1538.md). After an edit the estimates go out as the preview, then the worker solves those periods, which
replaces them whole, so the cluster's rounds and final are the same to the bit. A rough solve crowds on from its
estimates, and is never kept for a whole solve to reuse.

While a solve steps through its rounds, the bubbles' sums for a day not sent with the round or for one purpose, which
only the live state holds, are asked of the next round and answered on reaching it, and bubbles overtaken by a newer
round still show while the zone has none.
