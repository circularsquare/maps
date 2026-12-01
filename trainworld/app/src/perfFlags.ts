// Measurement switches, for A/B runs of a check and for timing a part. Nothing sets them in play;
// without the parameters every check is false and the game runs its normal path. notes/T-045.md.
//
// `?perfOff=a,b` turns the named parts off. A name that is not listed here does nothing, but the demand
// cache's key holds the whole string, so any made-up name (`nocache`) makes the cache miss.
//
// Parts skipped, to time what is left:
//   labels   station name DOM labels (not placed, box hidden)
//   shadow   the invisible symbol layer of station names
//   hover    hover picking on mousemove
//   clock    the top bar's day and time (renders once, never again)
//   overlay  the overlay's WebGL draw (the clock still ticks)
//   markers  capacity marker DOM tags
//   marks    the crossing, junction, ramp and portal marks
//   moving   nothing waits while the camera moves: placers, crowds, station life, live counts every frame
//   stillThrottle  redraw every frame while the clock runs, not only when something visible moves
//   roads    no road tiles go to the track model, so no road crossings are counted or priced
//
// Demand solve, each against the normal path (the check named in notes/T-045.md or the task's note):
//   clusters the workers solve the whole network as one, every population every time
//   periods  a cluster the workers solve re-solves every period, even those an edit did not touch
//   oneMarket  the market's zones count as one, so every network it reaches is one cluster (T-409)
//   split    (T-3373 B) every solving worker holds every zone and the market, periods dealt by worker, f32 sums (the pool before T-3373 B)
//   reach    every city's demand solves on its whole cluster, not the stations it reaches
//   chunks   the regional market solves every zone pair, none sampled
//   farChunks the regional market deals a far trip's end zones in the same chunk at every distance (T-2641)
//   noise    a cluster whose run times and trains an hour moved within noise is solved again, not kept
//   estimate a worker's first figures wait for every one of its periods' free flow, none estimated
//   share    every market stays with its cities' worker
//   fans     demand has no ferry fans
//   alone    stations no line stops at are in demand's network
//   firm     an edit's solve is not run to its end when a newer network arrives
//   restart  (T-3925) a newer edit never stops an edit's whole solve part way: it waits for its final (with firm on)
//   localEnd (T-2188) a city edit's solve goes on from its local result to the whole solve, as for an intercity edit
//   refresh  (T-2188) no idle refresh: a city edit's local result stands until a whole solve comes for another reason
//   editAside (T-4220) a whole solve sends no snapshot of the figures on screen, so no edit made during it is solved aside
//   rough    no rough solve of the zone in view while the packs open
//   selected the zone the city view shows waits its turn in the queues, and its figures wait for its cluster's final
//   viewRound  the zone in view gets no figures from each round of a cluster solved ahead
//   lengths0 the city view's trip lengths are asked of the shown round, not of round 0 ahead of it
//   steps    a local result after an edit is shown once all its periods are in, not period by period (T-2624)
//   wholeSteps  an edit's whole solve of the zone in view's cluster goes round after round, its figures at its end (T-2624)
//   preview  an edit's solve with no new line or new stops still sends the zone in view's cluster's free-flow preview (T-2624)
// (dev server: `window.twPerfOff`, the set of names, switches them in a running game, for paired runs in one game)
//
// Loading and memory:
//   close    packs no longer needed never close
//   cap      the demand pool keeps its solving workers whatever their memory
//   grow     a demand pool cut for memory never adds workers back (T-1366)
//   keepSlack an idle demand worker well over its need restarts (and the network is solved again) with the pool not short of memory (T-4204)
//   cacheAhead  a loading save's cached demand result waits for its network, and the camera for its first state
//   standIn     T-4202, T-4586: no kept result of another demand code, worker count or market stands in at a load (the full load, as before)
//   cacheCard   a loaded game showing its cached demand result keeps its card and held clock until the fresh final (T-347)
//   splitAhead  the station bubbles' origins and transfers wait for the transfer pairs asked of the workers
//   zoneZoom zones load for viewing at any zoom, exact outlines from zoom 5, every outline redrawn on each change
//   focus    no focus pool: the zone in view is solved in the main pool with the rest of a load
//   focusAhead  the zone in view's cluster goes first even when the focus pool solves it, so the city view's zone waits
//   focusEnd the focus pool's workers stay until the load's final
//   focusAux the focus pool has an aux worker of its own
//   bubblesBare  a drawn zone reached since the solve shown, its bare copy closed, opens none again: its bubbles wait for
//            the solve that covers it (T-4501)
//   `?focusWorkers=n` sets the focus pool's solving workers (default FOCUS_WORKERS).
//
// Drawing (each also a field on the renderer, to switch live):
//   strokeCache  track and line strokes drawn every frame, not kept in a texture (`renderer.strokeCache`)
//   strokeCull   every stroke chunk drawn, also those off the view (`renderer.strokeCull`)
//   strokeLod    the full stroke sets at every zoom, not simplified copies (`renderer.strokeLod`)
//   strokeGather the visible strokes drawn range by range, not gathered into one buffer (`renderer.strokeGather`)
//   trainCull    every trip in the hour drawn, not culled to the view and gathered (`renderer.trainCull`)
//   stationCull  every station and platform drawn, not culled to the view and gathered (`renderer.stationCull`)
//   bands    lines sharing track drawn over each other, not side by side, whatever Settings says (`renderer.lineBands`)
//   follow   every train on its own timetable, through the trains ahead (`renderer.follow`)
//   crossWait  trains drawn through each other at flat crossings and crossing junction moves (`renderer.guard.crossings`)
//   bays     every train stands at the end of its arrival track, one place a line end (before T-2980; `renderer.bays`)
//   fareHold a line's figures from a result that did not solve the regional market replace its shown ones whatever the fares (T-3303)
//   singleWait  trains of opposite directions drawn through each other on single track (T-3202; `renderer.guard.singles`)
//   muteThin with a line picked, the other lines see-through at 55%, not thin and faded
//   bandGap  lines side by side touching, not a pixel apart
//   bandsSmooth  lines side by side move over short eases, not long S-curves, and order each ribbon on its own
//   bandsOrder   S-curves, but each ribbon ordered on its own
//   bandsPlace   a change's S-curve placed without fitting to a short run or moving to a merge just ahead
//   bandsHold    a ribbon whose tracks part for a while and rejoin is not held across the gap
//   bandsAlign   each line eases at a ribbon change where the ribbon's other lines do, not where its own track says
//
// The zoomed-out map (T-2748):
//   overviewCache  every zoom step makes the overview's points, their hover text and their spacing again
//
// The network diagram:
//   carryWasm  the carry on the rubber sheet solved in JavaScript, not WASM (the same drawing, slower; T-2589)
//   msaa     the network's canvas without multisampling at any pixel ratio (T-3497, to measure its memory)
//   keepGl   each network's textures and stroke buffers made anew, its traffic marks and lanes worked out whole (before
//            T-4262; `renderer.keepGl`)

const q = new URLSearchParams(location.search);
const off = new Set((q.get("perfOff") ?? "").split(",").filter(Boolean));
if (import.meta.env.DEV) (globalThis as { twPerfOff?: Set<string> }).twPerfOff = off;

export const perfOff = (part: "labels" | "shadow" | "hover" | "clock" | "overlay" | "markers" | "clusters" | "periods" | "split" | "oneMarket" | "reach" | "chunks" | "farChunks" | "close" | "marks" | "fans" | "zoneZoom" | "moving" | "cap" | "grow" | "keepSlack" | "rough" | "cacheAhead" | "cacheCard" | "standIn" | "estimate" | "splitAhead" | "strokeCache" | "strokeCull" | "strokeLod" | "strokeGather" | "trainCull" | "stationCull" | "bands" | "follow" | "crossWait" | "singleWait" | "bays" | "stillThrottle" | "share" | "noise" | "firm" | "restart" | "alone" | "focus" | "muteThin" | "bandsSmooth" | "bandsOrder" | "bandsPlace" | "bandsHold" | "bandsAlign" | "bandGap" | "roads" | "selected" | "viewRound" | "lengths0" | "focusAhead" | "focusEnd" | "focusAux" | "focusSelected" | "carryWasm" | "overviewCache" | "fareHold" | "msaa" | "steps" | "wholeSteps" | "preview" | "localEnd" | "refresh" | "editAside" | "keepGl" | "bubblesBare") => off.has(part);
/** how lines side by side are worked out (map/lineBands.ts `setBandMode`) */
export const bandTry = (): string => (perfOff("bandsSmooth") ? "" : (perfOff("bandsOrder") ? "smooth" : "smooth,order") + (perfOff("bandsPlace") ? "" : ",fit,snap") + (perfOff("bandsHold") ? "" : ",hold") + (perfOff("bandsAlign") ? "" : ",align"));
