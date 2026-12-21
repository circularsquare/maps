// Measurement switches, for A/B runs of a check and for timing a part. Nothing sets them in play;
// without the parameters every check is false and the game runs its normal path. notes/T-045.md.
//
// `?perfOff=a,b` turns the named parts off. A name that is not listed here does nothing, but the demand
// cache's key holds the whole string, so any made-up name (`nocache`) makes the cache miss.
//
// Demand solve, each against the normal path (the check named in notes/T-045.md or the task's note):
//   clusters the workers solve the whole network as one, every population every time
//   periods  a cluster the workers solve re-solves every period, even those an edit did not touch
//   oneMarket  the market's zones count as one, so every network it reaches is one cluster (T-409)
//   reach    every city's demand solves on its whole cluster, not the stations it reaches
//   chunks   the regional market solves every zone pair, none sampled
//   noise    a cluster whose run times and trains an hour moved within noise is solved again, not kept
//   estimate a worker's first figures wait for every one of its periods' free flow, none estimated
//   localEnd (T-2188) a city edit's solve goes on from its local result to the whole solve, as for an intercity edit
//   refresh  (T-2188) no idle refresh: a city edit's local result stands until a whole solve comes for another reason
//   editAside (T-4220) a whole solve sends no snapshot of the figures on screen, so no edit made during it is solved aside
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
//   focus    no focus pool: the zone in view is solved in the main pool with the rest of a load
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
//   follow   every train on its own timetable, through the trains ahead (`renderer.follow`)
//   bays     every train stands at the end of its arrival track, one place a line end (before T-2980; `renderer.bays`)
//   fareHold a line's figures from a result that did not solve the regional market replace its shown ones whatever the fares (T-3303)
//   muteThin with a line picked, the other lines see-through at 55%, not thin and faded
//   bandGap  lines side by side touching, not a pixel apart
//
// The network diagram:
//   carryWasm  the carry on the rubber sheet solved in JavaScript, not WASM (the same drawing, slower; T-2589)
//   keepGl   each network's textures and stroke buffers made anew, its traffic marks and lanes worked out whole (before
//            T-4262; `renderer.keepGl`)

const q = new URLSearchParams(location.search);
const off = new Set((q.get("perfOff") ?? "").split(",").filter(Boolean));
if (import.meta.env.DEV) (globalThis as { twPerfOff?: Set<string> }).twPerfOff = off;

export const perfOff = (part: "clusters" | "periods" | "oneMarket" | "reach" | "chunks" | "close" | "cap" | "grow" | "keepSlack" | "cacheAhead" | "standIn" | "estimate" | "strokeCache" | "strokeCull" | "strokeLod" | "strokeGather" | "trainCull" | "stationCull" | "follow" | "bays" | "noise" | "focus" | "muteThin" | "bandGap" | "carryWasm" | "fareHold" | "steps" | "wholeSteps" | "preview" | "localEnd" | "refresh" | "editAside" | "keepGl" | "bubblesBare") => off.has(part);
