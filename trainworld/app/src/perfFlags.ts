// Measurement switches, for A/B runs of a check and for timing a part. Nothing sets them in play;
// without the parameters every check is false and the game runs its normal path. notes/T-045.md.
//
// `?perfOff=a,b` turns the named parts off. A name that is not listed here does nothing, but the demand
// cache's key holds the whole string, so any made-up name (`nocache`) makes the cache miss.
//
// Demand solve, each against the normal path (the check named in notes/T-045.md or the task's note):
//   estimate a worker's first figures wait for every one of its periods' free flow, none estimated
// (dev server: `window.twPerfOff`, the set of names, switches them in a running game, for paired runs in one game)
//
// Loading and memory:
//   keepSlack an idle demand worker well over its need restarts (and the network is solved again) with the pool not short of memory (T-4204)
//   focus    no focus pool: the zone in view is solved in the main pool with the rest of a load
//   `?focusWorkers=n` sets the focus pool's solving workers (default FOCUS_WORKERS).
//
// Drawing:
//   bays     every train stands at the end of its arrival track, one place a line end (before T-2980; `renderer.bays`)
//   fareHold a line's figures from a result that did not solve the regional market replace its shown ones whatever the fares (T-3303)
//
// The network diagram:
//   carryWasm  the carry on the rubber sheet solved in JavaScript, not WASM (the same drawing, slower; T-2589)

const q = new URLSearchParams(location.search);
const off = new Set((q.get("perfOff") ?? "").split(",").filter(Boolean));
if (import.meta.env.DEV) (globalThis as { twPerfOff?: Set<string> }).twPerfOff = off;

export const perfOff = (part: "keepSlack" | "estimate" | "bays" | "focus" | "carryWasm" | "fareHold") => off.has(part);
