// Shared-world demand worker (T-116/T-117). Owns the zones' local commutes and
// the separate regional market. Each assigned period
// advances all populations from one frozen total load vector at every crowding round.
// Network messages supersede work between populations; queries require the same
// version AND refinement round across all this worker's periods; one marked `wait` about a round
// not reached yet is answered when it is (T-327).
//
// Packs open as they arrive (T-149): `init` starts the WASM (and may carry packs), each `open`
// adds city packs or the regional market. A solve covers the cities open when it starts.
//
// One worker of the pool has no periods (`aux`, T-119): it only sets the network up. It is never
// busy, so the questions that need no period's result (the cells, a bubble's commuters by mode
// from the sums it is handed) are answered at once, not after a busy worker's current pass.
//
// T-325: the aux worker also holds the zones no station reaches, opened `bare`: their commute and
// everyday layers on an empty network, solved once for every period with no rail. Their bubbles
// and city figures come from there; no solve covers them, and no solving worker opens them, except
// on a phone (T-4103, `bareToo`), whose one solving worker is the aux worker too and answers between populations.
//
// T-301: `close` frees packs (and the market) the page no longer needs; one the solve in hand
// covers goes when that solve ends.

import init, { airport_visitors, day_factors, demand_periods, everyday_warm_up, set_heap_step, wasm_memory_bytes } from "../wasm/demand/sim"; // demand only (T-051)
import demandWasmUrl from "../wasm/demand/sim_bg.wasm?url";
import { loadAttractions, setAttractions } from "../game/attractions";
import { initWasm, initWasmWithMax } from "./wasmInit";
import type { CorridorRows } from "../game/demand";
import type { FromDemand, ToDemand } from "./demandProtocol";
import type { AsideAnswer } from "./demandShown";
import { attractionsArrive, attractionsSent, bumpCloseEpoch, closeEpoch, closePacks, openPacks, openQueue, openQueued, putAttractions, roughReady, warmUp } from "./demandWorkerPacks";
import { askCorridorsAgain, rowsFor } from "./demandWorkerMarket";
import { query } from "./demandWorkerQuery";
import { holdSnap, planAside } from "./demandWorkerAside";
import { run } from "./demandWorkerSolve";
import { busy, dead, deal, endLocalGo, factsIn, failed, goAllows, heap, inbox, marketPacks, mine, oomNow, oomPanic, panicNow, pending, putAux, putBareToo, putBordersWanted, putDealt, putEndLocalGo, putExactSums, putGo, putGroupMasks, putMarketRows, putMine, putMkt, putOomPanic, putPanicInSolve, putPending, putReverseSums, putShareMarkets, putStallInSolve, putStarted, putViewDay, putViewZones, putWholeEarly, putWholeGo, sendMessage, started, wake, wholeEarly, wholeGo, zonesIn } from "./demandWorkerState";

/** init and open in arrival order, each after the one before (T-149: packs arrive one by one) */
let opening: Promise<void> = Promise.resolve();

/** A rough solve starts as soon as its zones are open here, ahead of the opens still waiting. */
function startRough() {
  if (pending?.only && started && !busy && !dead && roughReady(pending)) void run();
}

onmessage = (e: MessageEvent<ToDemand>) => {
  const msg = e.data;
  if (dead) return;
  if (msg.kind === "init") {
    opening = opening.then(async () => {
      try {
        const t0 = performance.now();
        const [maxMemBytes, rows] = await Promise.all([
          msg.maxMemory
            ? initWasmWithMax(demandWasmUrl, msg.maxMemory, (module_or_path) => init({ module_or_path }), "demand worker").then((r) => r.maxBytes) // i18n-ignore
            : initWasm(() => init(), "demand worker").then(() => undefined), // i18n-ignore
          msg.attractionsFollow ? attractionsSent : loadAttractions(),
        ]);
        putAttractions(rows);
        if (msg.heapStep) set_heap_step(msg.heapStep);
        const t1 = performance.now();
        putAux(!!msg.aux);
        putBareToo(!!msg.bareToo);
        putMine(msg.periods);
        putMkt(msg.markets ?? mine);
        putShareMarkets(!!msg.share);
        putExactSums(!!msg.exactSum);
        putReverseSums(!!msg.reverseSums);
        putGroupMasks((msg.groups ?? []).map((g) => g.reduce((m, q) => m | (1 << q), 0)));
        // T-173: one worker opens a small synthetic everyday layer first, so the browser has
        // optimised that code before the real cities open in every worker at once
        // (150: 22,500 cells, 900 zones; about 150 ms, mostly while the packs download)
        const everydayWarmMs = msg.warmEveryday ? everyday_warm_up(150) : 0;
        if (msg.rows && !marketPacks) putMarketRows(msg.rows);
        const cityInfo = openPacks(msg.packs, msg.intercity);
        const t2 = performance.now();
        const warmMs = warmUp() + everydayWarmMs;
        putStarted(true);
        sendMessage({ kind: "ready", cityInfo, wasmMs: t1 - t0, openMs: t2 - t1, warmMs, periods: Array.from(demand_periods()), days: Array.from(day_factors()), airportVisitors: airport_visitors(), memBytes: wasm_memory_bytes(), ...(maxMemBytes !== undefined ? { maxMemBytes } : {}), heap: heap() });
      } catch (err) {
        failed(err);
      }
    });
  } else if (msg.kind === "open") {
    // T-149: packs arrive one by one, the viewed city's first; a worker busy solving opens them
    // between populations (its job keeps the cities it started with); T-889: those waiting together
    // open together
    const epoch = closeEpoch;
    // T-1533: the zone in view's pack goes ahead of the opens waiting since the last close
    let at = openQueue.length;
    if (msg.first) while (at > 0 && openQueue[at - 1].epoch === epoch && !openQueue[at - 1].msg.first) at--;
    openQueue.splice(at, 0, { msg, epoch });
    opening = opening.then(() => openQueued(epoch, startRough));
  } else if (msg.kind === "close") {
    bumpCloseEpoch();
    // in the opening chain, so a close and a reopen of the same pack keep their order
    opening = opening.then(() => {
      if (!started || dead) return;
      try { closePacks(msg); } catch (err) { failed(err); }
    });
  } else if (msg.kind === "solve") {
    // (T-4220: a side job's snapshot is held as it comes, though a newer job may supersede the side job)
    if (msg.aside?.shown) holdSnap(msg.aside.gen, msg.aside.shown);
    const job = msg.aside?.shown ? { ...msg, aside: { gen: msg.aside.gen, cities: msg.aside.cities } } : msg;
    // (T-4297: a side job this supersedes before it began still answers, so the page is not left waiting for it)
    if (pending?.aside) sendMessage({ kind: "asideDone", version: pending.version, gen: pending.aside.gen, plan: { fresh: [], clusters: [], periods: [], ms: null, planMs: 0 }, ms: 0, stale: true });
    // (a `freshParts` not yet taken up carries over to the solve that supersedes it)
    putPending(pending?.freshParts && !job.freshParts ? { ...job, freshParts: true } : job);
    if (!msg.aside) putBordersWanted(msg.net.borders ?? "");
    wake?.();
    if (msg.only) startRough();
    else void opening.then(() => { if (started && !busy) run(); });
  } else if (msg.kind === "whole") {
    putWholeGo(Math.max(wholeGo, msg.version));
    if (msg.early) putWholeEarly(Math.max(wholeEarly, msg.version));
    wake?.();
  } else if (msg.kind === "endLocal") {
    putEndLocalGo(Math.max(endLocalGo, msg.version));
    wake?.();
  } else if (msg.kind === "go") {
    const group = msg.group ?? 0;
    if (!goAllows(msg.version, group, msg.round)) putGo({ version: msg.version, group, round: msg.round });
    wake?.();
  } else if (msg.kind === "view") {
    putViewDay(msg.day);
    putViewZones(new Set(msg.zones));
  } else if (msg.kind === "first") {
    const i = openQueue.findIndex((q) => q.msg.packs.some((p) => p.id === msg.id));
    if (i > 0) {
      const [entry] = openQueue.splice(i, 1);
      entry.msg.first = true;
      let at = i;
      while (at > 0 && openQueue[at - 1].epoch === entry.epoch && !openQueue[at - 1].msg.first) at--;
      openQueue.splice(at, 0, entry);
    }
  } else if (msg.kind === "corridorsAgain") {
    askCorridorsAgain();
  } else if (msg.kind === "rows") {
    // T-2136: answered whatever is being solved (the rows depend on no network, period or round)
    let rows: CorridorRows | null = null;
    try { rows = started && !dead ? rowsFor(msg.key, msg.place) : null; } catch (err) { console.error("demand rows:", err); }
    const r = rows;
    postMessage({ kind: "rows", id: msg.id, rows: r } satisfies FromDemand, { transfer: r ? [r.at, r.from, r.to, r.longer, r.commute, r.air, r.car].map((a) => a.buffer as ArrayBuffer) : [] });
  } else if (msg.kind === "periods") {
    putDealt(msg);
    if (!busy) deal();
  } else if (msg.kind === "loads") {
    inbox.set(`${msg.version}:${msg.cluster}:${msg.period}:${msg.round}${msg.from === undefined ? "" : `:${msg.from}`}${msg.tag ? `:${msg.tag}` : ""}`, msg.loads);
    wake?.();
  } else if (msg.kind === "facts") {
    factsIn.set(`${msg.version}:${msg.key}:${msg.from}`, msg.data);
    for (const k of [...factsIn.keys()]) if (Number(k.slice(0, k.indexOf(":"))) < msg.version) factsIn.delete(k);
    wake?.();
  } else if (msg.kind === "aside") {
    // T-4220 stage 3: planned at once, between a solve's populations if one runs here (it reads none of its state)
    let plan: AsideAnswer;
    try {
      if (msg.shown) holdSnap(msg.gen, msg.shown);
      plan = planAside(msg).answer;
    } catch (err) { failed(err); return; }
    sendMessage({ kind: "asidePlan", version: msg.version, gen: msg.gen, plan });
  } else if (msg.kind === "zones") {
    zonesIn.set(msg.version, msg.zones);
    for (const v of zonesIn.keys()) if (v < msg.version) zonesIn.delete(v);
    wake?.();
  } else if (msg.kind === "attractions") {
    setAttractions(msg.rows);
    attractionsArrive(msg.rows);
  } else if (msg.kind === "debugPanic") {
    if (!import.meta.env.DEV) return;
    putOomPanic(!!msg.oom);
    if (msg.when === "stall") putStallInSolve(true);
    else if (msg.when === "solve") putPanicInSolve(true);
    else if (oomPanic) oomNow();
    else try { panicNow(); } catch (err) { failed(err); }
  } else {
    query(msg);
  }
};
