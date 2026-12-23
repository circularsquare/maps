// Opt-in diagnostics (?diagnostics=1, game/freezeTrace.ts, notes/T-4206.md): the demand side of an edit's wait.
// A sampler reads the pool's own bookkeeping four times a second and logs boundaries only (a pass sent, its local
// stage ended, shown, its whole solve began, its final, a zone's pack asked, downloaded, open, closed, a level change,
// a change of the "calculating trips" state, a demand cache read or write). Times are epoch ms, the clock every recorder entry uses. The pool's
// code carries two one-line calls (startDemand, workerDied); nothing here changes what it does.
import { cityBubbles } from "../game/cityBubbles";
import { activeCity } from "../game/cities";
import { demandHeld, demandScope, demandStep, demandUpdating, demandView, editHeld, editsSettling } from "../game/demand";
import { setDemandSnapshot, snapshotWhy, trace } from "../game/freezeTrace";
import { loadProgress, zoneLoads, zoneSteps } from "../game/loading";
import { STAGE_TEXT } from "../game/loadBar";
import type { DemandClient } from "./demandClient";
import { netDigest, netDiff, type NetDigest } from "./netDigest";

const epoch = (ms: number | undefined) => (ms === undefined ? undefined : Math.round(performance.timeOrigin + ms));
const MARKET = "market:";
let restartSince = false;

/** A one-off boundary the sampler cannot see (a worker restart and why). */
export function demandNote(event: string, detail: Record<string, unknown>) {
  if (event === "worker-restart") restartSince = true;
  trace("dm-" + event, { t: epoch(performance.now()), ...detail });
}

type Solve = Record<string, any>;
const MILESTONES: [string, string][] = [["firstAt", "dm-estimate"], ["earlyAt", "dm-early-lines"], ["localEndAt", "dm-local-end"],
  ["localShownAt", "dm-local-shown"], ["wholeAt", "dm-whole-start"], ["heldFrom", "dm-held"], ["refinedAt", "dm-final"]];

function why(s: Solve, afterRestart: boolean) {
  if (s.rough) return "rough solve of the zone in view while packs open";
  if (afterRestart) return "after a worker restart";
  if (s.barrier && s.newZones) return "zone opened";
  if (s.barrier) return "load or first figures";
  return "edit";
}
const brief = (s: Solve) => ({ version: s.version, kind: s.rough ? "rough" : s.barrier ? "whole" : "edit", zones: s.cities?.length, markets: s.markets?.length,
  arrived: epoch(s.arrivedAt), sent: epoch(s.sentAt), local: epoch(s.localEndAt), shown: epoch(s.localShownAt), whole: epoch(s.wholeAt), final: epoch(s.refinedAt),
  cutAfterMs: s.cutAfter, memMB: (s.memBytes ?? []).map((b: number) => Math.round(b / 1048576)) });

/** a share as whole tens of percent, so a bar's creep is not logged */
const tenths = (pct: number | null | undefined) => (pct === null || pct === undefined || !Number.isFinite(pct) ? null : Math.floor(pct / 10) * 10);

/** T-4359: the load in hand (`job`): its cities, the solve it waits for against the newest, whether its packs are all in,
 * whether it is a game's load, its stage and bar */
function loadOf(client: DemandClient) {
  const j = client.bars.job, p = loadProgress.peek();
  if (!j) return null;
  return { cities: j.cities.slice(0, 8), n: j.cities.length, items: j.items.length, waitsFor: j.version ?? null, newest: client.cur?.version ?? null,
    packsIn: !!p && p.step === STAGE_TEXT.demand, game: j.wait !== null, step: p?.step ?? null, pct: tenths(p ? p.fraction * 100 : null) };
}

/** T-4359: the status tag's words and bar, the loading card's, and the zones' bars (zone, bar, stage), as the player sees them;
 * T-7552: the zone in view, how far its bubbles are drawn, which question of theirs is out and which last came back empty */
function shownOf() {
  const tag = document.querySelector(".status-tag"), card = document.querySelector(".loading-card");
  const pct = (el: Element | null | undefined) => tenths(el ? Number(el.querySelector("[role=progressbar]")?.getAttribute("aria-valuenow")) : null);
  const steps = zoneSteps.peek();
  const zone = activeCity.peek(), b = cityBubbles.get(zone);
  return { zone, bubbles: b?.drawn() ?? "none", asking: b?.asking() ?? null, empty: b?.empty ?? null, hidden: document.hidden, tag: tag?.querySelector(".demand-busy")?.textContent ?? null, tagPct: pct(tag), card: card?.querySelector(".big")?.textContent ?? null, cardPct: pct(card),
    zones: [...zoneLoads.peek()].slice(0, 6).map(([id, f]) => `${id} ${tenths(f * 100)} ${steps.get(id)?.step ?? ""}`) };
}

export function startDemandTrace(client: DemandClient) {
  const solves = new WeakMap<object, Set<string>>();
  const loads = new WeakMap<object, number>();
  let levels = new Map<string, number>();
  const cacheSeen = new WeakMap<object, string>();
  let waiting: unknown = null, state = "", load = "", tag = "";
  const sample = () => {
    const now = performance.now();
    const w = client.waiting;
    if (w && w !== waiting) {
      const need: Set<string> | null = client.packs.solveNeed(w.svc);
      trace("dm-waiting", { t: epoch(w.arrivedAt), missing: need ? [...need].filter((id) => !client.packs.opened.has(id)).slice(0, 12) : null });
    }
    waiting = w;
    for (const s of client.log as Solve[]) {
      let done = solves.get(s);
      if (!done) {
        solves.set(s, done = new Set());
        trace("dm-pass", { t: epoch(s.sentAt), ...brief(s), why: why(s, restartSince), chainFrom: epoch(s.chainFrom), restartFrom: epoch(s.restartFrom) });
        restartSince = false;
      }
      for (const [key, name] of MILESTONES) if (s[key] !== undefined && !done.has(key)) {
        done.add(key);
        trace(name, { t: epoch(s[key]), version: s.version, ...(key === "refinedAt" ? { memMB: brief(s).memMB } : {}) });
      }
      if (s.cutAfter !== undefined && !done.has("cut")) { done.add("cut"); trace("dm-stopped", { t: epoch(now), version: s.version, ranMs: s.cutAfter }); }
    }
    let marketMask = [0, 0, 0, 0];
    for (const l of client.start.loads as { item: string; requestedAt: number; downloadedAt?: number; openedAt?: number; closedAt?: number; bare?: boolean }[]) {
      const had = loads.get(l) ?? 0;
      const has = 1 | (l.downloadedAt !== undefined ? 2 : 0) | (l.openedAt !== undefined ? 4 : 0) | (l.closedAt !== undefined ? 8 : 0);
      if (has === had) continue;
      loads.set(l, has);
      const at = [l.requestedAt, l.downloadedAt, l.openedAt, l.closedAt];
      for (let b = 0; b < 4; b++) if ((has & ~had) & (1 << b)) {
        if (l.item.startsWith(MARKET)) marketMask[b]++;
        else trace("dm-zone", { t: epoch(at[b]), zone: l.item, ev: ["asked", "downloaded", "open", "closed"][b], bare: l.bare ? 1 : undefined });
      }
    }
    if (marketMask.some(Boolean)) { const [asked, downloaded, open, closed] = marketMask; trace("dm-market-packs", { t: epoch(now), asked, downloaded, open, closed }); }
    const lv = client.levels.levelPosted;
    for (const [zone, level] of lv) if (levels.get(zone) !== level) trace("dm-level", { t: epoch(now), zone, level: level === 0 ? "fine" : "coarse", from: levels.has(zone) ? (levels.get(zone) === 0 ? "fine" : "coarse") : undefined });
    levels = new Map(lv);
    // T-4585: each demand cache read once settled (why it missed, or when it showed) and each write (or why none was made)
    for (const c of [...client.cacheLogs, client.cacheLog]) {
      if (!c || (!c.miss && c.shownAt === undefined && !c.skip && !c.wrote)) continue;
      const k = JSON.stringify([c.miss, c.missWhy, c.standIn, c.shownAt, c.skip, c.wrote?.at]);
      const seen = cacheSeen.get(c);
      if (seen === k) continue;
      cacheSeen.set(c, k);
      // (a read's own time; what a read's log gains later, its write or why none was made, when it is seen)
      trace("dm-cache", { t: epoch(seen === undefined ? c.at : now), ahead: c.ahead ? 1 : undefined, readMs: c.readMs === undefined ? undefined : Math.round(c.readMs), miss: c.miss, missWhy: c.missWhy, standIn: c.standIn, shown: epoch(c.shownAt), skip: c.skip,
        wrote: c.wrote && { t: epoch(c.wrote.at), ok: c.wrote.ok, MB: Math.round(c.wrote.bytes / 104857.6) / 10, ahead: c.wrote.ahead ? 1 : undefined } });
    }
    const view = demandView.peek();
    const st = { calculating: demandUpdating.peek(), step: demandStep.peek().done + "/" + demandStep.peek().of, scope: demandScope.peek(),
      heldBehindFinal: !!editHeld.peek(), editsSettling: editsSettling.peek(), pausedHold: demandHeld.peek(), networkWaiting: !!w,
      workersReady: client.memCtrl.isReady.size + "/" + client.workers.length, solving: client.computeN, replacing: client.respawn.size,
      shownVersion: view?.version, shownFinal: !!view?.final, newest: client.cur?.version };
    const text = JSON.stringify(st);
    if (text !== state) { state = text; trace("dm-state", { t: epoch(now), ...st }); }
    // T-4359: the load in hand (what the status tag's "Loading data" and the card describe) and what the tag and the zones'
    // bars show, their bars by tenths: a wait shown as a load is told apart from the calculation it waits on
    const l = loadOf(client);
    const lt = JSON.stringify(l);
    if (lt !== load) { load = lt; trace("dm-load", { t: epoch(now), ...(l ?? { none: true }) }); }
    const shown = shownOf();
    const sh = JSON.stringify(shown);
    if (sh !== tag) { tag = sh; trace("dm-tag", { t: epoch(now), ...shown }); }
  };
  // every network the clock sends, whether it changed anything demand reads (a train count does not: no pass follows),
  // and (T-4585) what sent it and what changed in it since the last network that changed (none after a game's load)
  let lastNet: NetDigest | null = null;
  const submit = client.submitNetwork.bind(client);
  client.submitNetwork = (snap) => {
    const key = client.lastKey, at = epoch(performance.now()), why = snapshotWhy;
    const out = submit(snap);
    const changed = client.lastKey !== key;
    let diff: Record<string, unknown> | null = null;
    const net = client.latest();
    if (changed && net) {
      try {
        const d = netDigest(net);
        if (lastNet && why !== "load" && why !== "start") diff = netDiff(lastNet, d);
        lastNet = d;
      } catch { /* diagnostics must not affect play */ }
    }
    trace("dm-network", { t: at, changed, why, ...(diff ? { diff } : {}) });
    return out;
  };
  setInterval(() => { try { sample(); } catch { /* diagnostics must not affect play */ } }, 250);
  setDemandSnapshot(() => ({ at: epoch(performance.now()), state: JSON.parse(state || "null"), workers: client.memory(), solving: client.computeN,
    zonesOpen: [...client.packs.opened].filter((i) => !i.startsWith(MARKET)).length, marketPacksOpen: [...client.packs.opened].filter((i) => i.startsWith(MARKET)).length,
    levels: Object.fromEntries(client.levels.levelPosted), recentPasses: (client.log as Solve[]).slice(-8).map(brief), load: loadOf(client), shown: shownOf() }));
}
