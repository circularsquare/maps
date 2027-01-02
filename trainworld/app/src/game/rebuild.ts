// T-3059: rebuilding constructed track in place. The Select tool's pick of built pieces gets a level and a
// track type to choose, a Rebuild button and a question; the track model (`TrackApi::rebuild_quote`,
// `rebuild_pieces`) changes the same edges and stations to the new settings, so lines and names stay, and
// charges the full price of what changed. The pieces it would refuse are named in the quote and drawn in red
// on the map (map/blueprintBox.ts) before anything is spent. Main thread only, not saved.

import { computed, effect, signal, untracked } from "@preact/signals";
import { queryClock, retryPrice, SKIPPED_QUERY } from "../workers/clockClient";
import { quoteTick, refreshPrices } from "./quotes";
import { hasRebuildQuote } from "../workers/protocolEdits";
import { distance, levelLabel, money } from "./format";
import { bpPicked, followTakenOut, partlyPicked, pickedState, trackMasks, typeFits } from "./blueprintPick";
import type { OneTrack } from "../map/trackPick";
import { heightRunLength, noteHeight } from "./deleteHint";
import type { Level } from "./types";
import { edit, say, world } from "./world";
import { ahead, setPreview } from "./pending";
import type { EdgeLook } from "../workers/protocol";
import { ask, tool } from "./ui";
import { modeShown } from "./modes";
import { describeIssues, refusalSpec } from "./issues";
import { partMask, REBUILD_TO, rebuildCode, rebuildSpec, type RebuildKind } from "./trackKinds";
import { edgeOf } from "./worldDiff";
import { t, tList } from "../i18n";

export type { RebuildKind } from "./trackKinds";

/** The level and track type chosen for the built pick; null keeps what the pieces have. */
export const rebuildLevel = signal<Level | null>(null);
export const rebuildKind = signal<RebuildKind | null>(null);

export interface RebuildQuote {
  /** what it would cost, US$M: the full price of what changes, built new */
  price: number;
  /** the edges and stations that change */
  changed: number[];
  stations: number;
  /** picked edges the track model would refuse */
  refused: number[];
  /** T-5439: why picked pieces keep what they have, in words ("" for no such reason) */
  why: string;
  /** T-3241: track outside the pick that the ramps of the stations at its ends take: the edge, the node the
   * change starts at, and how far along the edge it reaches, m */
  beyond: { edge: number; from: number; m: number }[];
  /** T-3060: how the changed edges look once rebuilt, for the preview on the map */
  looks: Map<number, EdgeLook>;
  /** T-4181: the world version and the pick and choices it was worked out for */
  v: number;
  for: string;
}

/** The quote for the pick and choices now; null with nothing chosen, or while it is being worked out. */
export const rebuildQuote = signal<RebuildQuote | null>(null);

const version = computed(() => world.value?.version);

/** What to rebuild (built pieces and stations) and what to: the selection bar's pick and choices. A null choice
 * keeps what the pieces have. */
export interface RebuildTarget { edges: number[]; stations: number[]; tracks?: OneTrack[] }
export interface RebuildChoice { level: Level | null; kind: RebuildKind | null }

const opOf = (p: RebuildTarget, c: RebuildChoice) => {
  const tracks = trackMasks(p.tracks, p.edges);
  return { edges: p.edges, stations: p.stations, level: c.level, kind: c.kind ? rebuildCode(c.kind) : 0, ...(tracks ? { tracks } : {}) };
};

/** The sim's looks are a piece's: on one with only some tracks picked, the chosen type is theirs alone, and the piece
 * keeps its track count until they are taken out. */
function onPicked(looks: Map<number, EdgeLook>, { edges, kind, tracks }: ReturnType<typeof opOf>) {
  const w = world.peek();
  tracks?.forEach((mask, k) => {
    const e = w && edgeOf(w, edges[k]), look = looks.get(edges[k]);
    const slots = e ? partMask(mask, e.tracks) : undefined;
    if (e && slots !== undefined && look && kind) looks.set(edges[k], { ...look, tracks: e.tracks, kind: rebuildSpec(kind).id, slots });
  });
  return looks;
}

/** The track model's quote for rebuilding `p` to `c`; null when the clock has no answer. */
export async function fetchRebuildQuote(p: RebuildTarget, c: RebuildChoice, live?: () => boolean): Promise<RebuildQuote | null> {
  const v = world.peek()?.version ?? -1, op = opOf(p, c);
  const answer = await queryClock({ what: "rebuildQuote", ...op, asker: rebuildQuote }, false, live);
  if (answer === SKIPPED_QUERY) retryPrice(refreshPrices);
  if (!hasRebuildQuote(answer)) return null;
  const d = answer.subarray(1, 1 + answer[0]);
  const nLooks = answer[answer.length - 1], looksAt = answer.length - 1 - nLooks;
  const kinds = String.fromCharCode(...answer.subarray(1 + answer[0], looksAt)).split("\n").filter(Boolean);
  const looks = onPicked(looksOf(answer.subarray(looksAt, looksAt + nLooks)), op);
  const changedAt = 4 + d[3], end = changedAt + d[1];
  const refused = Array.from(d.subarray(4, changedAt), Number);
  const beyond: RebuildQuote["beyond"] = [];
  for (let k = end; k + 2 < d.length; k += 3) beyond.push({ edge: d[k], from: d[k + 1], m: d[k + 2] });
  const spec = refusalSpec({ op: "rebuild", ...op });
  return {
    price: d[0],
    changed: Array.from(d.subarray(changedAt, end), Number),
    stations: d[2],
    refused,
    // worded when read, so the kept quote follows the language
    get why() { return kinds.length ? describeIssues(kinds, undefined, false, spec) : ""; },
    beyond,
    looks,
    v,
    for: JSON.stringify(op),
  };
}

/** The edge looks of `rebuild_quote_looks`: id, track type, track count, lowest and highest level each. A level is drawn only
 * where the edge stays on one (a ramp's slope has no look of its own, as an applied edit's word, workers/clockWordPieces.ts). */
function looksOf(d: ArrayLike<number>): Map<number, EdgeLook> {
  const out = new Map<number, EdgeLook>();
  for (let k = 0; k + 4 < d.length; k += 5) {
    const look: EdgeLook = { kind: d[k + 1] as EdgeLook["kind"], tracks: d[k + 2] };
    if (d[k + 3] === d[k + 4]) look.level = [d[k + 3], d[k + 4]];
    out.set(d[k], look);
  }
  return out;
}

const barChoice = (): RebuildChoice => ({ level: rebuildLevel.peek(), kind: rebuildKind.peek() });

/** Whether the selection bar offers the kind: shown as a mode, or the pick holds some of it. */
export const kindOffered = (k: RebuildKind) => k === "regular" || pickedState.value.kinds.has(k) || modeShown(k);

// T-3746: a pick that shares nothing with the last (a click on other track) starts with nothing chosen; one
// grown or cut by Shift+click keeps the choices
let lastPick = new Set<number>();
effect(() => {
  if (rebuildKind.value && !kindOffered(rebuildKind.value)) rebuildKind.value = null;
});
// Shift+click can add track that can't go as low as the chosen level
effect(() => {
  const l = rebuildLevel.value;
  if (l !== null && l < pickedState.value.lowest) rebuildLevel.value = null;
});

effect(() => {
  const p = bpPicked.value;
  const now = new Set([...p.edges, ...p.stations.map((s) => -1 - s)]);
  if (![...now].some((id) => lastPick.has(id))) rebuildLevel.value = rebuildKind.value = null;
  lastPick = now;
});

let seq = 0;
effect(() => {
  const p = bpPicked.value, level = rebuildLevel.value, kind = rebuildKind.value;
  version.value;
  quoteTick.value;
  const mine = ++seq;
  rebuildQuote.value = null;
  // (a choice made before the pick narrowed to part of a piece, which the pick no longer takes, is dropped with its
  // preview)
  const w = world.peek();
  if (p.built && w && partlyPicked(w, p)) {
    const unfit = kind !== null && !typeFits(kind, pickedState.peek());
    if (level !== null || unfit) {
      rebuildLevel.value = null;
      if (unfit) rebuildKind.value = null;
      return;
    }
  }
  if (!p.built || (level === null && kind === null)) {
    if (!p.built) rebuildLevel.value = rebuildKind.value = null;
    return;
  }
  const live = () => mine === seq;
  void fetchRebuildQuote(p, { level, kind }, live).then((q) => {
    if (live() && q) rebuildQuote.value = q;
  });
});

// T-3060: the pick drawn as it would be rebuilt, while the choices are made; gone with the quote, a pick left, or the tool
effect(() => {
  const q = rebuildQuote.value;
  const looks = q && tool.value === "blueprint" ? q.looks : null;
  untracked(() => setPreview(looks));
});

/** What the pick would become, in words: "level +1 and high-speed track". */
export function rebuildTo(level: Level | null, kind: RebuildKind | null): string {
  return tList([
    level === null ? "" : t("blueprintPick.levelTo", { level: levelLabel(level) }),
    kind === null ? "" : t(REBUILD_TO[kind]),
  ].filter(Boolean));
}

/** The length of the edges in `ids`, m. */
export function lengthOf(ids: number[]): number {
  const w = world.peek();
  if (!w) return 0;
  const set = new Set(ids);
  return w.edges.reduce((s, e) => s + (set.has(e.id) ? e.lengthM : 0), 0);
}

export function quoteLength(q: RebuildQuote): number {
  return lengthOf(q.changed) + q.beyond.reduce((s, b) => s + b.m, 0);
}

/** The Rebuild button's hover: the length and what it becomes, the price, and how many of the `n` picked
 * pieces and stations cannot change. */
export function rebuildTipFor(q: RebuildQuote | null, c: RebuildChoice, n: number): string {
  if (!q) return t("rebuild.pickTip");
  if (!q.changed.length && !q.stations) return q.refused.length ? [t("rebuild.cantChange", { all: true, one: n === 1, n: q.refused.length, total: n }), q.why].filter(Boolean).join("\n") : t("rebuild.pickTip");
  return [
    t("rebuild.tip", { length: distance(quoteLength(q)), to: rebuildTo(c.level, c.kind) }),
    money(q.price * 1e6),
    ...(q.refused.length ? [t("rebuild.cantChange", { all: false, one: false, n: q.refused.length, total: n }), q.why] : []),
  ].filter(Boolean).join("\n");
}

/** The Select bar's Rebuild hover, for its pick and choices. */
export function rebuildTip(q: RebuildQuote | null): string {
  const s = pickedState.peek();
  return rebuildTipFor(q, barChoice(), s.edges + s.stations);
}

/** Whether a Rebuild button for quote `q` does anything: it asks, or says why nothing can change. */
export const canRebuild = (q: RebuildQuote | null) => !!q && (q.changed.length > 0 || q.stations > 0 || q.refused.length > 0);

/** Ask, then rebuild the pick. A short purse, or terrain not loaded, is explained by the refusal; so
 * is a pick none of which can change, which is not asked about. */
export function rebuildPicked() {
  const p = bpPicked.peek();
  if (!p.built) return;
  rebuildPieces(p, barChoice(), rebuildQuote.peek(), () => { rebuildLevel.value = rebuildKind.value = null; });
}

/** Ask, then rebuild `p` to `c` as quoted by `q`; `done` runs once the rebuild has gone through. */
export function rebuildPieces(p: RebuildTarget, c: RebuildChoice, q: RebuildQuote | null, done?: () => void) {
  if (!q || !canRebuild(q)) return;
  const { level, kind } = c;
  if (!q.changed.length && !q.stations) {
    void edit({ op: "rebuild", ...opOf(p, c) }).then((a) => {
      if (!a.ok && !a.issues.length) say(t("rebuild.none"), true);
    });
    return;
  }
  const n = p.edges.length + p.stations.length, to = rebuildTo(level, kind);
  const what = tList([
    q.changed.length ? t("blueprintPick.trackOf", { length: distance(quoteLength(q)), built: true }) : "",
    q.stations ? t("blueprintPick.stationsPicked", { n: q.stations, built: true }) : "",
  ].filter(Boolean));
  const go = async () => {
    ask.value = null;
    const row = heightRunLength();
    // Only a quote for the current world and choices can be drawn and charged at the click.
    const op = opOf(p, c), fresh = q.v === world.peek()?.version && q.for === JSON.stringify(op);
    const edges = new Map<number, EdgeLook>();
    for (const id of q.changed) { const l = q.looks.get(id); if (l) edges.set(id, l); }
    const shown = fresh ? ahead({ cost: q.price, ...(edges.size ? { edges } : {}) }) : null;
    const send = () => edit({ op: "rebuild", ...op });
    const a = await (shown ? shown.send(send) : send());
    if (!a.ok) {
      if (!a.issues.length) say(t("rebuild.none"), true);
      return;
    }
    followTakenOut(p, a.takenOut);
    done?.();
    const skipped = a.skipped ?? 0;
    if (level !== null && skipped < n) noteHeight(row, n);
    say(skipped ? t("rebuild.doneSome", { done: n - skipped, n, to, skipped }) : t("rebuild.done", { n, to }));
  };
  ask.value = {
    text: t("rebuild.question", { some: q.refused.length > 0, what, to, price: money(q.price * 1e6), n: q.refused.length, total: n }),
    yes: t("rebuild.yes"),
    no: t("rebuild.no"),
    run: () => void go(),
  };
}
