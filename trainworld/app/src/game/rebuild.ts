// T-3059: rebuilding constructed track in place. The Select tool's pick of built pieces gets a level, a
// track type and a track count to choose, a Rebuild button and a question; the track model (`TrackApi::rebuild_quote`,
// `rebuild_pieces`) changes the same edges and stations to the new settings, so lines and names stay, and
// charges the full price of what changed (nothing for double track made single, T-3321). The pieces it would refuse are named in the quote and drawn in red
// on the map (map/blueprintBox.ts) before anything is spent. Main thread only, not saved.

import { computed, effect, signal, untracked } from "@preact/signals";
import { queryClock } from "../workers/clockClient";
import { distance, levelLabel, money } from "./format";
import { bpPicked, pickedState, pickNow, pickAfterCut, tracksToLabel } from "./blueprintPick";
import { partsOp, type PickPart } from "./pickParts";
import { heightRunLength, noteHeight } from "./deleteHint";
import type { Level } from "./types";
import { edit, say, world } from "./world";
import { ahead, setPreview } from "./pending";
import type { EdgeLook } from "../workers/protocol";
import { ask, tool } from "./ui";
import { modeShown } from "./modes";
import { describeIssues } from "./issues";
import { t, tList } from "../i18n";

export type RebuildKind = "regular" | "hsr" | "tram";

/** The level and track type chosen for the built pick; null keeps what the pieces have. */
export const rebuildLevel = signal<Level | null>(null);
export const rebuildKind = signal<RebuildKind | null>(null);
/** The track count chosen for the built pick (1..=16, T-5220); null keeps. */
export const rebuildTracks = signal<number | null>(null);

export interface RebuildQuote {
  /** what it would cost, US$M: the full price of what changes, built new */
  price: number;
  /** the edges and stations that change */
  changed: number[];
  stations: number;
  /** picked edges the track model would refuse */
  refused: number[];
  /** T-3321: why double track stays double, in words ("" for no such reason) */
  why: string;
  /** of those, the ones refused for their own sake, drawn red; the rest would only change family alone (T-3088) */
  red: number[];
  /** T-3241: track outside the pick that the ramps of the stations at its ends take: the edge, the node the
   * change starts at, and how far along the edge it reaches, m */
  beyond: { edge: number; from: number; m: number }[];
  /** T-3060: how the changed edges look once rebuilt, for the preview on the map */
  looks: Map<number, EdgeLook>;
  /** T-4181: the world version and the pick and choices it was worked out for */
  v: number;
  for: string;
  /** T-4608: with parts picked, the ids above are those after the parts are cut out of their pieces: each such id's
   * stretch of a piece now, m from its end a, with the nodes at its ends (`TrackApi::last_cuts`); an id not here is a
   * piece now, whole */
  cuts: Map<number, Stretch>;
}

/** T-4608: a stretch of piece `edge` (`len` m long) from `s0` to `s1` m from its end a, ending at nodes `a` and `b`. */
export interface Stretch { edge: number; s0: number; s1: number; len: number; a: number; b: number }

/** The quote for the pick and choices now; null with nothing chosen, or while it is being worked out. */
export const rebuildQuote = signal<RebuildQuote | null>(null);

const KIND = { regular: 1, hsr: 2, tram: 3 } as const;
const version = computed(() => world.value?.version);

/** What to rebuild (built pieces and stations) and what to: the selection bar's pick and choices. A null choice
 * keeps what the pieces have. */
export interface RebuildTarget { edges: number[]; stations: number[]; parts?: PickPart[] }
export interface RebuildChoice { level: Level | null; kind: RebuildKind | null; tracks: number | null }

const opOf = (p: RebuildTarget, c: RebuildChoice) =>
  ({ ...partsOp(p.edges, p.parts), stations: p.stations, level: c.level, kind: c.kind ? KIND[c.kind] : 0 as const, tracks: c.tracks ?? 0 });

/** T-5439: the quote's issues that say why a picked piece keeps what it has (`plan_edges` in sim/src/track/wasm/rebuild.rs) */
const REFUSALS = ["NoSingle:", "OneWayNoWay:", "AddTrack:", "BuswayTrack", "FlatCrossing"]; // i18n-ignore

/** The track model's quote for rebuilding `p` to `c`; null when the clock has no answer. */
export async function fetchRebuildQuote(p: RebuildTarget, c: RebuildChoice): Promise<RebuildQuote | null> {
  const v = world.peek()?.version ?? -1, op = opOf(p, c);
  const answer = await queryClock({ what: "rebuildQuote", ...op });
  if (!answer) return null;
  // the quote, the cuts' stretches, why pieces are refused, then how the changed edges would look (clockEdits.ts `rebuildQuoteAnswer`)
  const d = answer.subarray(1, 1 + answer[0]), nc = answer[1 + answer[0]], rows = answer.subarray(2 + answer[0], 2 + answer[0] + nc);
  const nLooks = answer[answer.length - 1], looksAt = answer.length - 1 - nLooks;
  const kinds = String.fromCharCode(...answer.subarray(2 + answer[0] + nc, looksAt)).split("\n").filter((k) => REFUSALS.some((r) => k.startsWith(r)));
  const looks = looksOf(answer.subarray(looksAt, looksAt + nLooks));
  const cuts = new Map<number, Stretch>(), len = new Map<number, number>();
  for (let k = 0; k + 5 < rows.length; k += 6) len.set(rows[k + 1], Math.max(len.get(rows[k + 1]) ?? 0, rows[k + 3]));
  for (let k = 0; k + 5 < rows.length; k += 6) cuts.set(rows[k], { edge: rows[k + 1], s0: rows[k + 2], s1: rows[k + 3], len: len.get(rows[k + 1])!, a: rows[k + 4], b: rows[k + 5] });
  const refused = d[3], red = d[4], end = 5 + refused + d[1];
  const beyond: RebuildQuote["beyond"] = [];
  for (let k = end; k + 2 < d.length; k += 3) beyond.push({ edge: d[k], from: d[k + 1], m: d[k + 2] });
  return {
    price: d[0],
    changed: Array.from(d.subarray(5 + refused, end), Number),
    stations: d[2],
    refused: Array.from(d.subarray(5, 5 + refused), Number),
    why: describeIssues(kinds),
    red: Array.from(d.subarray(5, 5 + red), Number),
    beyond,
    looks,
    v,
    for: JSON.stringify(op),
    cuts,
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

const barChoice = (): RebuildChoice => ({ level: rebuildLevel.peek(), kind: rebuildKind.peek(), tracks: rebuildTracks.peek() });

/** Whether the selection bar offers Tram: shown as a mode, or the pick holds tram track. */
export const tramOffered = () => pickedState.value.tram > 0 || modeShown("tram");

// T-3746: a pick that shares nothing with the last (a click on other track) starts with nothing chosen; one
// grown or cut by Shift+click keeps the choices
let lastPick = new Set<number>();
effect(() => {
  if (rebuildKind.value === "tram" && !tramOffered()) rebuildKind.value = null;
});

effect(() => {
  const p = bpPicked.value;
  const now = new Set([...p.edges, ...p.stations.map((s) => -1 - s)]);
  if (![...now].some((id) => lastPick.has(id))) rebuildLevel.value = rebuildKind.value = rebuildTracks.value = null;
  lastPick = now;
});

let seq = 0;
effect(() => {
  const p = bpPicked.value, level = rebuildLevel.value, kind = rebuildKind.value, tracks = rebuildTracks.value;
  version.value;
  const mine = ++seq;
  if (!p.built || (level === null && kind === null && tracks === null)) {
    if (!p.built) { rebuildLevel.value = rebuildKind.value = rebuildTracks.value = null; }
    rebuildQuote.value = null;
    return;
  }
  void fetchRebuildQuote(p, { level, kind, tracks }).then((q) => {
    if (mine === seq && q) rebuildQuote.value = q;
  });
});

// T-3060: the pick drawn as it would be rebuilt, while the choices are made; gone with the quote, a pick left, or the tool
effect(() => {
  const q = rebuildQuote.value;
  const looks = q && tool.value === "blueprint" ? q.looks : null;
  untracked(() => setPreview(looks));
});

/** What the pick would become, in words: "level +1 and high-speed track". */
export function rebuildTo(level: Level | null, kind: RebuildKind | null, tracks: number | null = null): string {
  return tList([
    level === null ? "" : t("blueprintPick.levelTo", { level: levelLabel(level) }),
    kind === null ? "" : t(kind === "hsr" ? "blueprintPick.toHsr" : kind === "tram" ? "blueprintPick.toTram" : "blueprintPick.toRegular"),
    tracks === null ? "" : tracksToLabel(tracks),
  ].filter(Boolean));
}

/** The length of the edges in `ids`, m. */
export function lengthOf(ids: number[]): number {
  const w = world.peek();
  if (!w) return 0;
  const set = new Set(ids);
  return w.edges.reduce((s, e) => s + (set.has(e.id) ? e.lengthM : 0), 0);
}

/** The track a quote changes, m: the changed edges (T-4608: a stretch of a piece where parts were cut out) and the
 * stretches beyond the pick (T-3241). */
export function quoteLength(q: RebuildQuote): number {
  const cut = q.changed.reduce((s, id) => { const c = q.cuts.get(id); return c ? s + c.s1 - c.s0 : s; }, 0);
  return lengthOf(q.changed.filter((id) => !q.cuts.has(id))) + cut + q.beyond.reduce((s, b) => s + b.m, 0);
}

/** The Rebuild button's hover: the length and what it becomes, the price, and how many of the `n` picked
 * pieces and stations cannot change. */
export function rebuildTipFor(q: RebuildQuote | null, c: RebuildChoice, n: number): string {
  if (!q) return t("rebuild.pickTip");
  if (!q.changed.length && !q.stations) return q.refused.length ? [t("rebuild.cantChange", { all: true, one: n === 1, n: q.refused.length, total: n }), q.why].filter(Boolean).join("\n") : t("rebuild.pickTip");
  return [
    t("rebuild.tip", { length: distance(quoteLength(q)), to: rebuildTo(c.level, c.kind, c.tracks) }),
    // T-3321: double track made single, and nothing else, costs nothing
    q.price > 0 ? money(q.price * 1e6) : t("rebuild.free"),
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
export async function rebuildPicked() {
  const p = await pickNow();
  if (!p.built) return;
  rebuildPieces(p, barChoice(), rebuildQuote.peek(), () => { rebuildLevel.value = rebuildKind.value = rebuildTracks.value = null; });
}

/** Ask, then rebuild `p` to `c` as quoted by `q`; `done` runs once the rebuild has gone through. */
export function rebuildPieces(p: RebuildTarget, c: RebuildChoice, q: RebuildQuote | null, done?: () => void) {
  if (!q || !canRebuild(q)) return;
  const { level, kind, tracks } = c;
  if (!q.changed.length && !q.stations) {
    void edit({ op: "rebuild", ...opOf(p, c) }).then((a) => {
      if (!a.ok && !a.issues.length) say(t("rebuild.none"), true);
    });
    return;
  }
  const n = p.edges.length + p.stations.length, to = rebuildTo(level, kind, tracks);
  const what = tList([
    q.changed.length ? t("blueprintPick.trackOf", { length: distance(quoteLength(q)), built: true }) : "",
    q.stations ? t("blueprintPick.stationsPicked", { n: q.stations, built: true }) : "",
  ].filter(Boolean));
  const go = async () => {
    ask.value = null;
    const row = heightRunLength();
    // Drawn and charged at the click from the quote while it matches this pick and world (refused pieces stay as they
    // are; a stretch cut out of a piece is not drawn ahead since the piece's row is all of it)
    const op = opOf(p, c), fresh = q.v === world.peek()?.version && q.for === JSON.stringify(op);
    const edges = new Map<number, EdgeLook>();
    for (const id of q.changed) if (!q.cuts.has(id)) { const l = q.looks.get(id); if (l) edges.set(id, l); }
    const shown = fresh ? ahead({ cost: q.price, ...(edges.size ? { edges } : {}) }) : null;
    const send = () => edit({ op: "rebuild", ...op });
    const a = await (shown ? shown.send(send) : send());
    if (!a.ok) {
      if (!a.issues.length) say(t("rebuild.none"), true);
      return;
    }
    done?.();
    pickAfterCut(p, a.picked);
    const skipped = a.skipped ?? 0;
    if (level !== null && skipped < n) noteHeight(row, n);
    say(skipped ? t("rebuild.doneSome", { done: n - skipped, n, to, skipped }) : t("rebuild.done", { n, to }));
  };
  ask.value = {
    text: q.price > 0 ? t("rebuild.question", { some: q.refused.length > 0, what, to, price: money(q.price * 1e6), n: q.refused.length, total: n })
      : t("rebuild.questionFree", { some: q.refused.length > 0, what, to, n: q.refused.length, total: n }),
    yes: t("rebuild.yes"),
    no: t("rebuild.no"),
    run: () => void go(),
  };
}
