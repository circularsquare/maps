// T-5417: what a track or station edit did (or will do) to lines, from the track model's `[line, kind, at]` triples,
// and the one dialog that names them: a question before a built edit Undo can't take back, an Undo offer after the rest.

import { t, tList } from "../i18n";
import { ask } from "./ui";
import type { LineInput, StationInput } from "./types";

/** The sim's `Impact` kinds (sim/src/track/world/impact.rs), by wire value. */
export const Impact = { Broken: 1, Rerouted: 2, StopMoved: 3, LostStop: 4, LostVias: 5, NeedsCrossover: 6, Mended: 7, Bridged: 8 } as const;
export type Impact = (typeof Impact)[keyof typeof Impact];

/** Strongest first: a line's row says its strongest kind, and the strongest rows take the dialog's first slots. */
const STRENGTH: readonly Impact[] = [Impact.NeedsCrossover, Impact.Broken, Impact.LostStop, Impact.Mended, Impact.Bridged, Impact.StopMoved, Impact.LostVias, Impact.Rerouted];

export interface ImpactRow { line: number; text: string }
/** What `impactRows` reads of the world: line and station names. */
export interface ImpactWorld { save: { lines: readonly Pick<LineInput, "num" | "name">[]; stations: readonly Pick<StationInput, "num" | "name">[] } }

interface Seen { name: string; kinds: Set<Impact>; lost: number[]; moved: number[]; vias: number; first: number }

/** One row per line (so a line never takes two of the dialog's slots), strongest first. `editedLine`: the line the edit
 * was made on, which the player is already looking at, so only its breaking is said. A line or kind the page doesn't
 * know yet is skipped; a station it doesn't know yet is "a station" (an `early` answer comes before the world). */
export function impactRows(d: ArrayLike<number> | null | undefined, w: ImpactWorld, editedLine?: number): ImpactRow[] {
  if (!d) return [];
  const lineName = new Map(w.save.lines.map((l) => [l.num, l.name]));
  const stationName = new Map(w.save.stations.map((s) => [s.num, s.name]));
  const byLine = new Map<number, Seen>();
  for (let k = 0; k + 2 < d.length; k += 3) {
    const line = d[k], kind = d[k + 1] as Impact, at = d[k + 2];
    const name = lineName.get(line);
    if (name === undefined || !STRENGTH.includes(kind)) continue;
    if (line === editedLine && kind !== Impact.Broken) continue;
    let s = byLine.get(line);
    if (!s) byLine.set(line, (s = { name, kinds: new Set(), lost: [], moved: [], vias: 0, first: byLine.size }));
    s.kinds.add(kind);
    if (kind === Impact.LostStop && !s.lost.includes(at)) s.lost.push(at);
    if (kind === Impact.StopMoved && !s.moved.includes(at)) s.moved.push(at);
    if (kind === Impact.LostVias) s.vias += at;
  }
  const station = (n: number) => stationName.get(n) ?? t("remove.someStation");
  const strongest = (s: Seen) => STRENGTH.findIndex((k) => s.kinds.has(k));
  return [...byLine.entries()]
    .sort(([, a], [, b]) => strongest(a) - strongest(b) || a.first - b.first)
    .map(([line, s]) => ({ line, text: rowText(s, station) }));
}

function rowText(s: Seen, station: (n: number) => string): string {
  const line = s.name, has = (k: Impact) => s.kinds.has(k);
  if (has(Impact.NeedsCrossover)) return t("issues.crossoverInUse", { line });
  const loses = has(Impact.LostStop), breaks = has(Impact.Broken);
  if (loses || breaks) {
    const effect = loses && breaks ? "both" : loses ? "lose" : "stop";
    return t("remove.lineEffect", { effect, line, count: s.lost.length, stations: tList(s.lost.map(station)) });
  }
  if (has(Impact.Mended)) return t("impact.mended", { line });
  if (has(Impact.Bridged)) return t("impact.bridged", { line });
  if (has(Impact.StopMoved)) return t("impact.stopMoved", { line, station: tList(s.moved.map(station)) });
  if (has(Impact.LostVias)) return t("remove.lineViaEffect", { line, count: s.vias });
  return t("oneWay.reroutes", { line });
}

/** One open dialog at a time: a report waits for the question before it (a crossover offer, say) to be answered. */
type Question = NonNullable<typeof ask.value>;
const waiting: Question[] = [];
let watching = false;
function open(q: Question) {
  if (!ask.peek() && !waiting.length) {
    ask.value = q;
    return;
  }
  waiting.push(q);
  if (watching) return;
  watching = true;
  const stop = ask.subscribe((v) => {
    if (v) return;
    // after the answer's own `run`, which may ask something of its own first
    queueMicrotask(() => {
      if (ask.peek() || !waiting.length) return;
      ask.value = waiting.shift()!;
      if (waiting.length) return;
      watching = false;
      stop();
    });
  });
}

/** `"ask"`: before a built edit (Undo can't take it back, SPEC 6.4); true to go ahead. Nothing to say, or `now` (the
 * Shift+click that skips confirmations, T-4068), goes ahead without asking. `"undo"`: after an edit, offering Undo;
 * true if the player chose it. `now` doesn't skip this one: it skips the question, not the news. Dismissing keeps the
 * edit (its list only informs) or cancels the question. */
export function showImpact(rows: readonly ImpactRow[], mode: "ask" | "undo", now = false): Promise<boolean> {
  if (!rows.length) return Promise.resolve(mode === "ask");
  if (mode === "ask" && now) return Promise.resolve(true);
  return new Promise((done) => {
    const lines = [...rows];
    if (mode === "ask") open({ text: t("impact.question"), yes: t("impact.go"), no: t("impact.cancel"), run: () => done(true), stay: () => done(false), lines });
    else open({ text: t("impact.title"), yes: t("impact.undo"), no: t("impact.keep"), run: () => done(true), stay: () => done(false), plain: true, safe: true, lines });
  });
}
