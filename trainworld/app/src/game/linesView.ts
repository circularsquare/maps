// T-3816, T-3799: the Lines tab's gear: the kinds of line and the cities it lists, and the columns it shows.
// Remembered per browser (localStorage), never in the save. What is kept is what the player turned off, so a
// game with other cities or kinds lists them all to start with.

import { effect, signal } from "@preact/signals";
import { LINE_TYPE_RANK } from "./modes";
import type { LineType, TransitMode } from "./transitModes";
import { VIDEO } from "./ui";

/** The columns a player may turn off; their ids are the sort keys. Name always shows; Near shows while sorted on. */
export type LineCol = "city" | "riders" | "money" | "trains" | "kind";
export const LINE_COLS: readonly LineCol[] = ["city", "riders", "money", "trains", "kind"];

export interface LinesView {
  /** the kinds of line turned off */
  types: readonly LineType[];
  /** the cities (zone ids) turned off */
  cities: readonly string[];
  cols: readonly LineCol[];
}

const KEY = "trainworld-lines-view";
const EMPTY: LinesView = { types: [], cities: [], cols: [] };

/** 0.5 kept a kind as its place in this order. */
const BY_PLACE: readonly TransitMode[] = ["train", "hsr", "tram", "bus", "ferry"];
const known = (id: unknown): LineType[] => (typeof id === "string" && Object.hasOwn(LINE_TYPE_RANK, id) ? [id as LineType] : []);

/** The types a stored entry turns off. An older entry has `modes`, where "train" stood for metro and intercity too. */
export function typesOff(v: { types?: unknown; modes?: unknown }): LineType[] {
  if (Array.isArray(v.types)) return v.types.flatMap(known);
  if (!Array.isArray(v.modes)) return [];
  return v.modes.flatMap((m) => {
    const id = typeof m === "number" ? BY_PLACE[m] : m;
    return id === "train" ? ["metro", "train", "intercity"] as const : known(id);
  });
}

function load(): LinesView {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) || "null") as Partial<LinesView> | null;
    if (!v || typeof v !== "object") return EMPTY;
    return {
      types: typesOff(v),
      cities: Array.isArray(v.cities) ? v.cities.filter((c) => typeof c === "string") : [],
      cols: Array.isArray(v.cols) ? v.cols.filter((c) => LINE_COLS.includes(c)) : [],
    };
  } catch {
    return EMPTY;
  }
}

export const linesView = signal<LinesView>(VIDEO ? EMPTY : load());

effect(() => {
  const v = linesView.value;
  if (VIDEO) return;
  try { localStorage.setItem(KEY, JSON.stringify(v)); } catch { /* this page only */ }
});

/** Turn `vals` of one list on (`off` false) or off. */
export function setOff<K extends keyof LinesView>(k: K, vals: LinesView[K], off: boolean) {
  const cur = linesView.peek()[k] as readonly (string | number)[];
  const drop = new Set<string | number>(vals);
  const next = off ? [...cur.filter((x) => !drop.has(x)), ...drop] : cur.filter((x) => !drop.has(x));
  linesView.value = { ...linesView.peek(), [k]: next };
}
