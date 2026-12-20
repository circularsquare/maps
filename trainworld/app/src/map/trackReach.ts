import { computed, effect, signal } from "@preact/signals";
import { shortDistance } from "../game/format";
import { trackWay } from "../game/trackShare";
import { tool } from "../game/ui";
import { rightHand, world } from "../game/world";
import { edgeOf } from "../game/worldDiff";
import { t } from "../i18n";
import { queryClock } from "../workers/clockClient";
import { OneRead } from "../workers/oneRead";
import { trackPoint } from "./lineTool";
import { live } from "./live";
import type { Tools } from "./tools";
import { touchInput } from "./touch";

type Pick = NonNullable<ReturnType<typeof trackPoint>>;
type Snapshot = NonNullable<ReturnType<typeof world.peek>>;
export type Reach = {
  world: Snapshot;
  start: Pick;
  rows: Map<number, number[][]>;
  bounds: number[];
  way: number;
};

export const reachOn = signal(false);
export const pinned = signal<Pick | null>(null);
export const calculating = signal(false);
const hover = signal<Pick | null>(null);
const reads = new OneRead();
export const answer = signal<Reach | null>(null);
export const offsets = signal<number[]>([]);

export function toggleReach() {
  const tk = live.tools;
  if (!tk) return;
  tk.hover = tk.hoverBeside = tk.pointer = tk.hoverInput = null;
  reachOn.value = !reachOn.peek();
  tk.reset();
}

export function reachPointer(tk: Tools, p: { x: number; y: number } | null, click: boolean) {
  const hit = p && trackPoint(tk, p.x, p.y, true);
  if (click && !hit) return toggleReach();
  if (click) pinned.value = hit;
  hover.value = touchInput.peek() ? null : hit;
}

function same(a: Pick, b: Pick) {
  return a.edge === b.edge && a.slot === b.slot;
}

function position(w: Snapshot, p: Pick) {
  return p.at * (edgeOf(w, p.edge)?.lengthM ?? 0);
}

function useAnswer(a: Reach | null, w: Snapshot, p: Pick) {
  if (!a || w !== a.world || !same(a.start, p)) return false;
  const s = Math.fround(position(w, p)), [lo, hi] = a.bounds;
  if (p.at !== a.start.at && (s > hi || (lo > 0 && s <= lo))) return false;
  offsets.value = [hi - s, s - lo, s, a.way];
  calculating.value = false;
  return true;
}

export function watchReach() {
  effect(() => {
    if (tool.value !== "track") reachOn.value = false;
    if (!reachOn.value) {
      reads.drop();
      pinned.value = hover.value = answer.value = null;
      calculating.value = false;
      return;
    }
    const w = world.value, p = pinned.value ?? hover.value;
    if (!w || !p || useAnswer(answer.peek(), w, p)) {
      reads.drop();
      calculating.value = false;
      return;
    }
    calculating.value = true;
    reads.ask(async () => {
      if (useAnswer(answer.peek(), w, p)) return;
      const data = await queryClock({ what: "trackReach", ...p });
      const now = pinned.peek() ?? hover.peek();
      if (!reachOn.peek() || w !== world.peek() || !now || !same(p, now)) return;
      const edge = edgeOf(w, p.edge);
      if (!data?.length || !edge) {
        answer.value = null;
        calculating.value = false;
        return;
      }
      const rows = new Map<number, number[][]>();
      for (let i = 2; i < data.length; i += 8) {
        const id = data[i];
        if (!rows.has(id)) rows.set(id, []);
        rows.get(id)!.push(Array.from(data.subarray(i + 1, i + 8), v => Number.isNaN(v) ? Infinity : v));
      }
      const a = { world: w, start: p, bounds: [data[0], data[1]], way: trackWay(edge, p.slot, rightHand.peek()), rows };
      if (useAnswer(a, w, now)) answer.value = a;
    });
  });
}

export const readout = computed(() => {
  const a = answer.value, p = hover.value;
  if (!a || !p || !pinned.value || calculating.value) return "";
  const [offB, offA, s, way] = offsets.value, x = Math.fround(position(a.world, p));
  let best = Infinity;
  for (const [slot, lo, hi, abB, baB, abA, baA] of a.rows.get(p.edge) ?? []) {
    if (slot !== p.slot || x < lo || x > hi) continue;
    best = Math.min(best, Math.min(abB + offB, abA + offA) + x - lo, Math.min(baB + offB, baA + offA) + hi - x);
    if (same(a.start, p) && lo <= s && s <= hi && (way & (x >= s ? 1 : 2) || x === s)) best = Math.min(best, Math.abs(x - s));
  }
  return isFinite(best) ? shortDistance(best) : t("toolNotes.unreachable");
});
