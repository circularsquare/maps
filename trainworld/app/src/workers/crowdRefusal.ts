// T-7173: classify and recover from refused WASM crowding/capacity calls in one place.
// No WASM imports so Node unit tests can load this directly.

export type RefusalSite = "local" | "window" | "whole";
export type RefusalReason = "unsolved" | "layout" | "nan" | "negative" | "unknown";

export interface CrowdPop {
  crowd_with_external(q: number, total: Float32Array): boolean;
  solve(q: number): boolean | void;
  solved_mask(): number;
  seg(q: number): Float32Array;
}

export interface CapPop {
  cap_with_external(q: number, four: Float32Array): boolean;
  solved_mask(): number;
  seg(q: number): Float32Array;
}

export interface WindowCrowdPop {
  solve_crowded(q: number, total: Float32Array): boolean;
  solve(q: number): boolean | void;
}

export interface RefusalInfo {
  line: string;
  reason: RefusalReason;
  index?: number;
  value?: number;
  gotLen: number;
  expectedLen: number;
}

const CROWD_BLOCKS = ["segment", "boardings", "alightings"] as const;
const CAP_BLOCKS = ["segment", "boardings", "alightings", "coming"] as const;

export const isBadLoad = (v: number): boolean => !Number.isFinite(v) || v < 0;

function firstBad(arr: Float32Array): { index: number; value: number; reason: "nan" | "negative" } | null {
  for (let k = 0; k < arr.length; k++) {
    const v = arr[k];
    if (!Number.isFinite(v)) return { index: k, value: v, reason: "nan" };
    if (v < 0) return { index: k, value: v, reason: "negative" };
  }
  return null;
}

function zeroBad(arr: Float32Array): Float32Array {
  const out = arr.slice();
  for (let k = 0; k < out.length; k++) {
    if (isBadLoad(out[k])) out[k] = 0;
  }
  return out;
}

function formatLine(
  site: RefusalSite,
  op: "crowding" | "capacity",
  reason: RefusalReason,
  arrLen: number,
  blocks: readonly string[],
  badIndex?: number,
  source?: (k: number) => string | undefined,
): string {
  const prefix = `recovered ${site} ${op}: `;
  if (reason === "unsolved") return `${prefix}period not solved`;
  if (reason === "layout") return `${prefix}layout differs`;
  if (reason === "unknown") return `${prefix}unknown refusal`;
  const what = reason === "nan" ? "load not a number" : "load below zero";
  const nr = Math.floor(arrLen / blocks.length);
  const blockName = badIndex !== undefined && nr > 0 ? blocks[Math.min(Math.floor(badIndex / nr), blocks.length - 1)] : undefined;
  const from = badIndex !== undefined ? source?.(badIndex) : undefined;
  return `${prefix}${what}${blockName ? ` in ${blockName}` : ""}${from ? ` from ${from}` : ""}`;
}

function classifyPop(
  a: { solved_mask(): number; seg(q: number): Float32Array },
  q: number,
  arr: Float32Array,
  nBlocks: number,
): { reason: RefusalReason; index?: number; value?: number; expectedLen: number } {
  if (!(a.solved_mask() & (1 << q))) return { reason: "unsolved", expectedLen: nBlocks * a.seg(q).length };
  const expectedLen = nBlocks * a.seg(q).length;
  if (arr.length !== expectedLen) return { reason: "layout", expectedLen };
  const bad = firstBad(arr);
  if (bad) return { reason: bad.reason, index: bad.index, value: bad.value, expectedLen };
  return { reason: "unknown", expectedLen };
}

/**
 * Try `crowd_with_external`; on refusal classify (A unsolved -> B layout -> C bad load),
 * recover in place (at most 3 calls total, ending in free flow if follow-ups also refuse),
 * and return the English twstats line. Returns null when the first call succeeds.
 */
export function crowdOr(
  a: CrowdPop,
  q: number,
  own: Float32Array,
  site: RefusalSite,
  source?: (k: number) => string | undefined,
  onInfo?: (info: RefusalInfo) => void,
): string | null {
  if (a.crowd_with_external(q, own)) return null;
  const c1 = classifyPop(a, q, own, 3);
  const line = formatLine(site, "crowding", c1.reason, own.length, CROWD_BLOCKS, c1.index, source);
  onInfo?.({ line, reason: c1.reason, index: c1.index, value: c1.value, gotLen: own.length, expectedLen: c1.expectedLen });

  if (c1.reason === "unsolved") {
    a.solve(q);
    if (a.crowd_with_external(q, own)) return line;
    const c2 = classifyPop(a, q, own, 3);
    if (c2.reason === "nan" || c2.reason === "negative") {
      a.crowd_with_external(q, zeroBad(own));
    }
    // If the 2nd or 3rd call still refused, `a` remains in free flow from `a.solve(q)`.
    return line;
  }

  if (c1.reason === "nan" || c1.reason === "negative") {
    const clean = zeroBad(own);
    if (a.crowd_with_external(q, clean)) return line;
    const c2 = classifyPop(a, q, clean, 3);
    if (c2.reason === "unsolved") {
      a.solve(q);
      a.crowd_with_external(q, clean);
    } else {
      a.solve(q);
    }
    return line;
  }

  a.solve(q);
  return line;
}

/**
 * Try `cap_with_external`; on refusal classify (A -> B -> C), retry with zeroed bad loads
 * on C, and leave loads uncapped if it still refuses (or on A/B). Returns null on success.
 */
export function capOr(
  a: CapPop,
  q: number,
  four: Float32Array,
  site: RefusalSite,
  source?: (k: number) => string | undefined,
  onInfo?: (info: RefusalInfo) => void,
): string | null {
  if (a.cap_with_external(q, four)) return null;
  const c1 = classifyPop(a, q, four, 4);
  const line = formatLine(site, "capacity", c1.reason, four.length, CAP_BLOCKS, c1.index, source);
  onInfo?.({ line, reason: c1.reason, index: c1.index, value: c1.value, gotLen: four.length, expectedLen: c1.expectedLen });

  if (c1.reason === "nan" || c1.reason === "negative") {
    a.cap_with_external(q, zeroBad(four));
  }
  return line;
}

/**
 * Window's first crowding call (`solve_crowded`): `sub` has not solved `q` yet, so classify
 * C (bad load) first, then B against `3 * nr`, never A. Recovers with zeroed retry on C,
 * falling back to free-flow `sub.solve(q)`. Returns null on success.
 */
export function solveCrowdedOr(
  sub: WindowCrowdPop,
  q: number,
  own: Float32Array,
  nr: number,
  source?: (k: number) => string | undefined,
  onInfo?: (info: RefusalInfo) => void,
): string | null {
  if (sub.solve_crowded(q, own)) return null;
  const expectedLen = 3 * nr;
  const bad = firstBad(own);
  const reason: RefusalReason = bad ? bad.reason : own.length !== expectedLen ? "layout" : "unknown";
  const line = formatLine("window", "crowding", reason, own.length, CROWD_BLOCKS, bad?.index, source);
  onInfo?.({ line, reason, index: bad?.index, value: bad?.value, gotLen: own.length, expectedLen });

  if (bad) {
    if (sub.solve_crowded(q, zeroBad(own))) return line;
  }
  sub.solve(q);
  return line;
}
