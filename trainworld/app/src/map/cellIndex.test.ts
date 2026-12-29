// T-7012: docs/world.md "Clock worker, renderer and pick" — CellLevels queues all levels and falls back to nearest built level (exact, +/-1, or any coarser) with the same hits as CellIndex.whole.
import { CELL_SIDES, CellIndex, CellLevels } from "./cellIndex";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

/** Segments whose box comes within `reach` of (x, y) from a grid, sorted ascending. */
function hitsFrom(grid: { near(x: number, y: number, reach: number, take: (i: number) => void): void }, box: Float32Array, x: number, y: number, reach: number): number[] {
  const seen = new Set<number>();
  grid.near(x, y, reach, (i) => {
    const ax = box[i * 4], ay = box[i * 4 + 1], bx = box[i * 4 + 2], by = box[i * 4 + 3];
    if (Math.min(ax, bx) <= x + reach && Math.max(ax, bx) >= x - reach && Math.min(ay, by) <= y + reach && Math.max(ay, by) >= y - reach) {
      seen.add(i);
    }
  });
  return [...seen].sort((a, b) => a - b);
}

function same(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

// Mix of short, boundary-crossing, and big segments across all four CELL_SIDES scales.
const segs: number[] = [];
for (let i = 0; i < 60; i++) {
  const x = (i % 10) * 400 - 1500;
  const y = Math.floor(i / 10) * 400 - 1000;
  segs.push(x, y, x + 180, y + 90);
}
// Segments spanning multiple cells at finer levels (including > BIG_CELLS at L=0).
segs.push(-3000, -3000, 3000, 3000);
segs.push(120, -50, 260, 50);
segs.push(2040, 2040, 2060, 2060);
segs.push(-16000, 500, 16000, 510);
const box = Float32Array.from(segs);
const count = box.length / 4;

// Helper to drain one scheduled slice tick via setTimeout(0).
const tick = () => new Promise<void>((r) => setTimeout(r, 10));

// 1. A level asked for before it is built answers from the next finer (L-1) or coarser (L+1..end) level
// with the exact same matching segments as CellIndex.whole, and refuses two steps finer (L-2).
{
  const probes: [number, number][] = [[0, 0], [256, 256], [2048, 2048], [-1500, -1000], [1500, 1500]];

  // Only L=1 built (via carried from a `now` set that built only L=1).
  const seed = new CellLevels(() => box, count, true);
  assert(seed.for(CELL_SIDES[1] / 2) !== null, "now builds L=1 immediately");
  const keepAll = Int32Array.of(0, count, 0);
  const lv = CellLevels.carried(seed, keepAll, () => box, count);

  // L=2 asked before built: falls back to L=1 (one step finer).
  const reach2 = CELL_SIDES[2] / 2;
  const g2 = lv.for(reach2);
  assert(g2 !== null, "L=2 falls back to built L=1 (one step finer)");
  const whole2 = CellIndex.whole(box, count, CELL_SIDES[2]);
  for (const [x, y] of probes) {
    assert(same(hitsFrom(g2, box, x, y, reach2), hitsFrom(whole2, box, x, y, reach2)), `L=2 fallback matches CellIndex.whole at (${x},${y})`);
  }

  // L=0 asked before built: falls back to L=1 (one step coarser).
  const reach0 = CELL_SIDES[0] / 2;
  const g0 = lv.for(reach0);
  assert(g0 !== null, "L=0 falls back to built L=1 (one step coarser)");
  const whole0 = CellIndex.whole(box, count, CELL_SIDES[0]);
  for (const [x, y] of probes) {
    assert(same(hitsFrom(g0, box, x, y, reach0), hitsFrom(whole0, box, x, y, reach0)), `L=0 fallback matches CellIndex.whole at (${x},${y})`);
  }

  // L=3 asked when only L=1 is built: two steps finer is refused -> null.
  assert(lv.for(CELL_SIDES[3] / 2) === null, "L=3 does not fall back two steps finer to L=1");
  // Retire queued builds so later tests start with a clean queue.
  CellLevels.after(lv, () => box, 0);
}

// 2. Any coarser level (L+2, L+3) is accepted as fallback, matching CellIndex.whole.
{
  const seed = new CellLevels(() => box, count, true);
  assert(seed.for(CELL_SIDES[3] / 2) !== null, "now builds L=3");
  const lv = CellLevels.carried(seed, Int32Array.of(0, count, 0), () => box, count);
  const reach0 = CELL_SIDES[0] / 2;
  const g0 = lv.for(reach0);
  assert(g0 !== null, "L=0 falls back to built L=3 (coarser)");
  const whole0 = CellIndex.whole(box, count, CELL_SIDES[0]);
  assert(same(hitsFrom(g0, box, 0, 0, reach0), hitsFrom(whole0, box, 0, 0, reach0)), "L=0 via L=3 matches CellIndex.whole");
  CellLevels.after(lv, () => box, 0);
}

// docs/architecture.md "Drawing and picking"
{
  const max = CELL_SIDES[CELL_SIDES.length - 1] / 2;
  assert(CellLevels.levelFor(max) >= 0 && CellLevels.levelFor(max + 1) < 0, "only supported reaches can wait");
  assert(CellLevels.levelFor(-1) < 0 && CellLevels.levelFor(NaN) < 0, "invalid reaches never wait");
}

// 3. CellLevels.after queues all levels (nearest reach first, coarsest first without reach) and finishes them all.
{
  const a = CellLevels.after(undefined, () => box, count, CELL_SIDES[1] / 2);
  const b = CellLevels.after(undefined, () => box, count, CELL_SIDES[1] / 2);
  for (let i = 0; i < 20; i++) await tick();
  for (let L = 0; L < CELL_SIDES.length; L++) {
    const reach = CELL_SIDES[L] / 2;
    const ga = a.for(reach), gb = b.for(reach);
    assert(ga instanceof CellIndex && ga.side === CELL_SIDES[L], `set a built exact level ${L}`);
    assert(gb instanceof CellIndex && gb.side === CELL_SIDES[L], `set b built exact level ${L}`);
    const whole = CellIndex.whole(box, count, CELL_SIDES[L]);
    assert(same(hitsFrom(ga, box, 256, 256, reach), hitsFrom(whole, box, 256, 256, reach)), `built level ${L} matches CellIndex.whole`);
  }
  // Without reach, coarsest first still builds all levels.
  const c = CellLevels.after(a, () => box, count);
  for (let i = 0; i < 20; i++) await tick();
  for (let L = 0; L < CELL_SIDES.length; L++) {
    const gc = c.for(CELL_SIDES[L] / 2);
    assert(gc instanceof CellIndex && gc.side === CELL_SIDES[L], `coarsest-first built exact level ${L}`);
  }
  CellLevels.after(b, () => box, 0);
  CellLevels.after(c, () => box, 0);
}

// 4. CellIndex.build sizes its hash table to distinct cells (power of 2 >= distinct * 1.5) and matches brute-force scan across rehashes.
{
  function brute(b: Float32Array, n: number, x: number, y: number, reach: number): number[] {
    const out: number[] = [];
    for (let i = 0; i < n; i++) {
      const ax = b[i * 4], ay = b[i * 4 + 1], bx = b[i * 4 + 2], by = b[i * 4 + 3];
      if (Math.min(ax, bx) <= x + reach && Math.max(ax, bx) >= x - reach && Math.min(ay, by) <= y + reach && Math.max(ay, by) >= y - reach) out.push(i);
    }
    return out;
  }
  const tableSize = (g: CellIndex) => (g as unknown as { used: Uint8Array }).used.length;

  // 200 segments in 1 cell: table stays at minimum size 16 (not 512).
  const oneCell = new Float32Array(200 * 4);
  for (let i = 0; i < 200; i++) oneCell.set([i * 0.5, i * 0.5, i * 0.5 + 10, i * 0.5 + 10], i * 4);
  const g1 = CellIndex.whole(oneCell, 200, 256);
  assert(tableSize(g1) === 16, `1 distinct cell should use tableSize 16, got ${tableSize(g1)}`);
  assert(same(hitsFrom(g1, oneCell, 50, 50, 20), brute(oneCell, 200, 50, 50, 20)), "1-cell grid matches brute-force scan");

  // 25 distinct cells (with 4 segments each = 100 entries) forces rehashes 16 -> 32 -> 64 (ceil pow2 of 25 * 1.5 = 37.5).
  const multi = new Float32Array(100 * 4);
  for (let c = 0; c < 25; c++) {
    const x = (c % 5) * 256 + 10, y = Math.floor(c / 5) * 256 + 10;
    for (let j = 0; j < 4; j++) multi.set([x + j, y + j, x + j + 20, y + j + 20], (c * 4 + j) * 4);
  }
  const gm = CellIndex.whole(multi, 100, 256);
  assert(tableSize(gm) === 64, `25 distinct cells should use tableSize 64, got ${tableSize(gm)}`);
  for (const [x, y] of [[20, 20], [520, 520], [1030, 1030], [256, 256]] as [number, number][]) {
    assert(same(hitsFrom(gm, multi, x, y, 100), brute(multi, 100, x, y, 100)), `rehashed grid matches brute-force at (${x},${y})`);
  }

  // All 4 levels on the mixed set (including big items and boundary segments) match brute-force scan.
  for (const side of CELL_SIDES) {
    const g = CellIndex.whole(box, count, side);
    for (const [x, y] of [[0, 0], [256, 256], [2048, 2048], [-1500, -1000]] as [number, number][]) {
      assert(same(hitsFrom(g, box, x, y, side / 2), brute(box, count, x, y, side / 2)), `side=${side} matches brute-force at (${x},${y})`);
    }
  }
}

// 5. Carried set re-queues levels the old set had queued but not built, and querying a pending level moves it forward.
{
  const first = CellLevels.after(undefined, () => box, count, CELL_SIDES[0] / 2);
  // Query L=3 before any slice runs: promotes L=3 ahead of L=1 and L=2 in the pending queue.
  assert(first.for(CELL_SIDES[3] / 2) === null, "nothing built yet");
  const jobs = (CellLevels as unknown as { jobs: { owner: CellLevels; level: number; rank: number }[] }).jobs;
  const idx3 = jobs.findIndex((j) => j.owner === first && j.level === 3);
  const idx1 = jobs.findIndex((j) => j.owner === first && j.level === 1);
  assert(idx3 >= 0 && idx1 >= 0 && idx3 < idx1, `queried L=3 should move ahead of L=1 (idx3=${idx3}, idx1=${idx1})`);

  // Edit arrives before any level finishes: carried must re-queue all 4 pending levels on the new set.
  const next = CellLevels.carried(first, Int32Array.of(0, count, 0), () => box, count);
  for (let i = 0; i < 20; i++) await tick();
  for (let L = 0; L < CELL_SIDES.length; L++) {
    const g = next.for(CELL_SIDES[L] / 2);
    assert(g instanceof CellIndex && g.side === CELL_SIDES[L], `carried set built pending level ${L}`);
  }
  CellLevels.after(next, () => box, 0);
}

// docs/architecture.md "App, map and basemap" - snap grids must answer even before the next slice.
{
  const lv = new CellLevels(box, count, true);
  const [small, medium, large] = CELL_SIDES.map((side) => side / 2);
  const first = lv.for(small);
  assert(first instanceof CellIndex && first.side === CELL_SIDES[0], "first snap builds immediately");
  const fallback = lv.for(medium);
  assert(fallback === first, "snap uses the built neighbour");
  const whole = CellIndex.whole(box, count, CELL_SIDES[1]);
  assert(same(hitsFrom(fallback, box, 256, 256, medium), hitsFrom(whole, box, 256, 256, medium)), "same snap matches");
  const far = lv.for(large);
  assert(far instanceof CellIndex && far.side === CELL_SIDES[2], "two steps finer cannot answer a snap");
  const next = new CellLevels(box, count, true);
  const coarse = next.for(large);
  assert(coarse && next.for(small) === coarse, "even a distant coarser level can answer");
  const exact = lv.for(medium, true);
  assert(exact instanceof CellIndex && exact.side === CELL_SIDES[1], "exact builds despite neighbours");
  await tick();
  const ready = next.for(small);
  assert(ready instanceof CellIndex && ready.side === CELL_SIDES[0], "snap queues the requested size");
  assert(lv.for(medium) === exact, "queued job must not replace the exact build");
}

console.log("cellIndex.test.ts: ok");
