// T-5264: Verify bounded build time of one-way track chevrons on long intercity double-track
// layouts (5,000 km total, 500 km segments) + exact near-stop clearance + non-overlapping chevrons.
//
// Run from maps: node trainworld/checks/t5264-chevron-perf.mjs
import { performance } from 'node:perf_hooks';
import { loadApp } from './lib.mjs';

const app = await loadApp(`
  export {
    CHEVRON_STEP_M,
    CHEVRON_STRIDE,
    CHEVRON_ZOOM,
    oneWayTrackSegments,
  } from '@app/src/map/oneWayMarks.ts';
  export { kAtY, pxPerUnitAt } from '@app/src/map/geo.ts';
`);

const { CHEVRON_STEP_M, CHEVRON_STRIDE, CHEVRON_ZOOM, oneWayTrackSegments, kAtY, pxPerUnitAt } = app;

let failed = 0;
function check(cond, msg) {
  if (!cond) {
    console.error('FAIL:', msg);
    failed++;
  }
}

// 1. Long intercity double-track benchmark: 10 x 500 km double-track segments (10,000 track-km)
//    with stops only at the 500 km endpoints (chevrons up to 250 km from any stop).
{
  const k = kAtY(0);
  const segLenM = 500_000;
  const segLenU = segLenM * k;
  const sepM = 4;
  const sepU = sepM * k;
  const tracks = [];
  const stops = [];

  let expectedTotal = 0;
  for (let s = 0; s < 10; s++) {
    const yBase = (s % 2) * 20_000;
    const ks = kAtY(yBase);
    const x0 = s * segLenU;
    const x1 = (s + 1) * segLenU;
    stops.push([x0, yBase], [x1, yBase]);
    tracks.push(
      { pts: new Float32Array([x0, yBase - sepU / 2, 0, x1, yBase - sepU / 2, 0]), way: 1, sepM, bpCode: 0, edgeId: s * 2, speed: 250 },
      { pts: new Float32Array([x0, yBase + sepU / 2, 0, x1, yBase + sepU / 2, 0]), way: 2, sepM, bpCode: 0, edgeId: s * 2 + 1, speed: 250 },
    );
    expectedTotal += 2 * Math.floor((segLenU / ks) / CHEVRON_STEP_M);
  }

  // Warmup once on a tiny input so JIT compilation isn't counted
  oneWayTrackSegments([tracks[0]], stops.slice(0, 2), []);

  const out = [];
  const t0 = performance.now();
  oneWayTrackSegments(tracks, stops, out);
  const ms = performance.now() - t0;

  const count = out.length / CHEVRON_STRIDE;
  const expectedPerTrack = Math.floor(segLenM / CHEVRON_STEP_M);

  console.log(`intercity 5000 km double-track: ${count} chevrons in ${ms.toFixed(1)} ms`);
  check(count === expectedTotal, `expected ${expectedTotal} chevrons, got ${count}`);
  check(ms < 500, `intercity build took ${ms.toFixed(1)} ms (expected < 500 ms)`);

  let nonFinite = 0;
  for (let i = 0; i < out.length; i++) if (!Number.isFinite(out[i])) nonFinite++;
  check(nonFinite === 0, `found ${nonFinite} non-finite floats in chevron buffer`);

  // Mid-segment chevron (~250 km from nearest stop) should have capped large clearance, not small
  const midIdx = Math.floor(expectedPerTrack / 2) * CHEVRON_STRIDE;
  check(out[midIdx + 9] >= 1e6, `mid-segment nearStopM=${out[midIdx + 9]} should be >= 1e6`);

  // First chevron (~150 m from stop at x0) should have exact nearStopM
  const firstX = out[0], firstY = out[1];
  const expectedNearM = Math.hypot(firstX - 0, firstY - 0) / k;
  check(Math.abs(out[9] - expectedNearM) < 1e-3, `first chevron nearStopM=${out[9]} vs expected ${expectedNearM}`);
}

// 2. Short segment lone-clearance shift (midpoint near stop shifts to 0.35 or 0.65)
{
  const k = kAtY(0);
  const L = 120 * k;
  const tracks = [
    { pts: new Float32Array([0, 0, 0, L, 0, 0]), way: 1, sepM: 1e9, bpCode: 0, edgeId: 1, speed: 100 },
  ];
  // Put a stop right at the midpoint (0.5 * L)
  const stops = [[0.5 * L, 0]];
  const out = [];
  oneWayTrackSegments(tracks, stops, out);
  check(out.length === CHEVRON_STRIDE, `short segment should emit 1 chevron, got ${out.length / CHEVRON_STRIDE}`);
  check(Math.abs(out[0] - 0.5 * L) > 10 * k, `short segment chevron should shift away from midpoint stop, x=${out[0]}`);
}

// 3. Non-overlapping chevrons across zooms (4-track bundle + dense parallel single tracks)
{
  const k = kAtY(0);
  const tracks = [];
  // 4-track bundle, 600 m long, 4 m spacing
  for (let slot = 0; slot < 4; slot++) {
    const y = (slot - 1.5) * 4 * k;
    tracks.push({
      pts: new Float32Array([0, y, 0, 600 * k, y, 0]),
      way: slot < 2 ? 2 : 1,
      sepM: 4,
      bpCode: 0,
      edgeId: 100 + slot,
      speed: 120,
    });
  }
  // Two nearby standalone single tracks 15 m apart, plus one overlapping the bundle's x-range
  tracks.push(
    { pts: new Float32Array([0, 50 * k, 0, 600 * k, 50 * k, 0]), way: 1, sepM: 1e9, bpCode: 0, edgeId: 200, speed: 80 },
    { pts: new Float32Array([0, 65 * k, 0, 600 * k, 65 * k, 0]), way: 2, sepM: 1e9, bpCode: 0, edgeId: 201, speed: 80 },
  );
  // Short closely-spaced bundle segments (10 m apart) to stress peerM culling
  for (let i = 0; i < 10; i++) {
    const x = i * 8 * k;
    tracks.push({
      pts: new Float32Array([x, -40 * k, 0, x + 6 * k, -40 * k, 0]),
      way: 1,
      sepM: 4,
      bpCode: 0,
      edgeId: 300 + i,
      speed: 80,
    });
  }

  const out = [];
  oneWayTrackSegments(tracks, [], out);
  const n = out.length / CHEVRON_STRIDE;
  check(n >= tracks.length, `expected at least ${tracks.length} chevrons, got ${n}`);

  // Simulate exact shader visibility at zooms 13..20 (dpr = 1)
  const dpr = 1;
  const u_apart = 10 * dpr;
  const u_min = 4.5 * dpr;
  const u_clear = 14 * dpr;

  for (const zoom of [CHEVRON_ZOOM, 15, 17, 18.5, 20]) {
    const mPx = pxPerUnitAt(zoom) * k * dpr;
    const u_line = Math.min(24 * dpr, Math.max(4 * dpr, 1.5 * u_min));
    const visSingles = [];
    const visBundles = [];
    for (let i = 0; i < n; i++) {
      const o = i * CHEVRON_STRIDE;
      const x = out[o], y = out[o + 1], sepM = out[o + 4], peerM = out[o + 5], nearStopM = out[o + 9];
      const bundle = sepM < 1e6;
      const sepPx = sepM * mPx;
      if (bundle && sepPx < u_apart) continue;
      let w = Math.max(u_line, 1.5 * u_min);
      if (bundle) w = Math.min(w, 0.78 * sepPx);
      const h = 0.36 * w;
      const t = Math.max(1.4 * dpr, 0.19 * w);
      const diam = 2 * h + t;
      if (peerM * mPx < 1.05 * diam || nearStopM * mPx < u_clear) continue;
      (bundle ? visBundles : visSingles).push({ x, y, diam });
    }

    // At zoom 13, bundle chevrons are hidden (4 m * mPx < 10 px), but standalone single chevrons must still show
    if (zoom === CHEVRON_ZOOM) {
      check(visBundles.length === 0, `zoom ${zoom}: expected 0 bundle chevrons, got ${visBundles.length}`);
      check(visSingles.length >= 2, `zoom ${zoom}: expected standalone chevrons visible, got ${visSingles.length}`);
    }

    // Check no two visible chevrons in the same group overlap
    for (const [label, group] of [['singles', visSingles], ['bundles', visBundles]]) {
      for (let i = 0; i < group.length; i++) {
        for (let j = i + 1; j < group.length; j++) {
          const distPx = (Math.hypot(group[i].x - group[j].x, group[i].y - group[j].y) / k) * mPx;
          const minDiam = Math.min(group[i].diam, group[j].diam);
          check(distPx >= minDiam * 0.95, `zoom ${zoom} ${label}: chevrons ${i} and ${j} overlap (distPx=${distPx.toFixed(2)} < diam=${minDiam.toFixed(2)})`);
        }
      }
    }
  }
}

if (failed > 0) {
  console.error(`FAILED (${failed} checks)`);
  process.exit(1);
}
console.log('ALL CHECKS PASSED');
