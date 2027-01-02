// What the pool deals the workers (T-4650, split from demandClient.ts): the periods each solving worker owns and a
// service packed into the network the workers solve.

import { PERIODS, TIMES_PER_STOP } from "../game/periods";
import { lineFareMul, ownLineFare } from "../game/fareCurve";
import { cityFareScales } from "../game/fareDefault";
import { getWorldFrame } from "../game/cities";
import { stationFareCity } from "../game/moneyRules";
import { LEVEL } from "./demandClusters";
import type { DemandNetwork } from "./demandProtocol";
import { LineKind } from "./lineKind";
import type { Service, Solve } from "./demandClient";

export const PERIOD_STRIDE = 6;

/**
 * The periods solving worker `i` of `n` owns: by index (`q % n`), unless that gives one worker both
 * periods of a demand level (2 workers: high demand's three), when they are dealt out level by level. An edit
 * to one level's trains re-solves only that level's periods (T-124), so they go to different workers.
 */
export function periodsOfWorker(i: number, n: number): number[] {
  // T-3542: two workers deal the morning with the evening and night and the midday with the
  // afternoon: a rush edit (four rows: morning and afternoon) then waits on one period, high
  // demand's three still go two to one worker, and each worker has the same work as before
  // (`PERIOD_COST`); any more workers already part morning and afternoon by index
  if (n === 2 && PERIODS.length === 5) return i === 0 ? [0, 3, 4] : [1, 2];
  const qs = PERIODS.map((_, q) => q);
  const clash = qs.some((q) => qs.some((s) => s > q && PERIODS[s].demand === PERIODS[q].demand && s % n === q % n));
  const order = clash ? qs.slice().sort((a, b) => LEVEL[PERIODS[a].demand] - LEVEL[PERIODS[b].demand] || a - b) : qs;
  return order.filter((_, k) => k % n === i).sort((a, b) => a - b);
}

function lineKind(l: Service["lines"][number]): number {
  if (l.ferry) return LineKind.Ferry;
  if (l.catches) return LineKind.Bus;
  if (l.tram) return LineKind.Tram;
  return l.cable ? LineKind.Cable : LineKind.Train;
}

/** Pack a service for the workers; lines naming a station that is not in the list are left out. */
export function packService(svc: Service): { net: DemandNetwork; layout: Solve["layout"]; ids: { lines: string[]; stations: string[] } } {
  const index = new Map(svc.stations.map((s, i) => [s.id, i]));
  const street = new Set(svc.stations.filter((s) => s.street).map((s) => s.id));
  // T-4897: an asymmetric exact line (`backRun`) expands into two one-way lines (dir 1 disabled via SPAN_PASS = -1)
  type PackedLine = (typeof svc.lines)[number] & { backOf?: string; on?: [number, number] };
  const SPAN_PASS = -1, NO_ON = 0xffffffff;
  const lines: PackedLine[] = [];
  for (const l of svc.lines) {
    if (l.stops.length < 2 || !l.stops.every((s) => index.has(s))) continue;
    const br = l.backRun;
    if (!br || br.stops.length < 2 || !br.stops.every((s) => index.has(s))) {
      const p = lines.length;
      const on: [number, number] | undefined = l.runsOn
        ? [l.runsOn[0] >= 0 ? 2 * p + l.runsOn[0] : NO_ON, l.runsOn[1] >= 0 ? 2 * p + l.runsOn[1] : NO_ON]
        : undefined;
      lines.push(on ? { ...l, on } : l);
      continue;
    }
    const n0 = l.stops.length, n1 = br.stops.length;
    const p0 = lines.length, p1 = p0 + 1;
    const slot = [2 * p0, 2 * p1];
    const on0: [number, number] | undefined = l.runsOn && l.runsOn[0] >= 0 ? [slot[l.runsOn[0]], NO_ON] : undefined;
    const on1: [number, number] | undefined = l.runsOn && l.runsOn[1] >= 0 ? [slot[l.runsOn[1]], NO_ON] : undefined;
    const zeroHops = (n: number) => Array.from({ length: PERIODS.length }, () => new Array<number>(n - 1).fill(0));
    const zeroDwell = (n: number) => Array.from({ length: PERIODS.length }, () => new Array<number>(n).fill(0));
    const oneWaySpan = (n: number, src?: number[]) => {
      const out = new Array<number>(PERIODS.length * 2 * n).fill(SPAN_PASS);
      for (let q = 0; q < PERIODS.length; q++) for (let k = 0; k < n; k++) out[q * 2 * n + k] = src ? src[q * n + k] : 1;
      return out;
    };
    const oneWayGaps = (n: number, src?: number[]) => {
      if (!src) return undefined;
      const out = new Array<number>(PERIODS.length * 2 * n).fill(1);
      for (let q = 0; q < PERIODS.length; q++) for (let k = 0; k < n; k++) out[q * 2 * n + k] = src[q * n + k];
      return out;
    };
    const oneWayIslands = (n: number, src?: number[]) => {
      if (!src) return undefined;
      const out = new Array<number>(2 * n).fill(0);
      for (let k = 0; k < n; k++) out[k] = src[k];
      return out;
    };
    lines.push({
      ...l, back: undefined, backRun: undefined, on: on0,
      hopS: [l.hopS[0], zeroHops(n0)], dwellS: [l.dwellS[0], zeroDwell(n0)],
      ...(l.hopKm ? { hopKm: [l.hopKm[0], new Array<number>(n0 - 1).fill(0)] } : {}),
      ...(l.passFares ? { passFares: [l.passFares[0], []] } : {}),
      span: oneWaySpan(n0, l.span), gaps: oneWayGaps(n0, l.gaps), islands: oneWayIslands(n0, l.islands),
    });
    lines.push({
      ...l, id: `${l.id}:back`, backOf: l.id, stops: br.stops, back: undefined, backRun: undefined, on: on1,
      hopS: [br.hopS, zeroHops(n1)], dwellS: [br.dwellS, zeroDwell(n1)],
      hopKm: [br.hopKm, new Array<number>(n1 - 1).fill(0)],
      ...(br.passFares ? { passFares: [br.passFares, []] } : { passFares: undefined }),
      span: oneWaySpan(n1, br.span), gaps: oneWayGaps(n1, br.gaps), islands: oneWayIslands(n1, br.islands),
    });
  }
  const nStops = lines.reduce((a, l) => a + l.stops.length, 0);
  const kind = Uint8Array.from(lines, lineKind);
  const net: DemandNetwork = {
    stXY: new Float32Array(svc.stations.flatMap((s) => [s.x, s.y])),
    // a station without a complex number is one of its own: numbered past every complex
    complex: new Uint32Array(svc.stations.map((s, i) => s.complex ?? svc.stations.length + i)),
    ...(svc.stations.some((s) => s.upgrades) ? { ups: Uint8Array.from(svc.stations, (s) => s.upgrades ?? 0) } : {}),
    // T-3740: the stations' fare zones, only where the fares have areas and a station has one
    ...(svc.fare.zones?.length && svc.stations.some((s) => s.fare) ? { fz: Uint32Array.from(svc.stations, (s) => s.fare ?? 0) } : {}),
    ...(svc.passages?.length ? { passages: Uint32Array.from(svc.passages.filter(([p, q]) => index.has(p) && index.has(q)).flatMap(([p, q]) => [index.get(p)!, index.get(q)!])) } : {}),
    ...(svc.apart?.length ? { apart: Uint32Array.from(svc.apart.filter(([p, q]) => index.has(p) && index.has(q)).flatMap(([p, q]) => [index.get(p)!, index.get(q)!])) } : {}),
    lineN: new Uint32Array(lines.map((l) => l.stops.length)),
    stops: new Uint32Array(nStops),
    times: new Float32Array(TIMES_PER_STOP * nStops),
    tph: new Float32Array(lines.flatMap((l) => l.tph)),
    cars: new Float32Array(lines.map((l) => l.cars)),
    fare: svc.fare,
    ...(svc.borders ? { borders: svc.borders } : {}),
    hopKm: new Float32Array(2 * nStops),
    span: lines.some((l) => l.span) ? new Float32Array(PERIODS.length * 2 * nStops).fill(1) : new Float32Array(0),
    // T-4514: the shared stretches' gaps, only where one is past 1
    ...(lines.some((l) => l.gaps) ? { gaps: new Float32Array(PERIODS.length * 2 * nStops).fill(1) } : {}),
    // T-3978: island platform ids per route node, only where some line stops at an island
    ...(lines.some((l) => l.islands) ? { islands: new Uint32Array(2 * nStops) } : {}),
    ...(kind.some((k) => k !== LineKind.Train) ? { kind } : {}),
    ...(street.size ? { streetStops: Uint8Array.from(lines.flatMap((l) => l.stops.map((s) => (street.has(s) ? 1 : 0)))) } : {}),
  };
  // T-3348: run 1's stations, only where a line has a platform beside for its way back
  const backOf = (l: (typeof lines)[number]) => (l.back?.length === l.stops.length && l.back.every((s) => index.has(s)) ? l.back : null);
  if (lines.some((l) => backOf(l))) net.back = new Uint32Array(nStops);
  // T-6632: carry-on continuations per packed line and direction, only where any run carries on
  if (lines.some((l) => l.on)) net.on = new Uint32Array(2 * lines.length).fill(NO_ON);
  // T-1626, T-2195: a high-speed, ferry or bus line's route nodes charge its multiplier, only where one is not 1;
  // T-3567: times the line's own
  const perNode = (muls: number[]) => {
    const w = new Float32Array(2 * nStops).fill(1);
    let o = 0;
    lines.forEach((l, i) => {
      if (muls[i] !== 1) w.fill(muls[i], 2 * o, 2 * (o + l.stops.length));
      o += l.stops.length;
    });
    return w;
  };
  const muls = lines.map((l, i) => lineFareMul({ id: l.id, railFare: l.railFare, ferry: kind[i] === LineKind.Ferry, boat: l.boat, bus: kind[i] === LineKind.Bus, brt: l.brt }, svc.fare));
  if (muls.some((m) => m !== 1)) net.fareW = perNode(muls);
  // T-3578: the line's own multiple scales the base too, a trip paying it times the largest of its lines'
  const own = lines.map((l) => ownLineFare(svc.fare, l.id));
  if (own.some((m) => m !== 1)) net.baseW = perNode(own);
  // T-6525: per-station fare multiples from each station's settled zone, so riders weigh the exact fares charged
  const fareS = new Float32Array(svc.stations.length), baseS = new Float32Array(svc.stations.length);
  svc.stations.forEach((s, i) => {
    const z = s.zone ?? (() => { const [lng, lat] = getWorldFrame().toLonLat(s.x, s.y); return stationFareCity({ id: s.id, lng, lat }); })();
    const m = cityFareScales(z, svc.fare);
    fareS[i] = m.rate;
    baseS[i] = m.base;
  });
  if (fareS.some((v) => v !== 1)) net.fareS = fareS;
  if (baseS.some((v) => v !== 1)) net.baseS = baseS;
  const span = net.span!, stayS = new Float32Array(PERIODS.length * 2 * nStops);
  const passAt = new Map<number, number[]>();
  const layout: Solve["layout"] = [];
  let a = 0;
  for (let li = 0; li < lines.length; li++) {
    const l = lines[li];
    const n = l.stops.length;
    const back = net.back ? backOf(l) : null;
    layout.push({ id: l.id, o: 2 * a, n, stops: l.stops, ...(back ? { back } : {}), ...(l.backOf ? { backOf: l.backOf } : {}) });
    l.stops.forEach((s, k) => (net.stops[a + k] = index.get(s)!));
    if (net.back) (back ?? l.stops).forEach((s, k) => (net.back![a + k] = index.get(s)!));
    if (l.on) { net.on![2 * li] = l.on[0]; net.on![2 * li + 1] = l.on[1]; }
    // T-3542: per demand period
    for (let q = 0; q < PERIODS.length; q++) {
      const at = (run: number) => TIMES_PER_STOP * a + (run * PERIODS.length + q) * n;
      const h0 = l.hopS[0]?.[q] ?? [], d0 = l.dwellS[0]?.[q] ?? [];
      const h1 = l.hopS[1]?.[q] ?? [], d1 = l.dwellS[1]?.[q] ?? [];
      for (let k = 0; k < n - 1; k++) net.times[at(0) + k] = (h0[k] ?? 0) + (d0[k] ?? 0);
      // run 1 travels the stops reversed: its j-th hop leaves stop n - 1 - j
      for (let j = 0; j < n - 1; j++) net.times[at(1) + n - 1 - j] = (h1[j] ?? 0) + (d1[j] ?? 0);
      if (l.normalDwellS !== undefined) {
        // rounded as `times` are, so a normal stop's float noise is no extra time
        const o = q * 2 * nStops + 2 * a, extra = (d = 0) => Math.max(0, Math.fround(d) - l.normalDwellS!);
        for (let k = 0; k < n - 1; k++) { stayS[o + k] = extra(d0[k]); stayS[o + n + k] = extra(d1[k]); }
      }
      // T-6632: stand at an end where trains carry on into another run (or the same run on a circle)
      if (l.on) {
        if (l.on[0] !== NO_ON) net.times[at(0) + n - 1] = l.onS?.[l.backOf ? 1 : 0] ?? 1;
        if (l.on[1] !== NO_ON) net.times[at(1)] = l.onS?.[1] ?? 1;
      }
    }
    // Fare distances use actual track length. Old/test snapshots fall back to station distance.
    for (let run = 0; run < 2; run++) for (let k = 0; k < n - 1; k++) {
      const i = run === 0 ? k : n - 1 - k, j = run === 0 ? k + 1 : n - 2 - k;
      const from = svc.stations[index.get(l.stops[i])!], to = svc.stations[index.get(l.stops[j])!];
      net.hopKm[2 * a + run * n + k] = l.hopKm?.[run]?.[k] ?? Math.hypot(to.x - from.x, to.y - from.y) / 1000;
    }
    // T-3758: the stations each route node's trains pass to the next stop, as `hopKm`
    if (net.fz && l.passFares) for (let run = 0; run < 2; run++) for (let k = 0; k < n - 1; k++) {
      const c = l.passFares[run]?.[k];
      if (c?.length) passAt.set(2 * a + run * n + k, c);
    }
    if (l.span?.length === PERIODS.length * 2 * n) {
      for (let q = 0; q < PERIODS.length; q++) for (let r = 0; r < 2 * n; r++) span[q * 2 * nStops + 2 * a + r] = l.span[q * 2 * n + r];
    }
    if (net.gaps && l.gaps?.length === PERIODS.length * 2 * n) {
      for (let q = 0; q < PERIODS.length; q++) for (let r = 0; r < 2 * n; r++) net.gaps[q * 2 * nStops + 2 * a + r] = l.gaps[q * 2 * n + r];
    }
    if (net.islands && l.islands?.length === 2 * n) {
      for (let r = 0; r < 2 * n; r++) net.islands[2 * a + r] = l.islands[r];
    }
    a += n;
  }
  if (stayS.some((v) => v > 0)) net.stayS = stayS;
  // T-1464: each stop's stretch of bus route, parallel to the stops
  if (lines.some((l) => l.catches)) {
    const pts: number[] = [];
    net.catchN = new Uint32Array(nStops);
    let k = 0;
    for (const l of lines) {
      for (let j = 0; j < l.stops.length; j++, k++) {
        const c = l.catches?.[j] ?? [];
        net.catchN[k] = c.length / 2;
        for (const v of c) pts.push(v);
      }
    }
    net.catchXY = new Float32Array(pts);
  }
  // T-3758: lines paying the distance fare and the stations passed, only with fare zones
  if (net.fz) {
    if (lines.some((l) => l.fareDist)) net.fzDist = Uint8Array.from(perNode(lines.map((l) => (l.fareDist ? 0 : 1))), (v) => (v === 0 ? 1 : 0));
    if (passAt.size) {
      const off = new Uint32Array(2 * nStops + 1), codes: number[] = [];
      for (let r = 0; r < 2 * nStops; r++) { for (const c of passAt.get(r) ?? []) codes.push(c); off[r + 1] = codes.length; }
      net.fzPassOff = off;
      net.fzPass = Uint32Array.from(codes);
    }
  }
  return { net, layout, ids: { lines: layout.map((l) => l.id), stations: svc.stations.map((s) => s.id) } };
}
