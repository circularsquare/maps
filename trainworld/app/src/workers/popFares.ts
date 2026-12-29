import { cityById, type CityId } from "../game/cities";
import { curveKnots, FARE_LIMIT, scaledKnots, perStopFare, transferFare } from "../game/fareCurve";
import { countryFareScales, faresIn, meanScale, roundedDefault } from "../game/fareDefault";
import { demandZones } from "../game/fareZones";
import { fareFactors, fareScale, fareWeight, marketFareWeight } from "../game/income";
import type { DemandNetwork } from "./demandProtocol";

/** The fare inputs for one population on this view of the network. A null city is the market. */
export function popFares(m: DemandNetwork, city: CityId | null) {
  let weight: number, factors: ReturnType<typeof fareFactors> | undefined;
  // T-1277, T-6525: riders weigh each km and boarding at the fare charged at its stop (`fareS`, `baseS`)
  // relative to this population's own multiple (`own`), so one-multiple networks send all 1s.
  let scale = 1, rounded: ReturnType<typeof roundedDefault> = null, own = { base: 1, rate: 1 };
  if (city === null) {
    // Pick the rate multiple with the most stops in this part of the network (ties by smaller value)
    if (m.fareS) {
      const counts = new Map<number, number>();
      for (let k = 0; k < m.stops.length; k++) {
        const r = m.fareS[m.stops[k]];
        counts.set(r, (counts.get(r) ?? 0) + 1);
      }
      let best = 1, bestN = -1;
      for (const [r, n] of counts) if (n > bestN || (n === bestN && r < best)) { best = r; bestN = n; }
      own = { base: best, rate: best };
      scale = best;
    }
    weight = marketFareWeight(m.fare.scales) / own.rate;
    factors = fareFactors(m.fare.scales, own.rate);
  } else {
    const country = cityById(city).country;
    weight = fareWeight(country);
    // T-3766: its own city's multiple with fares by city (`faresIn`), else its country's
    const here = faresIn(m.fare, city);
    scale = fareScale(country, here.scales);
    rounded = roundedDefault(here, country); // T-1662
    own = countryFareScales(country, here);
  }
  const nSt = m.stXY.length / 2, ownRateF = Math.fround(own.rate), ownBaseF = Math.fround(own.base);
  let anyRate = false, anyBase = false;
  for (let s = 0; s < nSt; s++) {
    if (Math.fround(m.fareS ? m.fareS[s] : 1) !== ownRateF) anyRate = true;
    if (Math.fround(m.baseS ? m.baseS[s] : 1) !== ownBaseF) anyBase = true;
  }
  let mul: Float32Array;
  if (anyRate) {
    mul = new Float32Array(2 * m.stops.length);
    const bk = m.back ?? m.stops;
    let o = 0;
    for (let l = 0; l < m.lineN.length; l++) {
      const n = m.lineN[l];
      for (let k = 0; k < n; k++) {
        const s0 = m.stops[o + k], s0Next = k + 1 < n ? m.stops[o + k + 1] : s0, r0 = 2 * o + k;
        const f0 = meanScale(m.fareS ? m.fareS[s0] : 1, m.fareS ? m.fareS[s0Next] : 1), w0 = m.fareW ? m.fareW[r0] : 1;
        mul[r0] = Math.fround(f0) === ownRateF ? w0 : w0 * (f0 / own.rate);
        const s1 = bk[o + n - 1 - k], s1Next = k + 1 < n ? bk[o + n - 2 - k] : s1, r1 = 2 * o + n + k;
        const f1 = meanScale(m.fareS ? m.fareS[s1] : 1, m.fareS ? m.fareS[s1Next] : 1), w1 = m.fareW ? m.fareW[r1] : 1;
        mul[r1] = Math.fround(f1) === ownRateF ? w1 : w1 * (f1 / own.rate);
      }
      o += n;
    }
  } else mul = m.fareW ?? new Float32Array(0);
  const baseAt = new Float32Array(anyBase ? nSt : 0);
  if (anyBase) {
    for (let s = 0; s < nSt; s++) {
      const sb = m.baseS ? m.baseS[s] : 1;
      baseAt[s] = Math.fround(sb) === ownBaseF ? 1 : sb / own.base;
    }
  }
  const perStop = perStopFare(m.fare) * scale;
  const stopAt = perStop && anyRate ? Float32Array.from({ length: nSt }, (_, s) => (m.fareS?.[s] ?? 1) / own.rate) : undefined;
  const base = rounded ? rounded.base : m.fare.base * scale;
  return {
    ...(perStop ? { perStop, stopAt } : {}),
    weight, factors, limit: [FARE_LIMIT.base, FARE_LIMIT.perKm] as const,
    base, perKm: rounded ? rounded.perKm : m.fare.perKm * scale,
    mul, baseMul: m.baseW ?? new Float32Array(0), baseAt,
    curve: rounded ? curveKnots(rounded) : scaledKnots(m.fare, scale),
    zones: demandZones(m.fare, m.fz, own.rate, { dist: m.fzDist, passOff: m.fzPassOff, pass: m.fzPass }),
    // The market changes lines free. A local transfer never costs more than the base charged.
    transfer: city === null ? 0 : Math.min(transferFare(m.fare) * scale, base),
  };
}
