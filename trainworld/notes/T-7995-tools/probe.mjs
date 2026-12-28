// T-7995, T-8004: one game's figures on an ordinary weekday, written to <folder>/<save>-<run>.json.
// With the save open and `wait.final()` answered:
//   node trainworld/checks/play.mjs do 'import("file:///<this file>").then((m) => m.probe(page, "<save>", "<run>", "<folder>"))' --port <port> --timeout 160 --full
// It writes nothing and answers { ok: false, wait } while the game is still settling: ask again. The folder has to exist,
// and a file already there is never written over. tables.py reads what it writes.
import { writeFileSync } from 'node:fs';

export async function probe(page, save, run, folder) {
  const got = await page.evaluate(read);
  if (got.wait) return { ok: false, wait: got.wait };
  const file = `${folder}/${save}-${run}.json`;
  writeFileSync(file, JSON.stringify({ save, run, ...got }), { flag: 'wx' });
  const n = got.network, sum = (k) => got.lines.reduce((a, l) => a + l[k], 0);
  return {
    file, next: got.next, version: got.version, network: n,
    checkProfit: sum('fares') - sum('running') - n.upkeep - n.upRiders - n.upTrains - n.profit,
    checkUse: [sum('use') - n.upRiders, got.nodes.reduce((a, x) => a + x.use, 0) - n.upRiders], checkWear: sum('wear') - n.upTrains, longerOfLines: sum('longer') - n.longer,
    trackFlat: got.trackFlat, pools: got.pools, notes: got.notes.slice(0, 5), nNotes: got.notes.length,
    status: got.lines.reduce((a, l) => { a[l.status] = (a[l.status] ?? 0) + 1; return a; }, {}),
    noAlight: got.lines.filter((l) => l.riders > 0 && l.stops.every((s) => s[2] === null)).length, countries: Object.keys(got.scales),
  };
}

// T-8004's runs D and E: the close-stop lines switched by one `lineType` edit a line, in the open game. D: the lines the
// load question offers (T-7985's plan, step 2). E, after D: close-stop High speed lines too.
//   do 'import("file:///<this file>").then((m) => m.switchLines(page, edit, "D"))'
export async function switchLines(page, edit, run) {
  const switched = [], refused = [];
  for (const { num, name, from, to, cars, spacing } of await page.evaluate(closeStops, run)) {
    const got = await edit({ op: 'lineType', line: num, type: to });
    (got?.ok === false ? refused : switched).push({ num, name, from, to, cars, spacing, ...(got?.ok === false ? { why: got } : {}) });
  }
  return { switched, refused };
}

// runs in the page
async function closeStops(run) {
  const [ts, wd] = await Promise.all(['trackSpecs', 'world'].map((p) => import(`/src/game/${p}.ts`)));
  const w = wd.world.value;
  return w.save.lines.flatMap((l) => {
    const st = w.lineStats[l.id], at = st?.stopS?.[0];
    if (st?.type !== (run === 'D' ? 'train' : 'highSpeed') || !(at?.length >= 2)) return [];
    const spacing = (at[at.length - 1] - at[0]) / (at.length - 1), close = spacing > 0 && spacing < 2550 && st.cars <= ts.TRAIN_TYPES.metro.maxCars;
    const to = close ? 'metro' : run === 'E' && spacing > 0 && spacing < 8000 ? 'train' : null;
    return to ? [{ num: Number(l.num), name: l.name, from: st.type, to, cars: st.cars, spacing: Math.round(spacing) }] : [];
  });
}

// runs in the page
async function read() {
  const mod = (p) => import(`/src/game/${p}.ts`);
  const [dm, mo, pe, rm, rr, inc, cit, zp, zo, ia, st0, lr, fl, per, tk, ts, tb, wd, mr] = await Promise.all(
    ['demand', 'money', 'profitEstimate', 'regionMoney', 'regionRules', 'income', 'cities', 'zonePlace', 'zones', 'inactiveCities', 'stops', 'lineRuns', 'fleets', 'periods', 'trackKinds', 'trackSpecs', 'trackBuild', 'world', 'moneyRules'].map(mod));
  const HRS = per.PERIOD_HOURS;
  // ---- settled? `wait.final()` waits neither for the countries' prices nor, on a big save, for a first solve with lines in it
  const z0 = zo.zonesLoaded.value, v0 = dm.demandByDay.value[0]?.view?.version, t0 = mo.moneyState.value?.upkeep.total;
  await new Promise((r) => setTimeout(r, 6000));
  const w = wd.world.value, m = mo.moneyState.value, dv = dm.demandByDay.value[0]?.view, income = mo.incomeByDay.value[0];
  const byId = new Map(w.save.stations.map((s) => [s.id, s]));
  const zoneOf = (s) => zp.stationZone(s) ?? '';
  const place = (z) => ({ zone: z, country: cit.zoneCountry(z) ?? '', scale: rr.upkeepScaleAt(z), inactive: ia.isInactive(z) });
  const built = w.save.stations.filter((s) => s.built);
  const upEdges = w.edges.reduce((a, e) => a + rr.edgeUpkeepHere(w, e, m), 0);
  const upNodes = built.reduce((a, s) => a + rr.nodeUpkeepHere(m, s), 0);
  const upBus = w.save.lines.reduce((a, l) => { const b = w.lineStats[l.id]?.bus; return a + (b?.built && !b.ferry ? rr.busUpkeepHere(w, l.id, m) : 0); }, 0);
  const total = m.upkeep.total * 1e6, off = (upEdges + upNodes + upBus) / total - 1;
  const wait = [];
  if (zo.zonesLoaded.value !== z0) wait.push('zones still loading');
  if (dm.marketDue.value) wait.push('market due');
  if (!dv?.final) wait.push('weekday view not final');
  const missing = w.save.lines.filter((l) => w.lineStats[l.id]?.status === 'running' && !dv?.lines.has(l.id)).length;
  if (missing) wait.push(`${missing} running lines without figures`);
  if (dv?.version !== v0) wait.push('view moved');
  if (m.upkeep.total !== t0) wait.push('upkeep moved');
  if (dm.demandUpdating.value) wait.push('demand updating');
  if (dm.finalWorld.value < dm.networkWorld.value) wait.push(`final world ${dm.finalWorld.value} < ${dm.networkWorld.value}`);
  if (!(Math.abs(off) < 1e-3)) wait.push(`upkeep sum off by ${off}: edges ${upEdges} nodes ${upNodes} bus ${upBus} total ${total}`);
  if (wait.length) return { wait };
  // ---- the network
  const T = ts.TRAIN_TYPES;
  const day = (r) => r.reduce((a, v, p) => a + v * HRS[p], 0);
  const longer = dv.purposes?.get('longer')?.lines;
  // ---- each line
  const shares = rm.lineShares.value;
  const lines = [];
  const notes = [];
  const useAt = new Map(); // by station, US$ a day: what riders add to its upkeep
  if (!longer) notes.push('no boardings on longer trips in this view');
  for (const l of w.save.lines) {
    const st = w.lineStats[l.id], d = dv.lines.get(l.id), li = income.lines.get(l.id), sh = shares.get(l.num);
    const running = st.status === 'running', rail = !!st.type;
    const held = Array.from((await window.tw.client.query({ what: 'lineHeld', line: l.num })) ?? []);
    const waits = []; for (let k = 0; k * 14 < held.length; k++) waits.push(held[k * 14]);
    const spec = rail ? T[st.type] : null;
    const cost0 = day(l.runCost);
    const stops = lr.runsOf(l.stops, st), sep = !!st.backRun;
    let on = null, offs = null, rowsBad = 0;
    // the trips were solved on the service the line runs now
    if (running && d) {
      if (!d.runCost || d.runCost.some((v, p) => Math.abs(v - l.runCost[p]) > 1e-6 * Math.max(1, l.runCost[p]))) notes.push(`${l.name}: STALE run cost ${d.runCost} now ${l.runCost}`);
      if (rail && Math.abs(d.cars - st.cars * (st.type === 'tram' ? 1 : spec.ridersScale)) > 1e-6) notes.push(`${l.name}: STALE cars ${d.cars} now ${st.cars} x ${spec.ridersScale}`);
      const sum = (rows) => {
        if (!rows?.length) return null;
        const out = stops.map(() => 0);
        for (const q of rows) {
          if (q.length !== (sep ? stops.length : 2 * stops.length)) { rowsBad++; continue; }
          for (let k = 0; k < stops.length; k++) out[k] += lr.atStop(q, k, sep);
        }
        return out;
      };
      on = sum(d.board); offs = sum(d.alight);
      if (rowsBad) notes.push(`${l.name}: ${rowsBad} rows of another length`);
    }
    const c = new Map();
    for (const id of l.stops) { const s = st0.stopsById(w).get(id); if (s) { const z = cit.zoneCountry(zoneOf(s)) ?? ''; c.set(z, (c.get(z) ?? 0) + 1); } }
    // the riders' upkeep at train stations and ports apart: the $10 rate is theirs alone
    let useTrain = 0;
    for (const { id, per: p } of mr.useByStop(w, l, d, m)) {
      const v = p.reduce((a, x) => a + x, 0) * m.economy, s = byId.get(id);
      useAt.set(id, (useAt.get(id) ?? 0) + v);
      if (!s.tram && !s.brt) useTrain += v;
    }
    lines.push({
      use: li ? day(li.use) * 1e6 : 0, useTrain, wear: pe.lineWearADay(l, st),
      id: l.id, num: l.num, name: l.name, letter: l.letter, country: [...c].sort((a, b) => b[1] - a[1]).map((x) => x[0]).join('+'),
      type: st.type ?? (st.bus?.ferry ? 'ferry' : 'bus'), status: st.status, issue: st.issue, cars: st.cars,
      auto: !!st.rows?.auto, autoS: st.rows?.auto ?? null, daily: !!st.daily, trains: st.trainsNeeded, rowTrains: st.rows?.trains, tphP: Array.from(l.tphP), trainsDay: per.trainsADay(l.tphP), trainsHours: day(l.tphP),
      km: st.km, lapKm: st.lapKm, runS: st.fromStartS.at(-1) ?? null, roundTripS: st.roundTripS, roundTrip: st.rows?.roundTrip, delay: st.rows?.delay, nStops: l.stops.length, top: Math.max(0, ...st.stretches.map((x) => x.reached)),
      riders: d?.ridersPerDay ?? 0, longer: longer?.get(l.id)?.ridersPerDay ?? 0, fullest: d?.fullestPct ?? 0, fares: li ? day(li.perHour) * 1e6 : 0,
      running: pe.lineRunningADay(l), runFactor: rm.lineRunFactor(l.num), runWorld: cost0,
      upkeep: st.upkeep * rm.lineUpkeepFactor(l.num), upkeepWorld: st.upkeep, upkeepFactor: rm.lineUpkeepFactor(l.num),
      busUpkeep: st.bus?.built && !st.bus.ferry ? rr.busUpkeepHere(w, l.id, m) : 0,
      run: sh?.run ?? [], ride: sh?.ride ?? [], heldWaits: waits,
      trainKm: spec ? cost0 / ((spec.runTrainKm + st.cars * spec.runCarKm) * m.economy) : null,
      stops: stops.map((id, k) => [byId.has(id) ? id : null, on?.[k] ?? 0, offs?.[k] ?? null]), back: st.backStops ?? null,
    });
  }
  const edges = w.edges.filter((e) => e.built).map((e) => ({
    id: e.id, kind: tk.specOf(e).name, km: e.lengthM / 1000, tracks: e.tracks, planned: e.plannedSlots?.length ?? 0, lo: e.levelMin, hi: e.levelMax,
    ...rr.upkeepRateAt(e, m), factor: tk.specOf(e).upkeep, cut: tk.specOf(e).upkeepCut, here: rr.edgeUpkeepHere(w, e, m), world: rr.edgeUpkeepAt(e, m), lines: e.lines, ...place(rr.edgeZone(w, e)),
  }));
  // flat track upkeep by kind, before any cut: `world` at world prices, `here` as charged
  const trackFlat = {};
  for (const e of edges) {
    const k = trackFlat[e.kind] ??= { km: 0, world: 0, here: 0 };
    k.km += e.km; k.world += e.world; k.here += e.here;
  }
  const nodes = built.map((s) => ({
    id: s.id, name: s.name, kind: s.port ? 'port' : s.brt ? 'bus' : s.tram ? 'tram' : 'train', level: s.level, under: tk.blendLevels(s.level, (x) => (x < 0 ? 1 : 0)),
    one: !!s.onePlatform, ups: s.upgradeUpkeep ?? 0, here: rr.nodeUpkeepHere(m, s), world: rr.nodeUpkeepOf(m, s), use: useAt.get(s.id) ?? 0, ...place(zoneOf(s)),
  }));
  return {
    next: tb.nextRules(), version: dv.version, zones: zo.zonesLoaded.value, day: dv.day, types: JSON.parse(JSON.stringify(T)), clock: window.tw.clock.now(), economy: m.economy, single: m.upkeepSingle,
    network: {
      rides: dv.railTripsPerDay, trips: dv.tripsPerDay, boardings: [...dv.lines.values()].reduce((a, x) => a + x.ridersPerDay, 0), longer: longer ? [...longer.values()].reduce((a, x) => a + x.ridersPerDay, 0) : 0,
      // `upkeep` is the flat part alone; riders' and trains' are beside it
      fares: day(income.perHour) * 1e6, running: pe.runningADay(w), upkeep: total, upRiders: day(income.use) * 1e6, upTrains: w.save.lines.reduce((a, l) => a + pe.lineWearADay(l, w.lineStats[l.id]), 0), profit: pe.dayProfit(w, income, m), cash: m.cash, mode: m.mode, loan: m.loan, upEdges, upNodes, upBus, upkeepOff: off,
    },
    pools: fl.FLEETS.map((f) => ({ f, ...fl.fleetStock(m, f) })).filter((x) => x.owned || x.needed), trackFlat,
    inactive: [...new Set([...nodes, ...edges].filter((x) => x.inactive).map((x) => x.zone))], scales: Object.fromEntries([...new Set(nodes.map((n) => n.country))].map((c) => [c, { up: inc.upkeepScale(c), run: inc.runScale(c) }])),
    lines, edges, nodes, notes,
  };
}
