// T-3556: the harness's reads, run inside the game's page. Each is a self-contained function of one
// JSON argument returning JSON (the driver sends its source to the page), so a later in-page API can
// carry the same list. Two kinds, kept apart:
//   SEE:   what a player can see on screen, as shown (strings verbatim, keyed by their visible label)
//   STATE: named reads of game state for asserts where the screen is not enough; never for outside agents
// The map's own projection (window.tw.map, MapLibre) converts lon/lat and page pixels, so both are exact.
// Game functions come from window.tw so reads also work on production builds without /src imports.

/** @typedef {[number, number]} LngLat */

export const SEE = {
  /** the open panel (#inspector): title, subtitle, label/value rows, tables, alerts, button names, all text */
  panel: () => {
    const el = document.querySelector('#inspector');
    if (!el || !el.textContent.trim()) return null;
    const txt = (e) => (e?.innerText ?? '').replace(/[ \t]+/g, ' ').trim();
    const rows = {};
    for (const li of el.querySelectorAll('ul.rows > li')) {
      const label = txt(li.querySelector(':scope > .grow'));
      if (!label) continue;
      const rest = [...li.children].filter((c) => !c.classList.contains('grow')).map(txt).filter(Boolean).join(' ');
      rows[label] = rest;
    }
    const tables = [...el.querySelectorAll('table')].map((t) => {
      const all = [...t.rows].map((r) => [...r.cells].map(txt));
      return { cls: t.className, head: all[0] ?? [], rows: all.slice(1) };
    });
    // the name in the title row (a line's or a station's), else the row's first word longer than a badge's letter
    const head = el.querySelector('.title');
    const name = head?.querySelector('.name, input');
    return {
      title: name ? (name.value ?? txt(name)) : txt(head).split('\n').find((l) => l.length > 1) ?? '',
      subtitle: txt(el.querySelector('.sub')),
      rows,
      tables,
      alerts: [...el.querySelectorAll('.alerts li, .alert')].map(txt).filter(Boolean),
      buttons: [...el.querySelectorAll('button')].map((b) => (b.getAttribute('aria-label') || txt(b)).split('\n')[0]).filter(Boolean),
      text: txt(el),
    };
  },
  /** the selected line's panel: its schedule table as rows of { demand, trains, headway } and each stop's row */
  line: () => {
    const el = document.querySelector('#inspector');
    const t = el?.querySelector('table.sched');
    if (!t) return null;
    const txt = (e) => (e?.innerText ?? '').replace(/\s+/g, ' ').trim();
    const head = [...t.rows[0].cells].map((c) => txt(c).toLowerCase());
    const schedule = [...t.rows].slice(1).map((r) => Object.fromEntries([...r.cells].map((c, i) => [head[i] || String(i), txt(c)])));
    const stops = [...el.querySelectorAll('[data-stop]')].map((li) => ({ name: txt(li.querySelector('.stop-name')), boardings: txt(li.querySelector('.n.num')), time: txt(li.querySelector('.t')) }));
    return { schedule, stops, red: [...t.querySelectorAll('.bad')].map(txt).filter(Boolean) };
  },
  /** the top bar's money: the figure and its hover */
  money: () => {
    const c = document.querySelector('.cash');
    return c ? { cash: c.innerText.trim(), tip: c.getAttribute('data-tip') ?? '' } : null;
  },
  /** the tool notes at the map's top: the mode, hints and the last notice, line by line */
  notes: () => [...document.querySelectorAll('#tool-notes p')].map((p) => ({ text: p.innerText.replace(/\s+/g, ' ').trim(), bad: p.classList.contains('bad') })),
  /** the map's top row: the demand status tag and the busy tag */
  status: () => (document.querySelector('.sky-status')?.innerText ?? '').replace(/\s+/g, ' ').trim(),
  /** the build tool picked in the Build tab ('' when none is lit), and the track or station bar's switches by name */
  toolbar: () => {
    const on = document.querySelector('.tool-pick button.on .tool-label');
    const bar = document.querySelector('.tool-bar');
    const pressed = {};
    for (const b of bar ? bar.querySelectorAll('button[aria-pressed]') : []) pressed[b.getAttribute('aria-label')] = b.getAttribute('aria-pressed') === 'true';
    const seg = bar ? [...bar.querySelectorAll('.group:not(.levels):not(.tb-count):not(.tb-kind) > button.on')].map((b) => b.innerText.trim()) : [];
    const advBtn = bar?.querySelector('button.tb-advanced');
    const steppers = {};
    for (const st of bar ? bar.querySelectorAll('.stepper') : []) {
      const more = st.querySelector('button[aria-label^="More "]');
      const key = more?.getAttribute('aria-label')?.slice(5);
      const val = st.querySelector('.v')?.innerText?.replace(/\s+/g, ' ').trim() ?? '';
      if (key) steppers[key] = val;
    }
    let moreTracks = null;
    for (const k of Object.keys(pressed)) {
      const m = /^(\d+)\s+tracks$/i.exec(k);
      if (m) { moreTracks = Number(m[1]); break; }
    }
    return {
      tool: on?.innerText.trim() ?? '',
      bar: bar?.getAttribute('aria-label') ?? '',
      pressed,
      type: seg[0] ?? '',
      price: bar?.querySelector('.price')?.innerText.replace(/\s+/g, ' ').trim() ?? '',
      advanced: advBtn?.getAttribute('aria-expanded') === 'true',
      steppers,
      moreTracks,
    };
  },
  /** T-5151: the selection bar (.blueprint-bar) for picked track/stations: buttons, track picture, limit */
  blueprintBar: () => {
    const bar = document.querySelector('.blueprint-bar');
    if (!bar) return null;
    const txt = (e) => (e?.innerText ?? '').replace(/\s+/g, ' ').trim();
    const pressed = {};
    const buttons = [...bar.querySelectorAll('button')].map((b) => {
      const label = (b.getAttribute('aria-label') || txt(b)).split('\n')[0].trim();
      const isPressed = b.hasAttribute('aria-pressed') ? b.getAttribute('aria-pressed') === 'true' : b.classList.contains('on');
      if (label) pressed[label] = isPressed;
      return { label, text: txt(b), pressed: isPressed, disabled: b.disabled, tip: b.getAttribute('data-tip') ?? null };
    });
    const tracks = [...bar.querySelectorAll('.track-picture g.tp-track')].map((g, index) => ({
      index,
      label: g.getAttribute('aria-label') ?? '',
      pressed: g.getAttribute('aria-pressed') === 'true',
    }));
    const addSide = [...bar.querySelectorAll('.track-picture button.tp-add')].map((b, i) => ({
      side: i === 0 ? 'top' : 'bottom',
      disabled: b.disabled,
      tip: b.getAttribute('data-tip') ?? null,
    }));
    const lim = bar.querySelector('.bp-limit');
    const limit = lim ? {
      on: lim.querySelector('button[aria-pressed]')?.getAttribute('aria-pressed') === 'true',
      value: txt(lim.querySelector('.stepper .v')) || null,
    } : null;
    const addTrack = buttons.find((b) => b.label === 'Add a track') ?? null;
    const rebuild = buttons.find((b) => b.label === 'Rebuild') ?? null;
    return {
      count: txt(bar.querySelector('.count')),
      length: txt(bar.querySelector(':scope > .num')),
      pressed,
      buttons,
      tracks,
      addSide,
      limit,
      addTrack: addTrack ? { disabled: addTrack.disabled, tip: addTrack.tip } : null,
      rebuild: rebuild ? { disabled: rebuild.disabled, tip: rebuild.tip } : null,
    };
  },
  /** T-5151: the station panel's platform picture (.platform-picture): platform slots, tracks, separate buttons */
  platformPicture: () => {
    const pic = document.querySelector('#inspector .platform-picture');
    if (!pic) return null;
    const txt = (e) => (e?.innerText ?? '').replace(/\s+/g, ' ').trim();
    const slots = [...pic.querySelectorAll('.pp-slot')].map((sl, index) => {
      const p = sl.querySelector('.pp-platform');
      return {
        index,
        gap: sl.getAttribute('data-gap') ?? '',
        hasPlatform: !!p,
        on: !!p && !p.classList.contains('add'),
        fixed: !!p && p.classList.contains('fixed'),
        held: !!p && p.classList.contains('held'),
        label: p?.getAttribute('aria-label') ?? null,
        tip: p?.getAttribute('data-tip') ?? null,
      };
    });
    const tracks = [...pic.querySelectorAll('.pp-track')].map((tr, index) => {
      const next = tr.nextElementSibling;
      const lines = next?.classList.contains('pp-lines') ? [...next.querySelectorAll('.chip')].map((c) => txt(c)) : [];
      return { index, tip: tr.getAttribute('data-tip') ?? null, lines };
    });
    const separateButtons = pic.querySelectorAll('.pp-sep').length;
    return { slots, tracks, separateButtons };
  },
  /** T-5151: the station panel's upgrade toggles (.upgrades) */
  upgrades: () => {
    const el = document.querySelector('#inspector .upgrades');
    if (!el) return null;
    return [...el.querySelectorAll('button')].map((b) => ({
      name: b.getAttribute('aria-label') ?? '',
      pressed: b.getAttribute('aria-pressed') === 'true',
      on: b.classList.contains('on'),
      planned: b.classList.contains('planned'),
      disabled: b.disabled,
      tip: b.getAttribute('data-tip') ?? null,
    }));
  },
  /** T-5151: exact stops and waypoints in an open line panel */
  exactStops: () => {
    const el = document.querySelector('#inspector');
    if (!el) return null;
    const txt = (e) => (e?.innerText ?? '').replace(/\s+/g, ' ').trim();
    const toggle = el.querySelector('button.exact-toggle');
    const ul = el.querySelector('ul.stops.exact');
    const stops = ul ? [...ul.querySelectorAll('li[data-station]')].map((li, index) => ({
      index,
      station: li.getAttribute('data-station'),
      name: txt(li.querySelector('.stop-name')),
      addWaypointOn: li.querySelector('button[aria-label^="Add a waypoint"]')?.getAttribute('aria-pressed') === 'true',
      addStopOn: li.querySelector('button[aria-label^="Add a stop"]')?.getAttribute('aria-pressed') === 'true',
    })) : [];
    const vias = [...el.querySelectorAll('ul.stops li.via')].map((li, index) => ({
      index,
      label: txt(li.querySelector('.stop-name')),
      canRemove: !!li.querySelector('button[aria-label="Remove waypoint"]'),
    }));
    const adding = txt(el.querySelector('ul.stops li.adding')) || null;
    return {
      hasToggle: !!toggle,
      exact: toggle?.getAttribute('aria-pressed') === 'true',
      editing: !!el.querySelector('#tool-notes') || !!el.querySelector('ul.stops button[aria-label^="Add a waypoint"]'),
      stops,
      vias,
      adding,
    };
  },
  /** T-5151: visible hover/build/refusal tags (.tool-tag) anywhere on the page */
  tags: () => [...document.querySelectorAll('.tool-tag')].filter((el) => {
    const s = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0 && el.innerText.trim().length > 0;
  }).map((el) => {
    const r = el.getBoundingClientRect();
    return {
      cls: el.className,
      bad: el.classList.contains('bad') || !!el.querySelector('.bad'),
      text: el.innerText.replace(/[ \t]+/g, ' ').trim(),
      x: Math.round(r.left),
      y: Math.round(r.top),
    };
  }),
  /** T-5151: combined visible player feedback: tool notes, hover/refusal tags, open confirmation modal, snap ring.
   * T-5237: `said`, the notices of the last 15 s with their age in s, gone ones too: a notice shows 7 s, and one that
   * came while a probe waited (a refusal) or after it read (crossovers built on leaving Edit stops) was missed */
  feedback: () => {
    const now = performance.now();
    const said = (window.tw?.noticeLog ?? []).filter((n) => now - n.at < 15000).map((n) => ({ text: n.text, bad: n.bad, ago: Math.round((now - n.at) / 100) / 10 }));
    const txt = (e) => (e?.innerText ?? '').replace(/[ \t]+/g, ' ').trim();
    const notes = [...document.querySelectorAll('#tool-notes p')].map((p) => ({ text: txt(p), bad: p.classList.contains('bad') }));
    const tags = [...document.querySelectorAll('.tool-tag')].filter((el) => {
      const s = getComputedStyle(el);
      const r = el.getBoundingClientRect();
      return s.display !== 'none' && s.visibility !== 'hidden' && r.width > 0 && r.height > 0 && el.innerText.trim().length > 0;
    }).map((el) => ({ cls: el.className, bad: el.classList.contains('bad') || !!el.querySelector('.bad'), text: txt(el) }));
    const dlg = document.querySelector('dialog.confirmation[open]');
    const ask = dlg ? {
      title: txt(dlg.querySelector('#confirmation-title')),
      text: txt(dlg.querySelector('#confirmation-text')),
      lines: [...dlg.querySelectorAll('.confirmation-lines li')].map((li) => txt(li).replace(/\s+/g, ' ')).filter(Boolean),
      buttons: [...dlg.querySelectorAll('button')].map(txt).filter(Boolean),
    } : null;
    const ringEl = document.querySelector('.snap-ring');
    const ring = ringEl && getComputedStyle(ringEl).display !== 'none' ? {
      cls: ringEl.className,
      x: Math.round(ringEl.getBoundingClientRect().left),
      y: Math.round(ringEl.getBoundingClientRect().top),
    } : null;
    return { notes, tags, ask, ring, said };
  },
  /** Structured rows require the debug hook on dev and built pages alike. */
  invariants: () => window.tw.invariants(),
};

export function formatInvariant(b) {
  return [b.inv, b.cause].filter(Boolean).join(' ') + (b.opening ? ', since opening' : ', found later');
}

export const STATE = {
  // A panel refusal can precede navigation or return to the menu. A posted refusal also sets lastLoad to file.
  fileReady: ({ started, post }) => {
    const tw = window.tw;
    const file = tw?.client?.lastLoad?.from === 'file';
    if (file && tw.world.value?.save.lines.length > 0 && tw.tools) return true;
    const refused = (!post && document.querySelector('.start-menu .start-refused')?.textContent)
      || ((!post || file) && tw?.noticeLog?.findLast(n => n.bad && n.at >= started)?.text);
    if (refused) throw new Error(`Save refused: ${refused}`);
    return false;
  },
  /** the page is up: the world, the tools and the demand client exist (`?nodemand=1` starts no client) */
  ready: () => !!(window.tw?.world?.value && window.tw.tools && (window.twDemand?.client || /[?&]nodemand=1/.test(location.search))),
  /** the camera */
  view: () => { const m = window.tw.map, c = m.getCenter(); return { center: [c.lng, c.lat], zoom: m.getZoom(), bearing: m.getBearing(), pitch: m.getPitch() }; },
  /** page pixels of lon/lat points (the map's own projection plus its container's place), each with what is under it:
   * `onMap` when a press there reaches the map, else `cover` names the element in the way */
  toScreen: (/** @type {LngLat[]} */ pts) => {
    const m = window.tw.map, r = m.getContainer().getBoundingClientRect(), box = m.getCanvasContainer();
    return pts.map(([lng, lat]) => {
      const p = m.project([lng, lat]), x = r.left + p.x, y = r.top + p.y;
      const inView = p.x >= 0 && p.y >= 0 && p.x <= r.width && p.y <= r.height;
      const top = inView ? document.elementFromPoint(x, y) : null;
      const onMap = !!top && (top === m.getCanvas() || box.contains(top) || top.closest('.maplibregl-canvas-container, .tool-marks, .maplibregl-marker') !== null);
      const cover = onMap ? null : !inView ? 'outside the view' : top ? (top.id ? '#' + top.id : top.tagName.toLowerCase() + '.' + [...top.classList].join('.')) + ' ' + (top.closest('[aria-label], [id]')?.getAttribute('aria-label') ?? top.closest('[id]')?.id ?? '') : 'nothing';
      return { x, y, onMap, cover };
    });
  },
  /** lon/lat of page pixels */
  toLngLat: (/** @type {[number, number][]} */ xys) => {
    const m = window.tw.map, r = m.getContainer().getBoundingClientRect();
    return xys.map(([x, y]) => { const p = m.unproject([x - r.left, y - r.top]); return [p.lng, p.lat]; });
  },
  /** lon/lat box to a page clip rectangle, cut to the map; null when none of it is in view */
  clipOf: ({ box, pad = 0 }) => {
    const m = window.tw.map, r = m.getContainer().getBoundingClientRect();
    const [[w, s], [e, n]] = box, ps = [[w, s], [e, s], [e, n], [w, n]].map((q) => m.project(q));
    const xs = ps.map((p) => r.left + p.x), ys = ps.map((p) => r.top + p.y);
    const x0 = Math.max(r.left, Math.min(...xs) - pad), y0 = Math.max(r.top, Math.min(...ys) - pad);
    const x1 = Math.min(r.right, Math.max(...xs) + pad), y1 = Math.min(r.bottom, Math.max(...ys) + pad);
    return x1 > x0 && y1 > y0 ? { x: x0, y: y0, width: x1 - x0, height: y1 - y0 } : null;
  },
  /** what the map is doing: loaded, moving */
  mapIdle: () => window.tw.map.loaded() && !window.tw.map.isMoving(),
  /** how much is in the world */
  counts: () => {
    const w = window.tw.world.value;
    return { lines: w.save.lines.length, stations: w.save.stations.length, edges: w.edges.length, nodes: w.nodes.size, trackKm: Math.round(w.edges.reduce((a, e) => a + e.lengthM, 0) / 100) / 10 };
  },
  /** the edges from index `from` on: id, ends, tracks, kind, built or blueprint, plus 0.5 track-rework fields */
  edgesFrom: ({ from = 0 }) => window.tw.world.value.edges.slice(from).map((e) => ({
    id: e.id, a: e.a, b: e.b, tracks: e.tracks, kind: e.kind, built: e.built ?? null,
    join: e.join ?? 0, way: e.autoWay ?? e.oneWay ?? 0,
    hsr: !!e.hsr, level: e.level ?? null, spacing: e.spacing ?? null,
    lengthM: e.lengthM != null ? Math.round(e.lengthM * 10) / 10 : null,
    oneWay: e.oneWay ?? 0, setWay: e.setWay ?? 0,
    offsets: e.offsets ? [...e.offsets] : null,
    plannedSlots: e.plannedSlots ?? null,
  })),
  /** stations: id (num), name, lon/lat; `near` [lng, lat] sorts them by distance from it, `limit` caps the list */
  stations: ({ near = null, limit = 1e9 } = {}) => {
    const all = window.tw.world.value.save.stations.map((s) => ({ id: s.num, name: s.name, lng: s.lng, lat: s.lat, built: !!s.built, length: s.length ?? null, upgrades: s.upgrades ?? 0 }));
    if (near) { const k = Math.cos((near[1] * Math.PI) / 180); for (const s of all) s.m = Math.hypot((s.lng - near[0]) * k, s.lat - near[1]) * 111320; all.sort((a, b) => a.m - b.m); }
    return all.slice(0, limit);
  },
  /** lines: number, id, name, stop ids, status, trains needed by level, exact-stop flag and waypoints */
  lines: () => {
    const w = window.tw.world.value;
    return w.save.lines.map((l) => {
      const st = w.lineStats[l.id];
      return {
        num: l.num, id: l.id, name: l.name,
        stops: l.stops.map(Number),
        status: st?.status ?? null,
        trains: st?.trainsNeeded ?? null,
        exact: !!st?.exact,
        vias: (st?.vias ?? []).map((v) => ({ index: v.index, edge: v.edge, slot: v.slot, at: v.at, gap: v.gap })),
      };
    });
  },
  /** the selection */
  selection: () => window.tw.selection.value ?? null,
  /** T-5151: current blueprint/track selection (bpPicked) */
  picked: () => {
    const p = window.tw.bpPicked.peek();
    return {
      edges: [...(p.edges ?? [])],
      stations: [...(p.stations ?? [])],
      nodes: p.nodes ? [...p.nodes] : null,
      built: !!p.built,
      tracks: p.tracks ? p.tracks.map((t) => ({ edge: t.edge, slot: t.slot })) : null,
    };
  },
  /** T-5151: pending built moves (MovePlan), or null when none */
  movePlan: () => {
    const mp = window.tw.world.value?.movePlan;
    if (!mp) return null;
    return {
      nodes: [...(mp.nodes?.keys?.() ?? [])],
      anchors: [...(mp.anchors?.keys?.() ?? [])],
      edges: [...(mp.edges?.keys?.() ?? [])],
    };
  },
  /** T-5151: build sound log (snap, pop, knock, construct, station, chime); `knock` is the refusal bonk */
  bonks: (arg) => {
    const { since = 0 } = arg ?? {};
    const log = window.tw.soundLog ?? [];
    const slice = log.slice(Math.max(0, since));
    return {
      total: log.length,
      knocks: slice.filter((s) => s === 'knock').length,
      last: log.length ? log[log.length - 1] : null,
      log: slice,
    };
  },
  /** T-5811: the one aim at track, for every check and the bench: page px and [lng, lat] on track `slot` of piece
   * `edge` (0..tracks-1 as the game's pick numbers them; null the piece, aimed at its drawn track when single, else its
   * middle) near `frac` (0..1) along it, as drawn (the game's slotLines, raised and shifted track included). A point
   * counts only when a press there reaches the map, the game's own hit-tests find no station, and what the tool in hand
   * takes there is this piece (and track): its snap for a build tool (which knows its reach and levels: track drawn over
   * an underground piece), the map's pick with Select. The passing point nearest `frac`, within 0.3 of it, is returned
   * with the `frac` it is at. When none passes: the point at `frac` with `onMap` false and `cover` naming what is there
   * (lib/actions pans to it). */
  trackPoint: (arg) => {
    const { edge, slot = null, frac = 0.5 } = arg ?? {};
    const { slotLines, pointAlong, trackAt, SLOP_PX, trackUnder, tool } = window.tw;
    const tw = window.tw, ov = tw.overlay, m = tw.map, w = tw.world.value, tk = tw.tools, n = tk?.pickNet ?? tw.renderer?.net;
    // (snap sets the tool's alternatives as a pointer move would; a read leaves them as they were)
    const taken = tool.peek() === 'select' ? (px, py) => trackAt(ov, px, py) : (px, py, [lng, lat]) => {
      const alts = tk.alts;
      try {
        const s = tk.snap(px, py, { lng, lat });
        return s.kind === 'edge' ? s.edge : s.kind === 'node' ? 'node ' + s.node : -1;
      } finally { tk.alts = alts; }
    };
    const e = w?.edges.find((x) => x.id === edge), pts = n?.edgePts?.get(edge);
    if (!e || !pts || pts.length < 6) return null;
    const one = slot ?? (e.tracks === 1 ? 0 : null);
    const line = one === null ? pts : slotLines(pts, e)[one];
    if (!line) return null;
    const r = m.getContainer().getBoundingClientRect(), box = m.getCanvasContainer(), sts = tw.renderer.net?.stationIds ?? [];
    const aim = (f) => {
      const [lx, ly] = pointAlong(line, f), [px, py] = ov.toScreen(lx, ly), x = r.left + px, y = r.top + py, lngLat = tw.toLngLat(lx, ly);
      const top = px >= 0 && py >= 0 && px <= r.width && py <= r.height ? document.elementFromPoint(x, y) : null;
      const st = top ? tw.renderer.stationAt(px, py, (sx, sy) => ov.toScreen(sx, sy), SLOP_PX) : -1;
      const under = top ? taken(px, py, lngLat) : -1;
      const cover = !top ? 'outside the view'
        : !(top === m.getCanvas() || box.contains(top) || top.closest('.maplibregl-canvas-container, .tool-marks, .maplibregl-marker')) ? (top.id ? '#' + top.id : top.tagName.toLowerCase() + '.' + [...top.classList].join('.'))
        : st >= 0 ? 'station ' + sts[st]
        : under !== edge ? (under === -1 ? 'no track' : typeof under === 'string' ? under : 'piece ' + under)
        : slot !== null && e.tracks >= 2 && trackUnder(edge, [lx, ly])?.slot !== slot ? 'another track of the piece'
        : null;
      return { edge, slot, frac: f, tracks: e.tracks, lngLat, screen: { x, y, onMap: cover === null, cover } };
    };
    const f0 = Math.max(0, Math.min(1, frac));
    for (let k = 0; k <= 15; k++) {
      for (const f of k ? [f0 - k * 0.02, f0 + k * 0.02] : [f0]) {
        if (f < 0 || f > 1) continue;
        const p = aim(f);
        if (p.screen.onMap) return p;
      }
    }
    return aim(f0);
  },
  /** T-5151: read-only snap-target lngLat aim hints for nodes and edges (including per-slot coordinates for multi-track
   * bundles, 2-click crossovers, rail waypoints, and splits), on track as drawn (as trackPoint, without its hit-tests). */
  snapTargets: (arg) => {
    const { edge = null, near = null, frac = 0.5, limit = 30 } = arg ?? {};
    const { slotLines, pointAlong } = window.tw;
    const tw = window.tw, w = tw.world.value, n = tw.tools?.pickNet ?? tw.renderer?.net;
    if (!w) return { nodes: [], edges: [] };
    const stByNum = new Map(w.save.stations.map((s) => [s.num, s]));
    const sample = (pts, e, slot, f) => {
      if (!pts || pts.length < 6) return null;
      const line = slot === null ? pts : slotLines(pts, e)[slot];
      return line ? tw.toLngLat(...pointAlong(line, f)) : null;
    };
    const dist = (a, b) => {
      const k = Math.cos((b[1] * Math.PI) / 180);
      return Math.hypot((a[0] - b[0]) * k, a[1] - b[1]) * 111320;
    };
    let nodes = [];
    for (const nd of w.nodes.values()) {
      if (nd.bus || nd.port || nd.brtStation) continue;
      const st = stByNum.get(nd.id);
      const lngLat = [nd.lng, nd.lat];
      nodes.push({
        id: nd.id, lngLat, built: nd.builtPorts > 0 || !!st?.built, ports: nd.ports ?? 0,
        station: st ? { id: st.id, name: st.name } : null,
        movable: nd.builtPorts === 0 && !st?.built,
        ...(near ? { m: Math.round(dist(lngLat, near)) } : {}),
      });
    }
    if (near) nodes.sort((a, b) => a.m - b.m);
    nodes = nodes.slice(0, limit);
    let edges = [];
    const wantEdges = edge !== null ? w.edges.filter((e) => e.id === edge) : w.edges;
    for (const e of wantEdges) {
      const pts = n?.edgePts?.get(e.id);
      const center = sample(pts, e, null, frac);
      if (!center) continue;
      const slots = [];
      for (let s = 0; s < e.tracks; s++) {
        slots.push({
          slot: s,
          lngLat: sample(pts, e, s, frac),
          atA: sample(pts, e, s, 0.15),
          atB: sample(pts, e, s, 0.85),
        });
      }
      edges.push({
        id: e.id, a: e.a, b: e.b, tracks: e.tracks, built: !!e.built, kind: e.kind,
        center, atA: sample(pts, e, null, 0.15), atB: sample(pts, e, null, 0.85), slots,
        ...(near ? { m: Math.round(dist(center, near)) } : {}),
      });
    }
    if (near) edges.sort((a, b) => a.m - b.m);
    edges = edges.slice(0, limit);
    return { nodes, edges };
  },
  /** T-5151: read-only probe of what the active tool's snap() (and viaTrack() in line tool) sees at [lng, lat] */
  snapAt: (lngLat) => {
    const tw = window.tw, t = tw.tools, m = tw.map;
    if (!t || !m) return null;
    const p = m.project(lngLat);
    const savedAlts = t.alts;
    let s = null, via = null;
    try {
      s = t.snap(p.x, p.y, { lng: lngLat[0], lat: lngLat[1] });
      via = typeof t.viaTrack === 'function' ? t.viaTrack(p.x, p.y) : null;
    } finally {
      t.alts = savedAlts;
    }
    return {
      kind: s?.kind ?? null,
      node: s?.node ?? null,
      edge: s?.edge ?? null,
      lngLat: s?.lx !== undefined ? tw.toLngLat(s.lx, s.ly) : null,
      pick: s?.pick ?? null,
      connect: !!s?.connect,
      dot: s?.dot ?? null,
      via: via ? { edge: via.edge, slot: via.slot, at: via.at } : null,
    };
  },
  /** T-5151: read-only lngLat aim hints for currently visible draggable PI squares (.pi-mark) */
  dragHandles: () => {
    const m = window.tw.map, r = m.getContainer().getBoundingClientRect();
    const pis = [...document.querySelectorAll('.pi-mark')].filter((el) => {
      const s = getComputedStyle(el);
      const b = el.getBoundingClientRect();
      return s.display !== 'none' && b.width > 0 && b.height > 0;
    }).map((el, index) => {
      const b = el.getBoundingClientRect();
      const cx = b.left + b.width / 2, cy = b.top + b.height / 2;
      const p = m.unproject([cx - r.left, cy - r.top]);
      return { index, px: [Math.round(cx), Math.round(cy)], lngLat: [p.lng, p.lat] };
    });
    return { pis };
  },
  /** the track tool's state: a segment being placed, its start, whether the ghost asked for has landed, the street snap's phase */
  drawing: () => {
    const t = window.tw.tools;
    return { placing: !!t.placing, start: t.start ? [t.start.lng, t.start.lat] : null, settled: t.wantKey === t.previewKey, preview: t.lastPreview ? { ok: t.lastPreview.ok, lengthM: t.lastPreview.lengthM ?? null, cost: t.lastPreview.cost ?? null } : null, street: t.street?.phase ?? null, real: t.real?.spot?.phase ?? null, pointer: t.pointer ? [t.pointer.lng, t.pointer.lat] : null };
  },
  /** demand: the view's version and whether it is final, the newest solve's version, a solve waiting (see lib.mjs demandFinal) */
  demand: () => {
    const d = window.twDemand, v = d?.view?.(), s = d?.log?.findLast((x) => !d.client.fversions?.has(x.version));
    return { version: v?.version ?? null, final: !!v?.final, newest: s?.version ?? null, waiting: !!d?.client?.waiting, lines: v?.lines?.size ?? 0 };
  },
  /** the demand view's totals: trips and rail trips a day, its round, version and whether final, lines with riders;
   * `byId` keeps lines with the same name distinct across runs */
  trips: ({ byLine = false, byId = false } = {}) => {
    const v = window.twDemand?.view?.();
    if (!v) return null;
    const r = (x) => (typeof x === 'number' ? Math.round(x) : null);
    const out = { version: v.version ?? null, final: !!v.final, round: v.round ?? null, tripsPerDay: r(v.tripsPerDay), railTripsPerDay: r(v.railTripsPerDay), lines: v.lines?.size ?? 0 };
    if (byLine || byId) {
      const names = new Map(window.tw.world.value.save.lines.map((l) => [String(l.id), l.name]));
      const lines = Array.from(v.lines ?? [], ([id, l]) => [String(id), names.get(String(id)) ?? String(id), r(l.ridersPerDay)]);
      if (byLine) out.byLine = Object.fromEntries(lines.map(([, name, riders]) => [name, riders]));
      if (byId) out.byId = Object.fromEntries(lines.map(([id, name, riders]) => [id, [name, riders]]));
    }
    return out;
  },
  /** T-5901: per line by name, the panel's riders over the past 24 hours (game/today.ts `today`), demand's riders a day,
   * and the riders demand's hold turned away at its stops over the day (`arrive` less `board`, every period).
   * T-5910: demand is read for the kind of day the panel counted (`kinds`: yesterday's and today's at the line, as
   * `dayNote` works it out), not the day shown in the top bar; null when the 24 hours span two kinds of day */
  ridersVsDemand: () => {
    const d = window.twDemand, w = window.tw.world.value;
    if (!d?.days || !w) return null;
    const { today, kindIn, lineCountry, lineSeconds } = window.tw;
    const shown = today.value, days = d.days();
    const out = {};
    for (const l of w.save.lines) {
      const c = lineCountry(l.stops), day = Math.floor(lineSeconds(w.lineStats[l.id]) / 86400);
      const kinds = [kindIn(c, day - 1), kindIn(c, day)];
      const dl = kinds[0] === kinds[1] ? days[kinds[1]]?.view?.lines?.get(l.id) : null;
      let turned = 0;
      for (let q = 0; q < (dl?.board?.length ?? 0); q++) {
        const b = dl.board[q], a = dl.arrive?.[q];
        if (a) for (let k = 0; k < b.length; k++) turned += Math.max(0, a[k] - b[k]);
      }
      out[l.name ?? String(l.id)] = { panel: Math.round(shown.get(String(l.id))?.riders ?? 0), demand: dl ? Math.round(dl.ridersPerDay) : null, turned: dl ? Math.round(turned) : null, kinds };
    }
    return out;
  },
  /** the clock: game time (s), running, held, speed step, rate (game s per real s) */
  clock: () => { const c = window.tw.clock; return { now: c.now(), running: c.running.peek(), held: c.held.peek(), speed: c.speed.peek(), rate: c.rate() }; },
  /** demand bubbles a click would select, scanned over the map every `step` px: one per bubble (its middle), the
   * selection kind and its page px and lon/lat; `kind` keeps one kind; at most `limit`. Needs ?debug=1 (twViews). */
  bubbles: ({ step = 8, kind = null, limit = 20 } = {}) => {
    const m = window.tw.map, c = m.getContainer(), r = c.getBoundingClientRect(), W = c.clientWidth, H = c.clientHeight;
    const groups = new Map();
    for (let y = 4; y < H - 4; y += step) for (let x = 4; x < W - 4; x += step) {
      const h = window.twViews?.click(x, y, false, true);
      if (!h || (kind && h.kind !== kind)) continue;
      // the screen must reach the map there too (a panel over it would take the press)
      const top = document.elementFromPoint(r.left + x, r.top + y);
      if (!top || !(top === m.getCanvas() || m.getCanvasContainer().contains(top) || top.closest('.maplibregl-canvas-container'))) continue;
      const key = JSON.stringify(h);
      const g = groups.get(key) ?? { kind: h.kind, n: 0, sx: 0, sy: 0 };
      g.n++; g.sx += x; g.sy += y;
      groups.set(key, g);
    }
    return [...groups.values()].sort((a, b) => b.n - a.n).slice(0, limit).map((g) => {
      const x = g.sx / g.n, y = g.sy / g.n, p = m.unproject([x, y]);
      return { kind: g.kind, lngLat: [Math.round(p.lng * 1e5) / 1e5, Math.round(p.lat * 1e5) / 1e5], px: [Math.round(r.left + x), Math.round(r.top + y)], hits: g.n };
    });
  },
  /** the game's money as numbers (US$ millions) and its mode */
  money: () => { const m = window.tw.moneyState.value; return m ? { mode: m.mode, cash: m.cash ?? null } : null; },
  /** the last load: from autosave, file or new */
  lastLoad: () => window.tw.client.lastLoad ?? null,
  /** T-5134: call a semantic JSON bridge method (`window.trainsworld.bridge[method](arg)`) */
  bridge: ({ method, arg } = {}) => {
    const b = window.trainsworld?.bridge;
    if (!b) throw new Error('window.trainsworld.bridge is not available');
    if (typeof b[method] !== 'function') throw new Error(`Unknown bridge method: ${method}`);
    return arg === undefined ? b[method]() : b[method](arg);
  },
  /** T-4542, T-5507: Add a track's price on the selection bar for a pick of the save's `n` longest runs of double track
   * (`addTrackPieces` filters them), timed: the `addTrack` question (`side: 0`) from its post to its answer, its own time
   * in the worker (`work`: the answer's `ms`; the rest of its time is waiting behind the worker's other messages), and
   * the pick to the answer (the bar's 300 ms rest included). Sets the pick; the Select tool must be in hand (`act.tool('select')`). */
  doubleUpPricing: async ({ n = 20, waitMs = 120000 } = {}) => {
    const tw = window.tw, w = tw.world.value, c = tw.client;
    const ok = (e) => e.tracks === 2 && e.kind !== 4;
    const family = (e) => (e.hsr ? 1 : e.kind === 4 ? 3 : e.kind ? 2 : 0);
    const at = new Map();
    for (const e of w.edges) for (const k of [e.a, e.b]) { if (!at.has(k)) at.set(k, []); at.get(k).push(e); }
    const seen = new Set(), runs = [];
    for (const e0 of w.edges) {
      if (!ok(e0) || seen.has(e0.id)) continue;
      const run = [e0];
      seen.add(e0.id);
      for (let i = 0; i < run.length; i++) for (const k of [run[i].a, run[i].b]) {
        const here = at.get(k) ?? [];
        const o = here.length === 2 ? here.find((x) => x !== run[i]) : undefined;
        if (o && ok(o) && family(o) === family(run[i]) && !seen.has(o.id)) { seen.add(o.id); run.push(o); }
      }
      runs.push({ edges: run.map((e) => e.id), m: run.reduce((s, e) => s + (e.lengthM ?? 0), 0), built: run.every((e) => e.built) });
    }
    runs.sort((a, b) => b.m - a.m || a.edges[0] - b.edges[0]);
    const pick = runs.slice(0, n);
    const asked = new Map(), times = [], work = [];
    const post = c.post, arrive = c.arrive;
    c.post = function (msg, tr) { if (msg.kind === 'query' && msg.q?.what === 'addTrack' && msg.q?.side === 0) asked.set(msg.seq, performance.now()); return post.call(this, msg, tr); };
    c.arrive = function (msg) { if (msg.kind === 'answer' && asked.has(msg.seq)) { times.push(performance.now() - asked.get(msg.seq)); work.push(msg.ms ?? NaN); } return arrive.call(this, msg); };
    const p = { edges: pick.flatMap((r) => r.edges), stations: [], ...(pick.every((r) => r.built) ? { built: true } : {}) };
    const t0 = performance.now();
    tw.bpPicked.value = p;
    const want = tw.addTrackPieces(p).length ? 1 : 0;
    try {
      while (times.length < want && performance.now() - t0 < waitMs) await new Promise((r) => setTimeout(r, 50));
    } finally { c.post = post; c.arrive = arrive; }
    const wallMs = performance.now() - t0;
    await new Promise((r) => setTimeout(r, 100));
    const btn = document.querySelector('.blueprint-bar path[d^="M1.5 3h13M1.5 6h13M8 9v6"]')?.closest('button');
    const r0 = (x) => Math.round(x * 10) / 10;
    return {
      stations: w.save.stations.length, edges: w.edges.length, doubleRuns: runs.length,
      runs: pick.map((r) => ({ km: r0(r.m / 1000), pieces: r.edges.length })), asked: want, answered: times.length,
      sumMs: r0(times.reduce((s, x) => s + x, 0)), maxMs: r0(Math.max(0, ...times)), wallMs: r0(wallMs), each: times.map(r0),
      workSumMs: r0(work.reduce((s, x) => s + x, 0)), workMaxMs: r0(Math.max(0, ...work)), work: work.map(r0),
      button: btn ? { disabled: btn.disabled, tip: btn.dataset.tip ?? null } : null,
    };
  },
  /** T-6959: the Rebuild quote of a big pick, timed: the `n` built pieces whose middles are nearest (`lng`, `lat`) and the
   * built stations on them are picked, level +1 is chosen on the selection bar as a player does, and the `rebuildQuote`
   * question is timed from its post to its answer (`work`: the answer's `ms`, its own time in the worker; the rest is
   * waiting behind the worker's other messages) with the answer's price, pieces changed and pieces refused. Sets the
   * pick; the Select tool must be in hand (`act.tool('select')`). */
  rebuildQuotePricing: async ({ n = 500, lng = 139.75, lat = 35.65, waitMs = 300000 } = {}) => {
    const tw = window.tw, w = tw.world.value, c = tw.client;
    const k = Math.cos((lat * Math.PI) / 180);
    const mid = (e) => { const a = w.nodes.get(e.a), b = w.nodes.get(e.b); return a && b ? Math.hypot(((a.lng + b.lng) / 2 - lng) * k, (a.lat + b.lat) / 2 - lat) : Infinity; };
    const pick = w.edges.filter((e) => e.built).map((e) => ({ id: e.id, a: e.a, b: e.b, d: mid(e) })).filter((e) => e.d < Infinity)
      .sort((x, y) => x.d - y.d || x.id - y.id).slice(0, n);
    const nodes = new Set(pick.flatMap((e) => [e.a, e.b]));
    const stations = w.save.stations.filter((s) => s.built && nodes.has(Number(s.num))).map((s) => Number(s.num));
    const asked = [], times = [], work = [], answers = [];
    const post = c.post, arrive = c.arrive;
    c.post = function (msg, tr) { if (msg.kind === 'query' && msg.q?.what === 'rebuildQuote') asked.push([msg.seq, performance.now()]); return post.call(this, msg, tr); };
    c.arrive = function (msg) {
      const at = msg.kind === 'answer' ? asked.find(([s]) => s === msg.seq) : null;
      if (at) {
        times.push(performance.now() - at[1]); work.push(msg.ms ?? NaN);
        const d = msg.data && msg.data.length ? msg.data.subarray(1, 1 + msg.data[0]) : null;
        answers.push(d ? { price: d[0], changed: d[1], stations: d[2], refused: d[3] } : null);
      }
      return arrive.call(this, msg);
    };
    const t0 = performance.now();
    try {
      tw.bpPicked.value = { edges: pick.map((e) => e.id), stations, built: true };
      const levelBtn = '.blueprint-bar .bp-levels button[aria-label="Level +1"]';
      while (!document.querySelector(levelBtn) && performance.now() - t0 < 10000) await new Promise((r) => setTimeout(r, 50));
      const btn = document.querySelector(levelBtn);
      if (!btn) throw new Error('the selection bar has no Level +1 button');
      const t1 = performance.now();
      btn.click();
      while (!answers.length && performance.now() - t1 < waitMs) await new Promise((r) => setTimeout(r, 50));
      const wallMs = performance.now() - t1;
      const r0 = (x) => Math.round(x * 10) / 10;
      return {
        stations: w.save.stations.length, edges: w.edges.length, picked: pick.length, pickedStations: stations.length,
        asked: asked.length, answered: answers.length, answer: answers[0] ?? null,
        questionMs: r0(times[0] ?? NaN), workMs: r0(work[0] ?? NaN), wallMs: r0(wallMs),
      };
    } finally { c.post = post; c.arrive = arrive; }
  },
};
