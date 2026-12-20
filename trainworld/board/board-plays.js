'use strict';

const SHARE_VERSION = 'v0.5';
let playsData = null;
let playsRequest;

async function fetchPlays(signal) {
  const key = localStorage.getItem('twfeedback.adminKey');
  if (!key) return 'Open twstats once and enter the admin key to see players by version.';
  // As in twstats, only a loopback override may receive the admin key.
  const asked = new URLSearchParams(location.search).get('server');
  const base = /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?\/?$/.test(asked) ? asked : 'https://market.anita.garden/';
  const stats = await fetch(new URL('/trainworld/stats?days=14', base), {
    signal, cache: 'no-store', headers: { Authorization: `Bearer ${key}` },
  });
  if (stats.status === 401) return 'The admin key was refused. Enter it again in twstats.';
  if (!stats.ok) throw new Error(stats.status);
  const { days } = await stats.json();
  if (!days.length || days.some(d => !d.builds || !d.buildBrowsers)) return null;
  const releases = await fetch('../twfeedback/builds.json', { signal, cache: 'no-store' });
  if (!releases.ok) throw new Error(releases.status);
  const { builds } = await releases.json();
  return { days, builds };
}

async function loadPlays() {
  // Initial load and rebuild can overlap when the stats server is slow.
  playsRequest?.abort();
  playsRequest = new AbortController();
  const { signal } = playsRequest;
  const data = await fetchPlays(signal).catch(() => 'Could not load players by version.');
  if (signal.aborted) return;
  playsData = data;
  if (view === 'board') renderPlays();
}

function playsFamily(stamp, builds) {
  // Live and beta stamps interleave, so a nearby release is no guide.
  return /^v\d+\.\d+/.exec(builds[stamp])?.[0] || 'other';
}

function renderPlays() {
  const box = $('#plays');
  box.hidden = !playsData;
  box.replaceChildren();
  if (!playsData) return;
  if (typeof playsData === 'string') {
    box.append(el('div', { class: 'hmeta' }, playsData));
    return;
  }

  const versions = new Set();
  const rows = playsData.days.map(({ day, builds, buildBrowsers }) => {
    const counts = {};
    let total = 0;
    for (const [stamp, plays] of Object.entries(builds)) {
      const version = playsFamily(stamp, playsData.builds);
      versions.add(version);
      const entry = counts[version] ??= { players: 0, plays: 0 };
      entry.plays += plays;
      const players = buildBrowsers[stamp] || 0;
      entry.players += players;
      total += players;
    }
    const share = total ? Math.round(100 * (counts[SHARE_VERSION]?.players || 0) / total) + '%' : '';
    return { day, counts, total, share };
  }).reverse();
  const columns = [...versions].sort((a, b) => b.localeCompare(a, 'en', { numeric: true }));
  const utcDay = new Date().toISOString().slice(0, 10);
  const today = rows.find(row => row.day === utcDay);
  const summary = columns.filter(v => today?.counts[v]).map(v => {
    const { players, plays } = today.counts[v];
    if (!today.total) return `${v} ${plays} ${plays === 1 ? 'play' : 'plays'}`;
    const share = v === SHARE_VERSION ? ` (${today.share})` : '';
    return `${v} ${players} ${players === 1 ? 'player' : 'players'}${share}`;
  });
  const header = label => el('th', { scope: 'col' }, label);
  box.append(
    el('div', { class: 'hhead' }, el('b', {}, 'Players by version'),
      el('span', { class: 'hnow' }, 'Today (UTC) — ' + (summary.join(', ') || 'No builds recorded'))),
    el('table', {},
      el('thead', {}, el('tr', {}, header('Day (UTC)'),
        columns.flatMap(v => [header(v + ' players'), header(v + ' plays')]), header(SHARE_VERSION + ' share'))),
      el('tbody', {}, rows.map(({ day, counts, total, share }) =>
        el('tr', {}, el('th', { scope: 'row' }, day),
          columns.flatMap(v => [
            el('td', {}, total ? counts[v]?.players ?? 0 : ''),
            el('td', {}, counts[v]?.plays ?? 0),
          ]), el('td', {}, share))))),
    el('div', { class: 'hmeta' }, 'Each browser counts once per build per day. Blank player counts mean no browser data.'),
  );
}
