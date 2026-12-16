interface ScreenPoint { sx: number; sy: number }

interface EndTarget extends ScreenPoint {
  edge: { tracks: number };
  d: number;
  merged?: boolean;
}

const overlap = (a: ScreenPoint, b: ScreenPoint) => Math.hypot(a.sx - b.sx, a.sy - b.sy) < 1;

export function pickTrackEnd<T extends EndTarget>(
  ends: T[],
  arrows: { edge: T["edge"]; raw: ScreenPoint[] } | null,
  distanceToRail: (end: T) => number,
): T | undefined {
  // Moving arrows apart must not turn the single joined to one of them into an extra target.
  const visible = arrows
    ? ends.filter((p) => p.edge === arrows.edge || !arrows.raw.some((r) => overlap(p, r)))
    : ends;
  if (!visible.length) return undefined;
  const nearest = visible.reduce((a, b) => a.d <= b.d ? a : b);
  // Separate Float32 polylines can put the same end a fraction of a pixel apart.
  // Anchor the tolerance to the closest end so it cannot grow along a chain of ties.
  const priority = (p: T) => p.edge === arrows?.edge ? Infinity : p.edge.tracks;
  let best = nearest;
  for (const p of visible) {
    if (p.d > nearest.d + 0.1 || !overlap(p, nearest)) continue;
    if (priority(p) > priority(best)) best = p;
  }
  const merged = (p: T) => p.merged || visible.some((q) => q !== p && q.edge === p.edge && overlap(p, q));
  if (best.edge.tracks > 1) return merged(best) ? undefined : best;
  if (visible.length === 1) return best;

  // Singles can share an endpoint but be distinct under the pointer just short of it.
  const shared = visible.filter((p) => p.edge.tracks === 1 && overlap(p, best));
  if (shared.length > 1) {
    const ranked = shared.map((p) => ({ p, d: distanceToRail(p) })).sort((a, b) => a.d - b.d);
    if (ranked[1].d - ranked[0].d < 1) return undefined;
    best = ranked[0].p;
  }
  return visible.some((p) => p.edge.tracks > 1 && overlap(p, best) && merged(p)) ? undefined : best;
}
