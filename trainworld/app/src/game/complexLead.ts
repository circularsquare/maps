// The lead determines which member opens on a click. The worker chooses the
// complex name independently so a change in line counts cannot rename it.
import type { StationInput } from "./types";

/** The lead of `members` (not empty), `lines` the number of lines stopping at a member. */
export function leadOf<S extends { id: string; built?: boolean; named?: true }>(members: readonly S[], lines: (id: string) => number): S {
  let lead = members[0], leadLines = lines(lead.id);
  for (let i = 1; i < members.length; i++) {
    const m = members[i], n = lines(m.id);
    const better = !!m.named !== !!lead.named ? !!m.named : n !== leadLines ? n > leadLines : !!m.built && !lead.built;
    if (better) (lead = m), (leadLines = n);
  }
  return lead;
}

/** Among eligible members the oldest typed name wins, then the oldest member. */
export function nameSource<S>(members: readonly S[], key: (s: S) => number, typed: (s: S) => boolean): S | undefined {
  let best: S | undefined;
  for (const m of members) {
    if (best === undefined) best = m;
    else if (typed(m) !== typed(best)) { if (typed(m)) best = m; }
    else if (key(m) < key(best)) best = m;
  }
  return best;
}

/** Ports and unbound stations can show a different name from their complex. */
export const complexTitle = (s: Pick<StationInput, "name" | "hub">): string => s.hub ?? s.name;

/** The lead of the complex holding `id`, for the checks and anything holding the lists: `members`
 * the ids of that complex. */
export function complexLead(stations: readonly StationInput[], lines: readonly { stops: readonly string[] }[], members: readonly string[]): StationInput | undefined {
  const byId = new Map(stations.map((s) => [s.id, s]));
  const of = members.map((id) => byId.get(id)).filter((s): s is StationInput => !!s);
  if (!of.length) return undefined;
  return leadOf(of, (id) => lines.reduce((n, l) => n + (l.stops.includes(id) ? 1 : 0), 0));
}
