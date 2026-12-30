import { signal } from "@preact/signals";
import { useLayoutEffect, useMemo } from "preact/hooks";

/** `edges` (T-3977): its platform's edge above the track (bits 0-1) and below it (bits 2-3), each 0 none, 1 boarding and disembarking,
 * 2 boarding only, 3 disembarking only, as Construct will leave them; `held` (T-4829): the edge above (bit 0) and below (bit 1)
 * that a constructed station lays or takes away only at Construct; `edgePrice` (T-4998): US$M Construct will add if the missing edge is added */
export interface Row { piece: number; key: number; slot: number; way: 1 | 2 | 3; platform: number; x: number; y: number; edges: number; held: number; edgePrice: number; lines: number[] }
/** `station` -1: none yet (the pair beside); `kind` 0 a station by its node's axis, 3 by track, 1 or 2
 * where a station would go (on node `id`, on piece `id`); `moves` (T-5444): its platforms may move between its tracks,
 * as the sim's `move_platform` takes them; `price` US$M a constructed station pays for its second platform */
export interface Group { station: number; kind: number; moves: boolean; id: number; price: number; rows: Row[] }
export interface Picture { right: number; groups: Group[]; stations: number[] }

function parse(d: Float64Array): Picture | null {
  if (d.length < 2) return null;
  const groups: Group[] = [];
  let k = 2;
  for (let g = 0; g < d[1]; g++) {
    const group: Group = { station: d[k], kind: d[k + 1] & 3, moves: (d[k + 1] & 4) > 0, id: d[k + 2], price: d[k + 3], rows: [] };
    const n = d[k + 4];
    k += 5;
    for (let r = 0; r < n; r++) {
      const start = k + 11, end = start + d[k + 7];
      group.rows.push({ piece: d[k], key: d[k + 1], way: d[k + 2] as Row["way"], platform: d[k + 3], x: d[k + 4], y: d[k + 5],
        edges: d[k + 8] & 15, held: d[k + 8] >> 4, edgePrice: d[k + 9], slot: d[k + 10], lines: Array.from(d.subarray(start, end)) });
      k = end;
    }
    groups.push(group);
  }
  const stations = groups.filter((g) => g.station >= 0).map((g) => g.station);
  return k === d.length ? { right: d[0], groups, stations } : null;
}

// A reply for a closed inspector must not repopulate it, even if the same station has reopened.
let serial = 0;
function panel(node: number) {
  return { node, id: ++serial, picture: signal<Picture | null>(null) };
}
/** The pictures being shown, by station: the station panel's own, and in a complex those of its other stations. */
const open = signal<ReadonlyMap<number, ReturnType<typeof panel>>>(new Map());
/** The station whose picture the pointer was last in, the one an edit's own answer brings. */
let pointed = -1;

export function useStationPicture(node: number | null) {
  const current = useMemo(() => node === null ? null : panel(node), [node]);
  useLayoutEffect(() => {
    if (!current) return;
    open.value = new Map(open.peek()).set(current.node, current);
    return () => {
      if (open.peek().get(current.node) !== current) return;
      const left = new Map(open.peek());
      left.delete(current.node);
      open.value = left;
    };
  }, [current]);
  return current?.picture.value ?? null;
}

/** The picture shown for station `node`, if any; a component that reads it follows it. */
export const shownPicture = (node: number) => open.value.get(node)?.picture.value ?? null;

export function pointAtPicture(node: number) {
  pointed = node;
}

/** What to ask the worker for: the picture of `node`, or without one the picture an edit's answer brings. */
export function pictureRequest(node?: number) {
  const all = open.peek();
  const asked = node === undefined ? all.get(pointed) ?? [...all.values()][0] : all.get(node);
  return asked && { node: asked.node, id: asked.id, stations: asked.picture.peek()?.stations ?? [asked.node] };
}

export function takePicture(id: number, data: Float64Array) {
  for (const p of open.peek().values()) if (p.id === id) p.picture.value = parse(data);
}

export function clearPicture() {
  for (const p of open.peek().values()) p.picture.value = null;
}
