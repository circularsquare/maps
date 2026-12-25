// T-3964 (track rework stage 4e, notes/T-3444-design/03-tools.md "The station panel's platform picture"): the station
// across its tracks, turned to run left to right with north up (west up on north-south track). Trains heading right
// (east, or north) on built track are red, the other way blue, both ways grey; each track's stopping lines at its right end. A
// platform is a block, a place one could go a dashed box: a click adds or removes one. On quad the pair beside
// shows too, with its twin station or the dashed boxes that place one.

import { t } from "../../i18n";
import type { DirectionTarget } from "../../game/blueprintPick";
import { edgeOf } from "../../game/worldDiff";
import { DirectionToggle } from "../TrackArrows";
import { boundOf, compass, trackDir } from "../../game/oneTrack";
import { money } from "../../game/format";
import { describeIssues, platformRefusal, shownLine } from "../../game/issues";
import { removeThing, trackBuilt } from "../../game/remove";
import { stationNodes } from "../../game/links";
import { selection } from "../../game/ui";
import { sortLines } from "../../game/placeLineOrder";
import type { LineInput, StationInput } from "../../game/types";
import { clearBadNotice, edit, say, stationsById, world } from "../../game/world";
import { refreshBlueprintQuote } from "../../game/quotes";
import type { EditOp } from "../../workers/protocol";
import { touchInput } from "../../map/touch";
import { directionRow, pickPictureTrack, useAddTrack } from "../TrackPicture";
import { useClockQuery } from "../useClockQuery";
import { Chip } from "../widgets";
import { useRef, useState } from "preact/hooks";

/** `edges` (T-3977): its platform's edge above the track (bits 0-1) and below it (bits 2-3), each 0 none, 1 boarding and disembarking,
 * 2 boarding only, 3 disembarking only, as Construct will leave them; `held` (T-4829): the edge above (bit 0) and below (bit 1)
 * that a constructed station lays or takes away only at Construct; `edgePrice` (T-4998): US$M Construct will add if the missing edge is added */
interface Row { piece: number; key: number; slot: number; way: 1 | 2 | 3; platform: number; x: number; y: number; edges: number; held: number; edgePrice: number; lines: number[] }
/** `station` -1: none yet (the pair beside); `kind` 0 a station by its node's axis, 3 by track, 1 or 2
 * where a station would go (on node `id`, on piece `id`); `moves` (T-5444): its platforms may move between its tracks,
 * as the sim's `move_platform` takes them; `price` US$M a constructed station pays for its second platform */
interface Group { station: number; kind: number; moves: boolean; id: number; price: number; rows: Row[] }
export interface Picture { right: number; groups: Group[] }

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
  return k === d.length ? { right: d[0], groups } : null;
}

/** The picture of station `node`, asked again after each edit. */
export function usePicture(node: number | null): Picture | null {
  return useClockQuery(node === null ? null : { what: "stationPicture", node }, [node, world.value?.version], parse);
}

/** The stations a picture shows: the station and its twin on the pair beside. */
export const pictureStations = (p: Picture) => p.groups.filter((g) => g.station >= 0).map((g) => String(g.station));

/** T-4829: a station (its stop nodes, `stationNodes`) has platform edges that change only when it is constructed. */
export const pictureHeld = (p: Picture, nodes: string[]) => p.groups.some((g) => nodes.includes(String(g.station)) && g.rows.some((r) => r.held));

// two platforms drawn apart, an arrow out from each
const SeparateIcon = () => <svg viewBox="0 0 16 16"><path d="M6 3v10M10 3v10M3.5 5.5L1 8l2.5 2.5M12.5 5.5L15 8l-2.5 2.5" /></svg>;

/** Bullets a track shows before the "+". */
const CHIPS = 4;

/** One place for a platform: beside track `row` of `group`, a block (`on`) or a dashed box. `edge` (T-3977): the place of a
 * platform that has edges, above (0) or below (1) its track, whose state is 0 for a dashed box, else 1 to 3 (`Row.edges`). */
interface Slot { group: Group; row: Row; on: boolean; edge?: 0 | 1; state?: number }

/** T-4829, T-5183: a platform edge's block being dragged: its slot and row, the gaps it may drop onto (across its own
 * track, or onto any empty track of the same piece in this group), where the pointer went down, whether it has moved
 * far enough to be a drag, and which valid gap it is over. */
interface DragTarget { row: number; edge: 0 | 1 }
interface Drag { sl: Slot; row: number; from: string; targets: Map<string, DragTarget>; clickable: boolean; x: number; y: number; moved: boolean; over: string | null }
/** A drag starts this far from where the pointer went down, px, so a click still steps the edge's use. */
const DRAG_PX = 4;
/** The gap above track `row` of the group of stop node `station` (row count: the gap below the last). */
const gapKey = (station: number, row: number) => `${station}:${row}`;

const USE_TIP = ["stationInspector.useBoth", "stationInspector.useBoard", "stationInspector.useAlight"] as const;

/** The mark in a platform edge's block: a chevron towards the track where riders board, away from it where they disembark,
 * both where they do both. */
function UseMark({ state, edge }: { state: number; edge: 0 | 1 }) {
  const toward = edge === 0 ? "M-3 -1.5 L0 1.5 L3 -1.5" : "M-3 1.5 L0 -1.5 L3 1.5";
  const away = edge === 0 ? "M-3 1.5 L0 -1.5 L3 1.5" : "M-3 -1.5 L0 1.5 L3 -1.5";
  const at = state === 1 ? [[-5, toward], [5, away]] : [[0, state === 2 ? toward : away]];
  return (
    <svg class="pp-use" viewBox="-12 -3.5 24 7" height="7" aria-hidden="true">
      {at.map(([x, d]) => <path key={x} transform={`translate(${x} 0)`} d={d as string} />)}
    </svg>
  );
}

/** A platform change sent quietly, so a refusal can name the line that needs the platform. */
async function change(op: EditOp): Promise<void> {
  const a = await edit(op, true);
  if (a.ok) { clearBadNotice(); refreshBlueprintQuote(); }
  else if (a.issues.length) say(platformRefusal(a.issues), true);
}

/** T-5229, T-7175: "+" button above or below a station group's tracks to add a track on that side (along the platform
 * box; Shift-click runs it to the next junctions). */
function AddTrackButton({ station, piece, side }: { station: number; piece: number; side: -1 | 1 }) {
  const a = useAddTrack([piece], side, station);
  // Keep Shift-click reachable if the box preview refuses while the whole-segment add would succeed.
  const seg = useAddTrack(a.tip && !a.ok ? [piece] : [], side);
  const ok = a.ok || seg.ok;
  const tip = a.ok || !seg.ok ? a.tip : [a.tip, t("trackPicture.addShift")].filter(Boolean).join("\n");
  return (
    <button class="btn icon pp-add-track" aria-label={t("trackPicture.addSide")} data-tip={tip ?? undefined} disabled={!ok}
      onClick={async (e) => {
        const res = await edit({ op: "addTrack", edges: [piece], side, ...(e.shiftKey ? {} : { station }) }, true);
        if (res.ok) { clearBadNotice(); refreshBlueprintQuote(); }
        else say(describeIssues(res.issues) || t("blueprintPick.addNone"), true);
      }}>
      <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><path d="M5 1.5v7M1.5 5h7" /></svg>
    </button>
  );
}

export function PlatformPicture({ s, p }: { s: StationInput; p: Picture }) {
  const w = world.value;
  const [drag, setDrag] = useState<Drag | null>(null);
  // a drag's pointer-up is followed by a click on the block, which must not step its use; a block with no click gets
  // none to clear the flag, so it is set only for one that has, else the next click elsewhere would be swallowed
  const dragged = useRef(false);
  if (!w) return null;
  const headingOf = (way: 1 | 2) => p.right + (way === 2 ? Math.PI : 0);
  // a station on single track with its passing loop: two rows on its one track
  const looped = (g: Group) => g.rows.length === 2 && g.rows[0].piece === g.rows[1].piece && g.rows[0].key === g.rows[1].key;
  const platforms = (g: Group) => g.rows.filter((r) => r.platform >= 0).length;

  const add = (sl: Slot) => {
    const g = sl.group;
    if (g.station >= 0) return void change({ op: "stationTracks", node: g.station, one: false });
    // the pair beside: a station there with this one platform, named as this one
    const one = { x: sl.row.x, y: sl.row.y };
    void change({ op: "addStation", at: { kind: "edge", edge: g.id, x: sl.row.x, y: sl.row.y, one }, platform: s.length, name: "" }); // i18n-ignore: change op kinds
  };
  // T-3977, T-5229: an edge's block steps through what it is for (both, boarding only, disembarking only), then goes where the platform's
  // other edge is there; a dashed box takes the edge (or adds a platform on an unplatformed track when `platform < 0`)
  const setEdges = (sl: Slot, edge: 0 | 1, state: number) => {
    const have = [sl.row.edges & 3, sl.row.edges >> 2];
    have[edge] = state;
    void change({ op: "platformEdges", node: sl.group.station, platform: sl.row.platform, ...(sl.row.platform < 0 ? { key: sl.row.key } : {}), right: p.right, up: have[0], down: have[1] });
  };
  const stepEdge = (sl: Slot) => {
    if (sl.state! < 3) return setEdges(sl, sl.edge!, sl.state! + 1);
    const other = (sl.row.edges >> (2 * (1 - sl.edge!))) & 3;
    if (other || platforms(sl.group) > 1) return setEdges(sl, sl.edge!, 0);
    if (sl.group.station !== s.num) return void removeThing({ kind: "station", node: sl.group.station });
    setEdges(sl, sl.edge!, 1);
  };
  // T-4829, T-5183, T-5431: any platform block of a station drags to a gap beside a track it may go to: across its own
  // track where it is an edge and that side is free (a built station's flip holds until Construct), else onto another
  // track of its piece, keeping what each edge is for; where platforms name their tracks a platform of the station
  // there trades tracks with it. Whether a station's platforms may change tracks at all is the sim's (`Group.moves`); a
  // passing loop's two platforms are its two ways, so they stay.
  const isHeld = (sl: Slot) => sl.edge !== undefined && ((sl.row.held >> sl.edge) & 1) === 1;
  const sameSlot = (a: Slot, b: Slot) => a.group.station === b.group.station && a.row.platform === b.row.platform && a.edge === b.edge;
  const gapAt = (x: number, y: number) => (document.elementFromPoint(x, y)?.closest(".pp-slot") as HTMLElement | null)?.dataset.gap;
  const dragTargets = (sl: Slot, row: number, from: string): Map<string, DragTarget> => {
    const g = sl.group, targets = new Map<string, DragTarget>();
    if (!sl.on || sl.row.platform < 0 || g.station < 0 || looped(g)) return targets;
    // a gap borders two tracks: its own track first, then a free one, then one to trade with, the nearer of equals
    const rank = (i: number, edge: 0 | 1) => {
      const r = g.rows[i];
      if (i === row) return sl.edge !== undefined && edge !== sl.edge && !((sl.row.edges >> (2 * edge)) & 3) ? 3 : 0;
      if (!g.moves || r.piece !== sl.row.piece || r.platform === sl.row.platform) return 0;
      return r.platform < 0 ? 2 : 1;
    };
    const best = new Map<string, number>();
    g.rows.forEach((_, i) => {
      for (const edge of [0, 1] as const) {
        const gap = gapKey(g.station, edge === 0 ? i : i + 1), k = rank(i, edge);
        const score = k * g.rows.length - Math.abs(i - row);
        if (gap !== from && k > 0 && score > (best.get(gap) ?? -Infinity)) { best.set(gap, score); targets.set(gap, { row: i, edge }); }
      }
    });
    return targets;
  };
  const grab = (sl: Slot, row: number, from: string, targets: Map<string, DragTarget>, clickable: boolean) => (e: PointerEvent) => {
    if (e.button !== 0) return;
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    dragged.current = false;
    setDrag({ sl, row, from, targets, clickable, x: e.clientX, y: e.clientY, moved: false, over: null });
  };
  const pull = (e: PointerEvent) => {
    if (!drag) return;
    const moved = drag.moved || Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > DRAG_PX;
    const at = moved ? gapAt(e.clientX, e.clientY) ?? null : null;
    const over = at && drag.targets.has(at) ? at : null;
    if (moved !== drag.moved || over !== drag.over) setDrag({ ...drag, moved, over });
  };
  const drop = (e: PointerEvent) => {
    if (!drag) return;
    dragged.current = drag.moved && drag.clickable;
    if (drag.moved) {
      const at = gapAt(e.clientX, e.clientY);
      const hit = at ? drag.targets.get(at) : undefined;
      if (hit) {
        const sl = drag.sl, have = [sl.row.edges & 3, sl.row.edges >> 2];
        if (hit.row === drag.row) {
          have[hit.edge] = sl.state!;
          have[sl.edge!] = 0;
          void change({ op: "platformEdges", node: sl.group.station, platform: sl.row.platform, right: p.right, up: have[0], down: have[1] });
        } else {
          // the dragged edge lands on the side it was dropped on, any other edge across from it
          const [up, down] = sl.edge === undefined || hit.edge === sl.edge ? have : [have[1], have[0]];
          void change({ op: "platformEdges", node: sl.group.station, platform: sl.row.platform, key: sl.group.rows[hit.row].key, right: p.right, up, down });
        }
      } else if (at && at !== drag.from) {
        say(t("stationInspector.dragWrongGap"), true);
      }
    }
    setDrag(null);
  };
  const remove = (sl: Slot) => {
    const g = sl.group;
    // T-5445: a by-track node station's platform (no edges) goes as an anchor's does, both its edges taken away
    if (g.kind === 3 && platforms(g) > 1) return void change({ op: "platformEdges", node: g.station, platform: sl.row.platform, right: p.right, up: 0, down: 0 });
    if (platforms(g) > 1) {
      if (looped(g)) return void change({ op: "stationTracks", node: g.station, one: true });
      const keep = g.rows.find((r) => r !== sl.row && r.platform >= 0 && r.way !== 3);
      return void change(keep ? { op: "stationWay", node: g.station, heading: headingOf(keep.way as 1 | 2) } : { op: "stationTracks", node: g.station, one: true });
    }
    if (g.station === s.num) return say(t("stationInspector.needsPlatform"), true);
    // the twin's last platform: the twin goes, as Remove station takes it
    void removeThing({ kind: "station", node: g.station });
  };
  const slotTip = (sl: Slot, clickable: boolean, draggable: boolean) => {
    const g = sl.group;
    const addPrice = sl.edge === undefined ? g.price : sl.row.edgePrice;
    const tip = sl.edge !== undefined && sl.state ? [t(USE_TIP[sl.state - 1])]
      : !sl.on ? [t("stationInspector.addPlatform"), ...(addPrice > 0 ? [t("stationUpgrades.costs", { price: money(addPrice * 1e6) })] : [])]
      : !clickable ? []
      : [g.station === s.num && platforms(g) === 1 ? t("stationInspector.needsPlatform") : t("stationInspector.removePlatform")];
    return [...tip, ...(draggable ? [t("stationInspector.dragEdge")] : []), ...(isHeld(sl) ? [t("stationInspector.heldEdge")] : [])].join("\n");
  };

  // T-3964: a joined station's stop nodes, each a group with Make a separate station beside its upper platform
  const nodes = stationNodes(s.id);
  const stations = stationsById(w);
  const out = [];
  for (let gi = 0; gi < p.groups.length; gi++) {
    const g = p.groups[gi];
    const planned = stations.get(String(g.station))?.built === false;
    const fixed = g.kind === 3;
    if (out.length) out.push(<div key={`${g.station}:gap`} class="pp-gap" />, <span key={`${g.station}:gapx`} />);
    const separable = nodes.length > 1 && nodes.includes(String(g.station));
    // a platform's place: above the upper half's tracks, below the lower half's
    const n = g.rows.length;
    const hasEdges = g.rows.some((r) => r.edges > 0);
    const slots: (Slot | null)[][] = g.rows.map(() => [null, null]);
    g.rows.forEach((r, i) => {
      const side = n === 1 ? 0 : i < n / 2 ? 0 : 1;
      // a platform with edges has its place on the side of its track each edge is (a dashed box where it has none)
      if (r.platform >= 0 && r.edges && g.station >= 0) {
        slots[i][0] = { group: g, row: r, on: (r.edges & 3) > 0, edge: 0, state: r.edges & 3 };
        slots[i][1] = { group: g, row: r, on: r.edges >> 2 > 0, edge: 1, state: r.edges >> 2 };
      } else if (r.platform >= 0) slots[i][side] = { group: g, row: r, on: true };
      else if (g.station >= 0 && fixed) {
        if (hasEdges) {
          slots[i][0] = { group: g, row: r, on: false, edge: 0, state: 0 };
          slots[i][1] = { group: g, row: r, on: false, edge: 1, state: 0 };
        } else {
          slots[i][side] = { group: g, row: r, on: false, edge: side, state: 0 };
        }
      } else if (!fixed && (g.station < 0 || n === 2)) slots[i][side] = { group: g, row: r, on: false };
    });
    // T-5229, T-5272: "+" controls only at the outermost top and bottom of the picture (at most 2, none between groups)
    const piece = g.rows[0]?.piece ?? -1;
    const edge = piece >= 0 ? edgeOf(w, piece) : undefined;
    const canAddTrack = g.station >= 0 && !!edge && edge.kind !== 4;
    const upSide: -1 | 1 = (() => {
      if (!edge) return 1;
      const a = w.nodes.get(edge.a), b = w.nodes.get(edge.b);
      if (!a || !b) return 1;
      const dx = (b.lng - a.lng) * Math.cos((a.lat * Math.PI) / 180), dy = b.lat - a.lat;
      return dx * Math.cos(p.right) + dy * Math.sin(p.right) >= 0 ? 1 : -1;
    })();
    if (gi === 0 && canAddTrack) out.push(<AddTrackButton key={`${g.station}:add:up`} station={g.station} piece={piece} side={upSide} />, <span key={`${g.station}:add:upx`} />);
    // a stop on single track takes its second platform with a passing loop
    if (n === 1 && !fixed && g.rows[0].platform >= 0) slots[0][1] = { group: g, row: g.rows[0], on: false };
    // T-5444: every gap a block may drop onto is drawn, bare where no block is (between the tracks of a station by axis or by track)
    const targetsOf = slots.map((pair, i) => pair.map((sl, side) => sl ? dragTargets(sl, i, gapKey(g.station, i + side)) : new Map<string, DragTarget>()));
    const dropGaps = new Set(targetsOf.flat().flatMap((m) => [...m.keys()]));
    // T-4829: two edges facing each other across a gap are one island, drawn as one block
    const joined = (i: number) => !!(slots[i][1]?.on && slots[i + 1]?.[0]?.on);
    const slotEl = (sl: Slot | null, key: string, row: number, below: boolean, sep?: boolean) => {
      const edged = sl?.edge !== undefined;
      const clickable = !fixed || edged || (!!sl?.on && g.station >= 0 && !looped(g));
      const gap = gapKey(g.station, below ? row + 1 : row);
      const targets = targetsOf[row][below ? 1 : 0];
      const draggable = targets.size > 0;
      const still = !clickable && !draggable;
      const tip = sl && !still ? slotTip(sl, clickable, draggable) : undefined;
      const moving = !!(sl && drag?.moved && sameSlot(drag.sl, sl));
      const island = below ? (joined(row) ? " isl-a" : "") : row > 0 && joined(row - 1) ? " isl-b" : "";
      return (
        <div key={key} class={"pp-slot" + (drag?.moved && drag.targets.has(gap) ? (drag.over === gap ? " drop over" : " drop") : "")} data-gap={gap}>
          {sl && (
            <span class={"pp-platform" + (sl.on ? "" : " add") + (still ? " fixed" : "") + (isHeld(sl) ? " held" : sl.on && planned ? " planned" : "") + (moving ? " moving" : "") + (sl.on ? island : "")}
              role={still ? undefined : "button"} aria-label={tip} data-tip={drag?.moved ? undefined : tip}
              onPointerDown={draggable ? grab(sl, row, gap, targets, clickable) : undefined} onPointerMove={draggable ? pull : undefined} onPointerUp={draggable ? drop : undefined} onPointerCancel={draggable ? () => setDrag(null) : undefined}
              onClick={!clickable ? undefined : () => {
                if (dragged.current) { dragged.current = false; return; }
                if (edged) { if (sl.on) stepEdge(sl); else setEdges(sl, sl.edge!, 1); } else if (sl.on) remove(sl); else add(sl);
              }}>
              {edged && sl.on && <UseMark state={sl.state!} edge={sl.edge!} />}
            </span>
          )}
          {sep && (
            <button class="btn icon mini pp-sep" aria-label={t("stationInspector.separateStation")} data-tip={t("stationInspector.separateStation")}
              onClick={() => void edit({ op: "separateStation", node: g.station })}><SeparateIcon /></button>
          )}
        </div>
      );
    };
    const pick = (r: Row) => edge && !touchInput.value
      ? () => pickPictureTrack(r.piece, edge.tracks === 1 ? null : r.slot) : undefined;
    // A held track can still run both ways until Construct. The controls edit its planned direction.
    const arrows = !edge || looped(g) ? null : g.rows.map((r, i) => {
      const dir = trackDir(edge, r.slot);
      const target: DirectionTarget = edge.tracks === 1
        ? { single: [edge] } : { multi: [{ edge: r.piece, slot: r.slot }] };
      const row = directionRow(`${r.piece}:${r.slot}`, dir === null ? "both" : boundOf(w, edge, dir), n >= 2 ? i + 1 : null, target);
      row.pick = pick(r);
      return row;
    });
    g.rows.forEach((r, i) => {
      if (i === 0 || slots[i][0]) out.push(slotEl(slots[i][0], `${g.station}:${i}:up`, i, false, i === 0 && separable), <span key={`${g.station}:${i}:upx`} />);
      const shown = new Map<string, LineInput>();
      for (const num of r.lines) { const l = shownLine(num); if (l) shown.set(l.id, l); }
      const lines = sortLines([...shown.values()]);
      const track = edgeOf(w, r.piece);
      const blueprint = track && !trackBuilt(track, r.slot);
      const wayColour = blueprint ? "var(--bp-fill)" : r.way === 3 ? "var(--none-grey)" : r.way === 1 ? "var(--dl-high)" : "var(--dl-low)"; // i18n-ignore: CSS colours
      const stroke = (
        <>
          {arrows && n >= 2 && <span class="pp-num" aria-hidden="true">{i + 1}</span>}
          <svg width="100%" height="12" aria-hidden="true">
            <line x1="1" x2="100%" y1="6" y2="6" stroke={wayColour} stroke-width="2.5" />
            {(r.way === 3 ? [[0.3, -1], [0.7, 1]] : [[0.3, r.way === 1 ? 1 : -1], [0.7, r.way === 1 ? 1 : -1]]).map(([at, d]) => (
              <svg x={`${at * 100}%`} y="6" overflow="visible">
                <path d={d > 0 ? "M-2.5 -3.5 L1.5 0 L-2.5 3.5" : "M2.5 -3.5 L-1.5 0 L2.5 3.5"} fill="none" stroke={wayColour} stroke-width="1.5" />
              </svg>
            ))}
          </svg>
        </>
      );
      const loopPick = arrows ? undefined : pick(r);
      const Stroke = loopPick ? "button" : "div";
      out.push(
        arrows
          ? <DirectionToggle key={`${g.station}:${i}`} class="pp-track" rows={arrows} label={arrows[i].label} mouse={arrows[i]}>{stroke}</DirectionToggle>
          : <Stroke key={`${g.station}:${i}`} class="pp-track" onClick={loopPick} data-tip={t("trackInspector.oneTrack", { bound: r.way === 3 ? "both" : compass(headingOf(r.way)) })}>{stroke}</Stroke>,
        <span key={`${g.station}:${i}:l`} class="bullets pp-lines">
          {lines.slice(0, CHIPS).map((l) => <span class="pp-chip" onClick={() => (selection.value = { kind: "line", line: l.id })}><Chip line={l} size="sm" /></span>)}
          {lines.length > CHIPS && <span class="stop-more" data-tip={lines.slice(CHIPS).map((l) => l.name).join("\n")}>+</span>}
        </span>,
      );
      if (i === n - 1 || slots[i][1] || (!slots[i + 1][0] && dropGaps.has(gapKey(g.station, i + 1)))) out.push(slotEl(slots[i][1], `${g.station}:${i}:down`, i, true), <span key={`${g.station}:${i}:downx`} />);
    });
    if (gi === p.groups.length - 1 && canAddTrack) out.push(<AddTrackButton key={`${g.station}:add:down`} station={g.station} piece={piece} side={(upSide === 1 ? -1 : 1) as -1 | 1} />, <span key={`${g.station}:add:downx`} />);
  }
  return <div class="platform-picture" role="group" aria-label={t("stationInspector.platformPicture")}>{out}</div>;
}
