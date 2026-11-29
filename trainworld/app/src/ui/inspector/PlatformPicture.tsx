// T-3964 (track rework stage 4e, notes/T-3444-design/03-tools.md "The station panel's platform picture"): the station
// across its tracks, turned to run left to right with north up (west up on north-south track). Trains heading right
// (east, or north) are red, the other way blue, both ways grey; each track's stopping lines at its right end. A
// platform is a grey block, a place one could go a dashed box: a click adds or removes one. On quad the pair beside
// shows too, with its twin station or the dashed boxes that place one.

import { t } from "../../i18n";
import { compass } from "../../game/oneTrack";
import { money } from "../../game/format";
import { platformRefusal, shownLine } from "../../game/issues";
import { removeThing } from "../../game/remove";
import { stationNodes } from "../../game/links";
import { selection } from "../../game/ui";
import type { LineInput, StationInput } from "../../game/types";
import { edit, say, world } from "../../game/world";
import type { EditOp } from "../../workers/protocol";
import { useClockQuery } from "../useClockQuery";
import { Chip } from "../widgets";

interface Row { piece: number; key: number; way: 1 | 2 | 3; platform: number; x: number; y: number; lines: number[] }
/** `station` -1: none yet (the pair beside); `kind` 0 a station by its node's axis, 3 by track (shown only), 1 or 2
 * where a station would go (on node `id`, on piece `id`); `price` US$M a constructed station pays for its second
 * platform */
interface Group { station: number; kind: number; id: number; price: number; rows: Row[] }
export interface Picture { right: number; groups: Group[] }

function parse(d: Float64Array): Picture | null {
  if (d.length < 2) return null;
  const groups: Group[] = [];
  let k = 2;
  for (let g = 0; g < d[1]; g++) {
    const group: Group = { station: d[k], kind: d[k + 1], id: d[k + 2], price: d[k + 3], rows: [] };
    const n = d[k + 4];
    k += 5;
    for (let r = 0; r < n; r++) {
      const nl = d[k + 7];
      group.rows.push({ piece: d[k], key: d[k + 1], way: d[k + 2] as 1 | 2 | 3, platform: d[k + 3], x: d[k + 4], y: d[k + 5], lines: Array.from(d.subarray(k + 8, k + 8 + nl)) });
      k += 8 + nl;
    }
    groups.push(group);
  }
  return { right: d[0], groups };
}

/** The picture of station `node`, asked again after each edit. */
export function usePicture(node: number | null): Picture | null {
  return useClockQuery(node === null ? null : { what: "stationPicture", node }, [node, world.value?.version], parse);
}

/** The stations a picture shows: the station and its twin on the pair beside. */
export const pictureStations = (p: Picture) => p.groups.filter((g) => g.station >= 0).map((g) => String(g.station));

// two platforms drawn apart, an arrow out from each
const SeparateIcon = () => <svg viewBox="0 0 16 16"><path d="M6 3v10M10 3v10M3.5 5.5L1 8l2.5 2.5M12.5 5.5L15 8l-2.5 2.5" /></svg>;

/** Bullets a track shows before the "+". */
const CHIPS = 4;

/** One place for a platform: beside track `row` of `group`, a block (`on`) or a dashed box. */
interface Slot { group: Group; row: Row; on: boolean }

/** A platform change sent quietly, so a refusal can name the line that needs the platform. */
async function change(op: EditOp): Promise<void> {
  const a = await edit(op, true);
  if (!a.ok && a.issues.length) say(platformRefusal(a.issues), true);
}

export function PlatformPicture({ s, p }: { s: StationInput; p: Picture }) {
  const w = world.value;
  if (!w) return null;
  const headingOf = (way: 1 | 2) => p.right + (way === 2 ? Math.PI : 0);
  const trackTip = (r: Row) => t("trackInspector.oneTrack", { bound: r.way === 3 ? "both" : compass(headingOf(r.way)) });
  // a station on single track with its passing loop: two rows on its one track
  const looped = (g: Group) => g.rows.length === 2 && g.rows[0].piece === g.rows[1].piece && g.rows[0].key === g.rows[1].key;
  const platforms = (g: Group) => g.rows.filter((r) => r.platform >= 0).length;

  const add = (sl: Slot) => {
    const g = sl.group;
    if (g.station >= 0) return void change({ op: "stationTracks", node: g.station, one: false });
    // the pair beside: a station there with this one platform, named as this one
    const one = { x: sl.row.x, y: sl.row.y };
    void change({ op: "addStation", at: g.kind === 1 ? { kind: "node", node: g.id, one } : { kind: "edge", edge: g.id, x: sl.row.x, y: sl.row.y, one }, platform: s.length, name: "" }); // i18n-ignore: change op kinds
  };
  const remove = (sl: Slot) => {
    const g = sl.group;
    if (platforms(g) > 1) {
      if (looped(g)) return void change({ op: "stationTracks", node: g.station, one: true });
      const keep = g.rows.find((r) => r !== sl.row && r.platform >= 0 && r.way !== 3);
      return void change(keep ? { op: "stationWay", node: g.station, heading: headingOf(keep.way as 1 | 2) } : { op: "stationTracks", node: g.station, one: true });
    }
    if (g.station === s.num) return say(t("stationInspector.needsPlatform"), true);
    // the twin's last platform: the twin goes, as Remove station takes it
    void removeThing({ kind: "station", node: g.station });
  };
  const slotTip = (sl: Slot) => {
    const g = sl.group;
    if (!sl.on) return [t("stationInspector.addPlatform"), ...(g.price > 0 ? [t("stationUpgrades.costs", { price: money(g.price * 1e6) })] : [])].join("\n");
    return g.station === s.num && platforms(g) === 1 ? t("stationInspector.needsPlatform") : t("stationInspector.removePlatform");
  };

  // T-3964: a joined station's stop nodes, each a group with Make a separate station by it
  const nodes = stationNodes(s.id);
  const out = [];
  for (const g of p.groups) {
    const fixed = g.kind === 3;
    if (out.length) out.push(<div key={`${g.station}:gap`} class="pp-gap" />, <span key={`${g.station}:gapx`} />);
    if (nodes.length > 1 && nodes.includes(String(g.station))) {
      out.push(
        <div key={`${g.station}:sep`} class="pp-head">
          <button class="btn icon mini" aria-label={t("stationInspector.separateStation")} data-tip={t("stationInspector.separateStation")} onClick={() => void edit({ op: "separateStation", node: g.station })}><SeparateIcon /></button>
        </div>,
        <span key={`${g.station}:sepx`} />,
      );
    }
    // a platform's place: above the upper half's tracks, below the lower half's
    const n = g.rows.length;
    const slots: (Slot | null)[][] = g.rows.map(() => [null, null]);
    g.rows.forEach((r, i) => {
      const side = n === 1 ? 0 : i < n / 2 ? 0 : 1;
      if (r.platform >= 0) slots[i][side] = { group: g, row: r, on: true };
      else if (!fixed && (g.station < 0 || n === 2)) slots[i][side] = { group: g, row: r, on: false };
    });
    // a stop on single track takes its second platform with a passing loop
    if (n === 1 && !fixed && g.rows[0].platform >= 0) slots[0][1] = { group: g, row: g.rows[0], on: false };
    const slotEl = (sl: Slot | null, key: string) => (
      <div key={key} class="pp-slot">
        {sl && (
          <span class={"pp-platform" + (sl.on ? "" : " add") + (fixed ? " fixed" : "")} role={fixed ? undefined : "button"} aria-label={fixed ? undefined : slotTip(sl)} data-tip={fixed ? undefined : slotTip(sl)}
            onClick={fixed ? undefined : () => (sl.on ? remove(sl) : add(sl))} />
        )}
      </div>
    );
    g.rows.forEach((r, i) => {
      if (i === 0 || slots[i][0]) out.push(slotEl(slots[i][0], `${g.station}:${i}:up`), <span key={`${g.station}:${i}:upx`} />);
      const shown = new Map<string, LineInput>();
      for (const num of r.lines) { const l = shownLine(num); if (l) shown.set(l.id, l); }
      const lines = [...shown.values()];
      const wayColour = r.way === 3 ? "var(--none-grey)" : r.way === 1 ? "var(--dl-high)" : "var(--dl-low)"; // i18n-ignore: CSS colours
      out.push(
        <div key={`${g.station}:${i}`} class="pp-track" data-tip={trackTip(r)}>
          <svg width="100%" height="12" aria-hidden="true">
            <line x1="1" x2="100%" y1="6" y2="6" stroke={wayColour} stroke-width="2.5" />
            {(r.way === 3 ? [[0.3, -1], [0.7, 1]] : [[0.3, r.way === 1 ? 1 : -1], [0.7, r.way === 1 ? 1 : -1]]).map(([at, d]) => (
              <svg x={`${at * 100}%`} y="6" overflow="visible">
                <path d={d > 0 ? "M-2.5 -3.5 L1.5 0 L-2.5 3.5" : "M2.5 -3.5 L-1.5 0 L2.5 3.5"} fill="none" stroke={wayColour} stroke-width="1.5" />
              </svg>
            ))}
          </svg>
        </div>,
        <span key={`${g.station}:${i}:l`} class="bullets pp-lines">
          {lines.slice(0, CHIPS).map((l) => <span class="pp-chip" onClick={() => (selection.value = { kind: "line", line: l.id })}><Chip line={l} size="sm" /></span>)}
          {lines.length > CHIPS && <span class="stop-more" data-tip={lines.slice(CHIPS).map((l) => l.name).join("\n")}>+</span>}
        </span>,
      );
      if (i === n - 1 || slots[i][1]) out.push(slotEl(slots[i][1], `${g.station}:${i}:down`), <span key={`${g.station}:${i}:downx`} />);
    });
  }
  return <div class="platform-picture" role="group" aria-label={t("stationInspector.platformPicture")}>{out}</div>;
}
