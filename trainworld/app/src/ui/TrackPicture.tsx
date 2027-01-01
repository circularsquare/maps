// T-3956: the selection bar's track picture (notes/T-3444-design/03-tools.md "The second click"): one short stroke per
// track of the place picked, red where trains head east (north on north-south track), blue the other way, grey both
// ways, the picked ones bold, each with a small arrowhead at the end its trains head to (both ends two way, T-4848). A
// click on a stroke picks that one track; on the one picked, the whole place again.
// T-5457/T-5469/T-6080: Shift-click makes a track one way or two way; right-click turns a one-way one around;
// Alt-click makes a set or non-default track automatic again.
// T-4024: with the whole place picked, a + above and below adds a track on that side (Add a track).

import { useRef } from "preact/hooks";
import { t } from "../i18n";
import { addTrackPicked, bpPicked, canMakeAuto, directTracks, onePlace, oneWayPieces, onlyOneKind, pickedState, pickedTracks, pickPlace, pickStretch, removeOuterTrack, selectPicked, tracedPick, withoutCrossovers, type BpPicked, type DirectionTarget } from "../game/blueprintPick";
import { edgeOf } from "../game/worldDiff";
import { boundOf, isPicked, leftUp, placeTracks, type Bound, type PlaceTrack } from "../game/oneTrack";
import { tool } from "../game/ui";
import { world } from "../game/world";
import { editsSentCount } from "../game/pending";
import { describeIssues } from "../game/issues";
import { money } from "../game/format";
import { useLatestAnswer } from "./useClockQuery";
import { queryClock } from "../workers/clockClient";
import { TrackArrows, type TrackArrowRow } from "./TrackArrows";
import { WholeOnly } from "./widgets";
import { kindOf, trackAt, TRACK_SPECS } from "../game/trackKinds";

const PLUS = 10;

/** T-4024, T-7175: Add a track's preview for the pick's pieces on `side` (1 left, -1 right of the first), or with
 * `station` along that station's platform box: whether it can, its hover (the price and the segments, or why not; null
 * while asked for), and the counts its notice says. */
export function useAddTrack(pieces: number[], side: -1 | 1, station?: number): { tip: string | null; ok: boolean; counts: { done: number; total: number; why: string } | null } {
  const w = world.value;
  const key = pieces.join(",");
  const asker = useRef(null);
  const answer = useLatestAnswer(pieces.length ? async (live) => {
    const d = await queryClock({ what: "addTrack", edges: pieces, side, ...(station !== undefined ? { station } : {}), asker }, false, live);
    if (!d) return null;
    const n = d.length > 3 ? d[3] : 0;
    const kinds = d.length > 4 + n ? String.fromCharCode(...d.subarray(4 + n)).split("\n").filter(Boolean) : [];
    // worded when read, so the kept answer follows the language
    return { price: d[0], done: d[1], total: d[2], get why() { return kinds.length ? describeIssues(kinds) : ""; } };
  } : null, [key, side, station, w?.version]);
  if (!pieces.length || !answer) return { tip: null, ok: false, counts: null };
  const ok = answer.price >= 0 && answer.done > 0;
  const tip = ok
    ? [
        t("blueprint.addTrackFor", { segments: answer.done, price: money(answer.price * 1e6) }),
        ...(answer.why ? [t("blueprint.addTrackSome", { why: answer.why })] : []),
        ...(station !== undefined ? [t("trackPicture.addShift")] : []),
      ].join("\n")
    : [t("blueprint.addTrack"), answer.why || t("blueprintPick.addNone")].join("\n");
  return { tip, ok, counts: answer };
}

export function directionRow(key: string, bound: Bound | "both", num: number | null, target: DirectionTarget): TrackArrowRow {
  return {
    key,
    dir: bound === "both" ? 0 : bound === "east" || bound === "north" ? 1 : -1,
    label: num === null ? t("trackInspector.oneTrack", { bound }) : t("stopMarkers.platformTrack", { num, bound }),
    oneWay: bound !== "both",
    canAuto: canMakeAuto(target),
    act: (a) => directTracks(target, a),
  };
}

export function pickPictureTrack(edge: number, slot: number | null, pick?: BpPicked) {
  const next = onlyOneKind(pick ?? { edges: [edge], stations: [], ...(slot !== null ? { tracks: [{ edge, slot }] } : {}) });
  bpPicked.value = next;
  if (tool.peek() === "select") selectPicked();
  return next;
}

export function TrackPicture() {
  const w = world.value, pick = bpPicked.value;
  const previous = useRef<{ narrowed: BpPicked; whole: BpPicked; within?: ReadonlySet<number>; after: number } | null>(null);
  if (previous.current?.narrowed !== pick) previous.current = null;
  const p = w ? withoutCrossovers(w, { ...pick, stations: [] }) : pick;
  const one = w ? onePlace(p) : null;
  const stretch = w && one === null ? pickStretch(p) : null;
  const place = w ? pickPlace(p, one, stretch) : null;
  const tracks = w && place ? placeTracks(w, place) : [];
  const picked = pickedTracks(p);
  const row = (id: number) => edgeOf(w!, id)!;
  const whole = tracks.length >= 1 && (one !== null || stretch !== null) && tracks.every((x) => row(x.edge).kind !== 4);
  const top = whole ? row(tracks[0].edge) : null, bottom = whole ? row(tracks[tracks.length - 1].edge) : null;
  const asStretch = !!stretch && place?.length === 1;
  const upPieces = top ? (asStretch ? stretch : [top.id]) : [];
  const downPieces = bottom ? (asStretch ? stretch : [bottom.id]) : [];
  const upSide = top && leftUp(w!, top) ? 1 : -1, downSide = bottom && leftUp(w!, bottom) ? -1 : 1;
  const up = useAddTrack(upPieces, upSide);
  const down = useAddTrack(downPieces, downSide);
  if (!w || !place || tracks.length < 1) return null;
  const pickTrack = async (tr: PlaceTrack) => {
    const after = editsSentCount();
    const prior = previous.current?.after === after ? previous.current : null;
    const restore = prior?.whole ?? { edges: stretch ?? place, stations: [] };
    if (isPicked(tr, picked, prior ? p.edges : [])) {
      pickPictureTrack(tr.edge, tr.slot, restore);
      return;
    }
    // A loose end can shorten the first trace without limiting the next arrow.
    const within = prior ? prior.within : asStretch ? new Set(stretch) : undefined;
    const found = within ? await tracedPick(tr, within) : undefined;
    if (bpPicked.peek() !== pick || editsSentCount() !== after || (within && !found)) return;
    const narrowed = pickPictureTrack(tr.edge, tr.slot, found);
    previous.current = { narrowed, whole: picked || prior ? restore : pick, within, after };
  };
  const targetsFor = (tr: PlaceTrack): DirectionTarget => {
    if (tr.slot === null) {
      const pieces = oneWayPieces(p);
      return { single: pieces.some((e) => e.id === tr.edge) ? pieces : [row(tr.edge)] };
    }
    return { multi: picked && isPicked(tr, picked, []) ? picked : [{ edge: tr.edge, slot: tr.slot }] };
  };
  const rows: TrackArrowRow[] = tracks.map((tr, i) => ({
    ...directionRow(`${tr.edge}:${tr.slot}`, tr.dir === null ? "both" : boundOf(w, row(tr.edge), tr.dir), i + 1, targetsFor(tr)),
    fast: kindOf(trackAt(row(tr.edge), tr.slot ?? 0)) === TRACK_SPECS.highSpeed.id,
    bold: isPicked(tr, picked, p.edges),
    pressed: isPicked(tr, picked, p.edges),
    pick: () => pickTrack(tr),
  }));
  // (named by side: WholeOnly wraps a greyed pair, so its place among the children does not say)
  const controls = (a: ReturnType<typeof useAddTrack>, pieces: number[], side: -1 | 1, at: "top" | "bottom") => {
    const width = row(pieces[0]).tracks;
    const minus = width > 1 && t("trackPicture.remove", { segments: pieces.filter((id) => row(id).tracks === width).length });
    return (
      <WholeOnly off={pickedState.value.partly}>
        <span class={"tp-controls tp-" + at}>
          {minus && <button class="btn icon tp-remove" aria-label={minus} data-tip={minus}
            onClick={(e) => void removeOuterTrack(pieces, side, e.shiftKey)}>
            <svg width={PLUS} height={PLUS} viewBox="0 0 10 10" aria-hidden="true"><path d="M1.5 5h7" /></svg>
          </button>}
          <button class="btn icon tp-add" aria-label={t("trackPicture.addSide")} data-tip={a.tip ?? undefined} disabled={!a.ok}
            onClick={() => void addTrackPicked(pieces, side, a.counts)}>
            <svg width={PLUS} height={PLUS} viewBox="0 0 10 10" aria-hidden="true"><path d="M5 1.5v7M1.5 5h7" /></svg>
          </button>
        </span>
      </WholeOnly>
    );
  };
  return (
    <span class={"track-picture" + (whole ? " with-add" : "")} role="group" aria-label={t("trackPicture.label")}>
      {top && controls(up, upPieces, upSide, "top")}
      <TrackArrows rows={rows} />
      {bottom && controls(down, downPieces, downSide, "bottom")}
    </span>
  );
}
