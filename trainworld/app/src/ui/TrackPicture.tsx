// T-3956: the selection bar's track picture (notes/T-3444-design/03-tools.md "The second click"): one short stroke per
// track of the place picked, red where trains head east (north on north-south track), blue the other way, grey both
// ways, the picked ones bold, each with a small arrowhead at the end its trains head to (both ends two way, T-4848). A
// click on a stroke picks that one track; on the one picked, the whole place again.
// T-5457: on one track a click, and with Shift on any, makes it one way or two way; a right-click turns a one-way one around.
// T-4024: with the whole place picked, a + above and below adds a track on that side (Add a track).

import { t } from "../i18n";
import { addTrackPicked, bpPicked, oneWayPicked, oneWayPieces, oneWayTracks, onlyOneKind, pickedTracks, pickPlace, reversePicked, reverseTracks, selectPicked } from "../game/blueprintPick";
import { boundOf, isPicked, placeTracks, type PlaceTrack } from "../game/oneTrack";
import type { TrackEdge } from "../game/types";
import { tool } from "../game/ui";
import { world } from "../game/world";
import { describeIssues } from "../game/issues";
import { money } from "../game/format";
import { useLatestAnswer } from "./useClockQuery";
import { queryClock } from "../workers/clockClient";

const W = 36, STEP = 8, PAD = 4, PLUS = 10;
/** T-4848: an arrowhead's length and half its height, px, on a bold (picked) stroke and a thin one: under half STEP, so
 * the heads of tracks side by side stay apart */
const HEAD = { on: [5, 3], off: [4.5, 2.5] } as const;

/** T-4024: Add a track's preview for the pick's pieces on `side` (1 left, -1 right of the first, 0 the roomier side):
 * whether it can, its hover (the price and the segments, or why not; null while asked for) and the counts its notice
 * says. */
export function useAddTrack(pieces: number[], side: -1 | 0 | 1): { tip: string | null; ok: boolean; counts: { done: number; total: number; why: string } | null } {
  const w = world.value;
  const key = pieces.join(",");
  const answer = useLatestAnswer(pieces.length ? async () => {
    const d = await queryClock({ what: "addTrack", edges: pieces, side });
    if (!d) return null;
    const why = d.length > 3 ? describeIssues(String.fromCharCode(...d.subarray(3)).split("\n").filter(Boolean)) : "";
    return { price: d[0], done: d[1], total: d[2], why };
  } : null, [key, side, w?.version]);
  if (!pieces.length || !answer) return { tip: null, ok: false, counts: null };
  const ok = answer.price >= 0 && answer.done > 0;
  const tip = ok
    ? [t("blueprint.addTrackFor", { segments: answer.done, price: money(answer.price * 1e6) }), ...(side === 0 ? [t("blueprint.addTrackSegments")] : []), ...(answer.why ? [t("blueprint.addTrackSome", { why: answer.why })] : [])].join("\n")
    : [t("blueprint.addTrack"), answer.why || t("blueprintPick.addNone")].join("\n");
  return { tip, ok, counts: { done: answer.done, total: answer.total, why: answer.why } };
}

export function TrackPicture() {
  const p = bpPicked.value, w = world.value;
  const place = w ? pickPlace(p) : null;
  const tracks = w && place ? placeTracks(w, place) : [];
  const picked = pickedTracks(p);
  const row = (id: number) => w!.edges.find((e) => e.id === id)!;
  // the top of the picture is a piece's left looking a to b where it heads east or north (`placeTracks`)
  const leftUp = (e: TrackEdge) => { const b = boundOf(w!, e, 0); return b === "east" || b === "north"; };
  const whole = tracks.length >= 2 && !picked && tracks.every((x) => row(x.edge).kind !== 4);
  const top = whole ? row(tracks[0].edge) : null, bottom = whole ? row(tracks[tracks.length - 1].edge) : null;
  const up = useAddTrack(top ? [top.id] : [], top && leftUp(top) ? 1 : -1);
  const down = useAddTrack(bottom ? [bottom.id] : [], bottom && leftUp(bottom) ? -1 : 1);
  if (!w || !place || tracks.length < 1) return null;
  // where a track's trains head in the picture, whose right is east (north on north-south track): 1 right, -1 left, 0 both
  const heading = (tr: PlaceTrack): -1 | 0 | 1 => {
    if (tr.dir === null) return 0;
    const b = boundOf(w, row(tr.edge), tr.dir);
    return b === "east" || b === "north" ? 1 : -1;
  };
  const colour = (h: number) => (h === 0 ? "var(--none-grey)" : h > 0 ? "var(--dl-high)" : "var(--dl-low)");
  const label = (tr: PlaceTrack, i: number) => t("stopMarkers.platformTrack", { num: i + 1, bound: tr.dir === null ? "both" : boundOf(w, row(tr.edge), tr.dir) });
  const pickTrack = (tr: PlaceTrack) => {
    const again = !!picked && picked.length === 1 && isPicked(tr, picked, []);
    bpPicked.value = onlyOneKind(again ? { edges: place, stations: [] } : { edges: [tr.edge], stations: [], ...(tr.slot !== null ? { tracks: [{ edge: tr.edge, slot: tr.slot }] } : {}) });
    if (tool.peek() === "select") selectPicked();
  };
  // T-5457: Shift-click flips a track one way / two way and right-click turns a one-way track around. They act on the
  // picked tracks when this one is among them (a traced stretch, a picked run of pieces), else on this track alone.
  const direct = (tr: PlaceTrack, turn: boolean) => {
    if (tr.slot === null) {
      const pieces = oneWayPieces(p), mine = pieces.some((e) => e.id === tr.edge) ? pieces : [row(tr.edge)];
      return void (turn ? reversePicked(mine) : oneWayPicked(mine));
    }
    const ones = picked && isPicked(tr, picked, []) ? picked : [{ edge: tr.edge, slot: tr.slot }];
    return void (turn ? reverseTracks(ones) : oneWayTracks(ones));
  };
  const tip = (tr: PlaceTrack, i: number) => [label(tr, i), ...(tr.dir === null ? [t("trackPicture.makeOneWay")] : [t("trackPicture.reverse"), t("trackPicture.makeTwoWay")])].join("\n");
  const h = PAD * 2 + STEP * (tracks.length - 1);
  const plus = (a: ReturnType<typeof useAddTrack>, e: TrackEdge, side: -1 | 1) => (
    <button class="btn icon tp-add" aria-label={t("trackPicture.addSide")} data-tip={a.tip ?? undefined} disabled={!a.ok}
      onClick={() => void addTrackPicked([e.id], side, a.counts)}>
      <svg width={PLUS} height={PLUS} viewBox="0 0 10 10" aria-hidden="true"><path d="M5 1.5v7M1.5 5h7" /></svg>
    </button>
  );
  return (
    <span class={"track-picture" + (whole ? " with-add" : "")} role="group" aria-label={t("trackPicture.label")}>
      {top && plus(up, top, leftUp(top) ? 1 : -1)}
      <svg width={W} height={h} viewBox={`0 0 ${W} ${h}`}>
        {tracks.map((tr, i) => {
          const y = PAD + STEP * i, on = isPicked(tr, picked, p.edges), h = heading(tr), c = colour(h);
          const [len, half] = on ? HEAD.on : HEAD.off;
          // the stroke runs into the head, its round end inside it
          const head = (to: 1 | -1) => { const tip = to > 0 ? W - 1 : 1, base = tip - to * len; return `M${tip} ${y}L${base} ${y - half}L${base} ${y + half}Z`; };
          return (
            <g key={`${tr.edge}:${tr.slot}`} class="tp-track" role="button" aria-label={label(tr, i)} data-tip={tip(tr, i)} aria-pressed={on}
              onClick={(e) => (e.shiftKey || tracks.length < 2 ? direct(tr, false) : pickTrack(tr))}
              onContextMenu={(e) => { e.preventDefault(); if (tr.dir !== null) direct(tr, true); }}>
              <rect x={0} y={y - STEP / 2} width={W} height={STEP} fill="transparent" stroke="none" />
              <g opacity={on ? 1 : 0.55}>
                <line x1={h <= 0 ? 1 + len : 2} x2={h >= 0 ? W - 1 - len : W - 2} y1={y} y2={y} stroke={c} stroke-width={on ? 4 : 2} stroke-linecap="round" />
                {h >= 0 && <path d={head(1)} fill={c} stroke="none" />}
                {h <= 0 && <path d={head(-1)} fill={c} stroke="none" />}
              </g>
            </g>
          );
        })}
      </svg>
      {bottom && plus(down, bottom, leftUp(bottom) ? -1 : 1)}
    </span>
  );
}
