// T-1436: one rider of a selected train. Drawn from the train's own riders (game/riderSample.ts,
// on the boarding account's boardings and the line's alighting shares), then asked of the demand
// workers as the trip explorer asks: the perceived minutes by train and by car. A way into the
// explorer for the same two stations.

import type { Vehicle } from "../../game/vehicle";
import { runStops } from "../../game/lineRuns";
import { useCallback, useEffect, useRef, useState } from "preact/hooks";
import { countryAt } from "../../game/holidays";
import { moneyState } from "../../game/money";
import { demandView } from "../../game/demand";
import { exact } from "../../game/format";
import { PERIODS } from "../../game/periods";
import { lowerWord, t } from "../../i18n";
import { asFilter, isLong, purposeColour, purposeName, type PurposeKey } from "../../game/purposes";
import { pickPurpose, pickStops, purposeWeights, type LineAlight } from "../../game/riderSample";
import { stationPoint, tripOpenedFrom, tripPeriod } from "../../game/trip";
import type { LineInput, Selection } from "../../game/types";
import { display, purposeFilter, selection } from "../../game/ui";
import { stationNames, stopsById, world } from "../../game/world";
import { pickLook, sprite, type Look } from "../../map/faces";
import { riderTrip, type RiderTrip } from "../../map/tripView";
import { Icon } from "../widgets";
import { minText, noRoad, pctWhole } from "../../game/tripText";

interface Rider {
  from: number;
  to: number;
  purpose: PurposeKey;
  look: Look;
}

function Portrait({ look }: { look: Look }) {
  const draw = useCallback((canvas: HTMLCanvasElement | null) => {
    if (canvas) sprite(look, canvas, devicePixelRatio);
  }, [look]);
  return <canvas ref={draw} aria-hidden="true" />;
}

/** Draws that found no answer for the pair before the block says so. */
const TRIES = 6;

const pct = (v: number | null) => (v === null ? "" : pctWhole(v));

export function OneRider({ line, riders, run, seg, p, vehicle }: { line: LineInput; riders: LineAlight; run: number; seg: number; p: number; vehicle: Vehicle }) {
  const w = world.value;
  const dv = demandView.value;
  const n = line.stops.length;
  const st = w?.lineStats[line.id];
  const stops = runStops(line.stops, st?.backRun, run);
  const last = stops.length - (st?.loop === "circle" ? 2 : 1);
  const picked = useRef<Rider | null>(null);
  const tries = useRef(0);
  const [, again] = useState(0);
  const [read, setRead] = useState<{ id: string; trip: RiderTrip | null | undefined } | null>(null);
  const weights = dv ? purposeWeights(dv, line.id, p, n, run, seg) : [];

  let r = picked.current;
  // a rider who has got off by now is replaced
  if (!r || r.to <= seg || r.from > seg) {
    const shares = riders.shares[p].subarray(run * n, run * n + stops.length);
    const at = pickStops({ board: riders.board[p], run, n, seg, last, shares, rand: Math.random });
    const stop = at && w && stopsById(w).get(stops[at.from]);
    r = picked.current = at ? {
      ...at,
      purpose: pickPurpose(weights, Math.random),
      look: pickLook("happy", Math.random, stop ? countryAt(stop.lng, stop.lat) : null, moneyState.peek()?.bought),
    } : null;
  }
  const id = r ? `${line.id}:${run}:${r.from}:${r.to}:${r.purpose}:${p}` : "";

  useEffect(() => {
    if (!r || !w) return;
    const a = stationPoint(stops[r.from]), b = stationPoint(stops[r.to]);
    if (!a || !b) return;
    let live = true;
    riderTrip(a, b, r.purpose, p).then((trip) => {
      if (!live) return;
      // an inter-city purpose between two stations of one zone is read as one of the local purposes
      if (trip && !trip.market && isLong(r!.purpose)) {
        picked.current = { ...r!, purpose: pickPurpose(weights.filter((x) => !isLong(x.key)), Math.random) };
        again((x) => x + 1);
      } else if (trip === null && tries.current < TRIES) {
        // no answer for this pair: draw another
        tries.current++;
        picked.current = null;
        again((x) => x + 1);
      } else setRead({ id, trip });
    });
    return () => { live = false; };
  }, [id, dv?.version, dv?.round]);

  if (!r || !w) return null;
  const name = stationNames(w);
  const from = name.get(stops[r.from]) ?? t("oneRider.aStation"), to = name.get(stops[r.to]) ?? t("oneRider.aStation");
  const trip = read?.id === id ? read.trip : undefined;
  const total = weights.reduce((s, x) => s + x.w, 0);
  const purposeTip = total > 0
    ? t("oneRider.drawnFrom", { count: exact(total), period: lowerWord(PERIODS[p].name) }) + "\n" + [...weights].sort((x, y) => y.w - x.w).slice(0, 4).map((x) => `${purposeName(x.key)} ${pct(x.w / total)}`).join("\n")
    : t("oneRider.noSplit");
  const better = trip && trip.train !== null && trip.car !== null ? (trip.train <= trip.car ? "train" : "car") : null;
  const chances = trip && trip.pTrain !== null && trip.pDrive !== null
    ? "\n" + t("oneRider.chances", { period: lowerWord(PERIODS[p].name), train: pct(trip.pTrain), drive: pct(trip.pDrive) })
    : "";
  const minutes = (m: number | null | undefined, none: string) =>
    m === undefined ? <span class="muted">…</span> : m === null ? <span class="muted" data-tip={none}>{t("oneRider.none")}</span> : minText(m);
  const another = () => {
    tries.current = 0;
    picked.current = null;
    again((x) => x + 1);
  };
  const open = () => {
    const a = stationPoint(stops[r!.from]), b = stationPoint(stops[r!.to]);
    if (!a || !b) return;
    const back = selection.peek();
    const trip: Selection = { kind: "trip", from: a, to: b, fromStation: stops[r!.from], toStation: stops[r!.to] };
    tripOpenedFrom.value = { trip, from: back, places: null };
    purposeFilter.value = asFilter(r!.purpose);
    selection.value = trip;
    // the explorer resets the period for a new trip; the rider's is the one riding now
    tripPeriod.value = p;
  };
  return (
    <>
      <div class="h">
        <span data-tip={t("oneRider.tip", { vehicle })}>{t("oneRider.title")}</span>
        <span class="one-rider-acts">
          <button class="btn icon mini" aria-label={t("oneRider.another")} data-tip={t("oneRider.another")} onClick={another}><Icon.cycle /></button>
          <button class="btn icon mini" aria-label={t("oneRider.open")} data-tip={t("oneRider.open")} onClick={open}><Icon.route /></button>
        </span>
      </div>
      <div class="rider-details">
        <ul class="rows one-rider">
          <li data-tip={t("oneRider.fromTip", { name: from })}>
            <span class="grow">{t("oneRider.from")}</span>
            <span class="val name">{from}</span>
          </li>
          <li data-tip={t("oneRider.toTip", { name: to })}>
            <span class="grow">{t("oneRider.to")}</span>
            <span class="val name">{to}</span>
          </li>
          <li data-tip={purposeTip}>
            <span class="grow">{t("oneRider.purpose")}</span>
            <span class="val rider-purpose"><i class="mk" style={{ background: purposeColour(r.purpose) }} /> {purposeName(r.purpose)}</span>
          </li>
        </ul>
        {display.value.faces && <Portrait look={r.look} />}
      </div>
      <ul class="rows one-rider">
        <li class={better === "train" ? "b" : ""} data-tip={t("oneRider.trainTip") + chances}>
          <span class="grow">{t("oneRider.train")}</span>
          <span class="val">{minutes(trip === undefined ? undefined : trip?.train ?? null, t("oneRider.noTrain"))}</span>
        </li>
        <li class={better === "car" ? "b" : ""} data-tip={t("oneRider.carTip") + chances}>
          <span class="grow">{t("oneRider.car")}</span>
          <span class="val">{minutes(trip === undefined ? undefined : trip?.car ?? null, trip?.apart ? noRoad() : t("oneRider.noCar"))}</span>
        </li>
      </ul>
    </>
  );
}
