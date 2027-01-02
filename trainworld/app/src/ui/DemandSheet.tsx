// T-8511: the Demand window, opened from the help panel: every type of trip on one distance axis, with the hours they
// leave at and the open city's trips a day.

import { signal } from "@preact/signals";
import { useEffect, useMemo, useState } from "preact/hooks";
import { activeCity, cityById, viewedZone, type City } from "../game/cities";
import { placeCorridors } from "../game/corridorFigures";
import { demandAskTurn, demandView } from "../game/demand";
import { AXIS_KM, hourShares, rowColour, rowName, rowTotals, sheetLayers, sheetRows, worldLayers, type RowKey } from "../game/demandSheet";
import { bigDistance, count, metresFromShown, shortDistance } from "../game/format";
import { noTrips } from "../game/loading";
import { loadMarketRows, marketRowsReady } from "../game/marketRule";
import { PERIODS } from "../game/periods";
import { pct1, pctWhole } from "../game/tripText";
import { bandAt, binRange, binSums, layerCurves, type LengthLayers } from "../game/tripLengths";
import { marketOff, shownDay } from "../game/ui";
import { worldView } from "../game/worldTotals";
import { farTrips, lengthsOf, wantLengths } from "../game/zoneLengths";
import { t, type MessageKey } from "../i18n";
import { tPlace } from "../i18n/places";
import { CountryArcs } from "./CountryArcs";
import { unpinShown } from "./countryMap";
import { DayChoice } from "./DayChoice";
import { Landscape, SceneTile } from "./demandScenes";
import { Timing } from "./inspector/PurposeBreakdown";
import { bandTitle } from "./inspector/TripGraph";
import { Modal } from "./Modal";
import { pointedTip, tipBullet, tipGrid } from "./tip";

const demandOpen = signal(false);
export const openDemand = () => { demandOpen.value = true; };

const LINE: Record<RowKey, MessageKey> = {
  school: "demandSheet.lineSchool", errands: "demandSheet.lineErrands", social: "demandSheet.lineLeisure", medical: "demandSheet.lineMedical",
  work: "demandSheet.lineWork", attractions: "demandSheet.lineAttractions", airport: "demandSheet.lineAirports",
  far: "demandSheet.lineFar", farAbroad: "demandSheet.lineFarAbroad", holidays: "demandSheet.lineHolidays",
};

const [U0, U1] = AXIS_KM.map(Math.log10);
/** A length's place along the axis, 0 to 1. */
const at = (km: number) => Math.max(0, Math.min(1, (Math.log10(km) - U0) / (U1 - U0)));
/** The curves' drawing, stretched to its column. */
const W = 522, H = 58, N = 160, BLUR = 0.09;
/** The labelled lengths in the shown unit, and whether a phone has room for them. */
const TICKS: [number, narrow: boolean][] = [[0.5, true], [2, false], [10, true], [50, false], [200, true], [1000, false], [5000, true]];
const ticks = () => TICKS.map(([v, narrow]) => { const m = metresFromShown(v); return { m, at: at(m / 1000), cls: narrow ? "" : "ds-wide" }; });

type Layers = LengthLayers<RowKey>;
const WORLD = worldLayers();

/** `city`'s trips by row and length on the day shown; null while they are calculated, or with none to show. */
function useLayers(city: City | null): Layers | null {
  const dv = demandView.value, day = shownDay.value;
  useEffect(() => { if (city) wantLengths(city.id); }, [city?.id, dv?.version, dv?.round, day, demandAskTurn.value]);
  useEffect(() => { if (!marketOff()) void loadMarketRows(); }, []);
  const local = city && lengthsOf(city.id), market = city && placeCorridors(city.place);
  // the holidays and the border need the market rows
  const known = marketOff() || marketRowsReady.value;
  return useMemo(() => (city && local && market && known ? sheetLayers(city.place, local, farTrips(city.place, market)) : null),
    [city?.place, local, market?.c, market?.r, known]);
}

/** `layers`: the city's own, whose trips the hover counts; null draws `line` alone. */
function Curve({ row, layers, line }: { row: RowKey; layers: Layers | null; line: number[] }) {
  // set only when the pointer moves into another band of lengths
  const [band, setBand] = useState<ReturnType<typeof bandAt> | null>(null);
  const pointer = (layers: Layers, e: PointerEvent) => {
    const r = (e.currentTarget as SVGElement).getBoundingClientRect();
    const f = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    const b = bandAt(layers.edges, 10 ** (U0 + f * (U1 - U0)));
    if (b.lo !== band?.lo) setBand(b);
  };
  const colour = rowColour(row), peak = Math.max(...line);
  const path = peak > 0 ?line.map((v, k) => `${k ? "L" : "M"}${((k * W) / (N - 1)).toFixed(1)},${(H - 1 - (v / peak) * (H - 2)).toFixed(2)}`).join("") : null;
  const x0 = band && at(band.lo) * W, x1 = band && at(band.hi) * W;
  return <svg class="ds-curve" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
    {ticks().map((k) => <line key={k.m} class={"tg-grid " + k.cls} x1={k.at * W} x2={k.at * W} y1={0} y2={H} />)}
    {path && <>
      <path class="tg-area" style={{ fill: colour }} d={`${path}L${W},${H - 1}L0,${H - 1}Z`} />
      <path class="tg-edge" style={{ stroke: colour }} d={path} />
      {layers && <>
        {band && <rect class="tg-band" x={x0!} y={0} width={Math.max(1, x1! - x0!)} height={H} />}
        <rect class="tg-hover" x={0} y={0} width={W} height={H} {...pointedTip(
          band ? `${bandTitle(band.lo, band.hi)}\n${tipGrid([[tipBullet("", colour) + rowName(row), count(binSums(layers, band.from, band.to)[row])]])}` : undefined,
          (e) => pointer(layers, e), () => setBand(null))} />
      </>}
    </>}
  </svg>;
}

/** A row's trips a day at a glance, on a log scale from 1,000 to the biggest row's. */
function SizeBar({ trips, most, colour }: { trips: number; most: number; colour: string }) {
  const part = Math.log10(Math.max(trips, 1000) / 1000) / Math.log10(Math.max(most, 1001) / 1000);
  // one time of day slot, as tall as both its halves (18px each)
  return <div class="purpose-mirror" aria-hidden="true" style={{ display: "block", flex: "none", width: 7 }}>
    <div class="up" style={{ height: 36, borderBottom: 0 }}><i style={{ background: colour, height: `max(1px, ${100 * part}%)` }} /></div>
  </div>;
}

function Sheet() {
  const city = !worldView.value && viewedZone.value ? cityById(activeCity.value) ?? null : null;
  const figured = noTrips.value ? null : city;
  const layers = useLayers(figured), day = shownDay.value;
  const totals = useMemo(() => layers && rowTotals(layers), [layers]);
  const lines = useMemo(() => layerCurves(layers ?? WORLD, U0, U1, N, BLUR, binRange).y, [layers]);
  const rows = sheetRows(!marketOff());
  const most = totals ? Math.max(...rows.map((row) => totals[row])) : 0;
  return <>
    <div class="ds-row ds-top">
      {/* whose curves are drawn */}
      <b class="ds-city">{layers ? tPlace(city!.id, city!.name) : figured ? t("cityInspector.calculating") : t("topBar.world")}</b>
      <span class="ds-unit muted">{layers && t("demandSheet.unit")}</span>
      <div class="ds-scene">
        <Landscape cls="ds-wide" width={W} scale={0.88} at={at}
          scenes={[["home", 0.47], ["errands", 1.3], ["school", 5], ["work", 19], ["airport", 75], ["far", 360], ["holidays", 1700], ["farAbroad", 7800]]} />
        <Landscape cls="ds-narrow" width={246} scale={0.6} at={at}
          scenes={[["home", 0.62], ["errands", 3.5], ["work", 33], ["far", 360], ["farAbroad", 6000]]} />
      </div>
      <div class="ds-ticks muted">
        {ticks().map((k) => <span key={k.m} class={k.cls} style={{ left: `${100 * k.at}%` }}>{k.m < 1000 ? shortDistance(k.m) : bigDistance(k.m)}</span>)}
      </div>
      <b class="ds-when-head">{t("demandSheet.timeOfDay")}</b>
      <div class="ds-hours purpose-axis">{PERIODS.map((p) => <span key={p.from}>{p.from}</span>)}</div>
    </div>
    {rows.map((row) => {
      const trips = totals?.[row] ?? 0, hours = hourShares(row, day), share = totals && totals.all > 0 ? trips / totals.all : 0;
      const legs = (v: number[]) => v.map((s) => (s * trips) / 2);
      return <div class="ds-row" key={row}>
        <div class="ds-what">
          <SceneTile row={row} colour={rowColour(row)} />
          <div><b>{rowName(row)}</b><div class="muted">{t(LINE[row])}</div></div>
        </div>
        <Curve row={row} layers={layers} line={Array.from(lines[row])} />
        <div class="ds-when">
          <Timing row={trips > 0 ? { outward: legs(hours.outward), returning: legs(hours.returning), total: trips } : hours} colour={rowColour(row)} rail={false} />
        </div>
        <div class="ds-num" style={{ display: "flex", alignItems: "center", gap: 4 }}>
          {totals && <>
            <div><b>{count(trips)}</b>{row !== "holidays" && <div class="muted">{share >= 0.1 ? pctWhole(share) : pct1(share)}</div>}</div>
            <SizeBar trips={trips} most={most} colour={rowColour(row)} />
          </>}
        </div>
      </div>;
    })}
    {!marketOff() && <CountryArcs home={city?.country ?? null} />}
  </>;
}

export function DemandSheet() {
  return <Modal open={demandOpen.value} onClose={() => (demandOpen.value = false)} title={t("demandSheet.title")} head={<DayChoice />} cls="demand-panel"
    onEscape={() => { if (!unpinShown()) demandOpen.value = false; }}>
    <Sheet />
  </Modal>;
}
