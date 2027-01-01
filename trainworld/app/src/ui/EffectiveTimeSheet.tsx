// T-8559, T-8619: the Navigation window (effective time), opened from the help panel and the trip panel's "?": what four example trips cost in
// effective minutes by each way of making them, every mode by distance, what a minute and a dollar count as, the
// share of trips by transit with the selected trip on it, and what boarding, transfers and crowding add. The figures are game/effectiveTime.ts's and game/effectiveTable.ts's.

import { signal } from "@preact/signals";
import type { ComponentChildren, JSX } from "preact";
import { useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { COUNTS, RIDING } from "../game/effectiveTable";
import { exampleTrips, farHalf, KINDS, longShare, nearHalf, ratioShare, WAY_FARE, type ExampleTrip, type Half, type Kind, type Part, type PartId, type TripRow, type Way } from "../game/effectiveTime";
import { bigDistance, distUnit, metresFromShown, price, wholeDistance } from "../game/format";
import { fareWeight, LONG_TRIP_MONEY } from "../game/income";
import { LINE_TYPE_BY_ID } from "../game/modes";
import { iconInk, modeColours } from "../game/palette";
import { tripView } from "../game/trip";
import { fix1, modeName, num1, pctWhole } from "../game/tripText";
import { t, tCountry, tNumber, tSeries, type MessageKey } from "../i18n";
import { PLANE_PATH } from "../map/glyphs";
import { shownPeriod } from "../map/tripView";
import { SceneDrawing } from "./demandScenes";
import "./effective-riding.css";
import { Modal } from "./Modal";
import { openModes } from "./ModesSheet";
import { textWidth } from "./textWidth";
import { Icon } from "./widgets";

const effectiveTimeOpen = signal(false);
export const openEffectiveTime = () => { effectiveTimeOpen.value = true; };

export const KIND: Record<Kind, { name: MessageKey; colour: string; ink: string }> = {
  walk: { name: "tripText.modeWalking", colour: "#46975a", ink: "#fff" },
  wait: { name: "effectiveTime.kindWait", colour: "#8d8177", ink: "#fff" },
  move: { name: "effectiveTime.kindMove", colour: "#4a78bd", ink: "#fff" },
  hassle: { name: "effectiveTime.kindHassle", colour: "#a4588f", ink: "#fff" },
  money: { name: "linesTab.colMoney", colour: "#e9b93a", ink: "#4b403a" },
};

/** A part's name in its hover, and the words tried inside the bar, longest first. */
const PART: Record<PartId, { name: MessageKey; words?: MessageKey[] }> = {
  walk: { name: "tripText.modeWalk", words: ["tripText.termWalk"] },
  walkToStop: { name: "effectiveTime.walkToStop", words: ["tripText.termWalk"] },
  walkFromStop: { name: "effectiveTime.walkFromStop", words: ["tripText.termWalk"] },
  walkToStation: { name: "effectiveTime.walkToStation", words: ["tripText.termWalk"] },
  walkFromStation: { name: "effectiveTime.walkFromStation", words: ["tripText.termWalk"] },
  walkBetween: { name: "effectiveTime.walkBetween", words: ["tripText.termWalk"] },
  wait: { name: "effectiveTime.wait", words: ["tripText.termWait"] },
  boarding: { name: "effectiveTime.boarding" },
  disembarking: { name: "effectiveTime.disembarking" },
  changing: { name: "effectiveTime.changing" },
  ride: { name: "effectiveTime.ride", words: ["tripText.termRide"] },
  fare: { name: "tripText.fare", words: ["tripText.termFare"] },
  drive: { name: "tripText.drive", words: ["tripText.termDrive"] },
  space: { name: "effectiveTime.findingSpace", words: ["effectiveTime.barFindingSpace", "effectiveTime.barSpace"] },
  parking: { name: "tripText.parking", words: ["tripText.termParking"] },
  homeParking: { name: "effectiveTime.homeParking", words: ["tripText.termParkingAtHome", "effectiveTime.barHome"] },
  car: { name: "effectiveTime.carOwnership", words: ["tripText.termCar"] },
  fuel: { name: "effectiveTime.fuel", words: ["effectiveTime.barFuel"] },
  toStation: { name: "effectiveTime.toStation" },
  fromStation: { name: "effectiveTime.fromStation" },
  toAirport: { name: "effectiveTime.toAirport", words: ["tripText.termDrive"] },
  flightWait: { name: "effectiveTime.flightWait", words: ["tripText.termWait"] },
  airports: { name: "marketTrip.atAirports", words: ["effectiveTime.barAirports"] },
  flight: { name: "marketTrip.flight", words: ["tripText.termFlight"] },
  fromAirport: { name: "effectiveTime.fromAirport", words: ["tripText.termDrive"] },
};

const TRIP: Record<ExampleTrip["id"], { name: MessageKey; scene: "errands" | "work" | "social" | "far" }> = {
  errand: { name: "effectiveTime.errand", scene: "errands" },
  commute: { name: "effectiveTime.commute", scene: "work" },
  friends: { name: "effectiveTime.friends", scene: "social" },
  weekend: { name: "effectiveTime.weekend", scene: "far" },
};

const CarIcon = () => <svg class="mode" viewBox="0 0 20 20"><path d="M2.25 13.75v-3.25l2-.9 1.7-3.85h8.1l1.7 3.85 2 .9v3.25zM4.25 9.6h11.5" /><circle cx="6" cy="14" r="1.75" class="bg" /><circle cx="14" cy="14" r="1.75" class="bg" /></svg>;
const PlaneIcon = () => <svg class="mode" viewBox="0 0 16 16"><path d={PLANE_PATH} /></svg>;
function wayLook(way: Way): { name: string; colour: string; Glyph: () => JSX.Element } {
  const c = modeColours();
  if (way === "walk") return { name: modeName("walk"), colour: c.walk, Glyph: Icon.walk };
  if (way === "car") return { name: modeName("car"), colour: c.drive, Glyph: CarIcon };
  if (way === "plane") return { name: modeName("plane"), colour: c.other, Glyph: PlaneIcon };
  const l = LINE_TYPE_BY_ID[way];
  return { name: t(l.name), colour: l.colour, Glyph: Icon[l.icon] };
}

/** The way's name on a chart's line, with its fare multiple where that isn't the ordinary one; `narrow`: the multiple on
 * a line of its own. */
function chartName(way: Way, name: string, narrow: boolean): string[] {
  const mul = WAY_FARE[way] ?? 1;
  if (mul === 1) return [name];
  const named = (name: string) => t("effectiveTime.wayFare", { name, fare: tNumber(mul) });
  // every language has the name first, so what is left without it stands alone once its comma is off
  return narrow ? [name, named("").replace(/^[\p{P}\s]+/u, "")] : [named(name)];
}
const NAME_LINE_PX = 14;

const minutes = (n: string) => t("inspector.min", { n });
const wholeMin = (v: number) => minutes(tNumber(Math.round(v)));

/** Whole minutes that add up to the rounded total. */
function wholeParts(v: number[]): number[] {
  const out = v.map(Math.floor), left = Math.round(v.reduce((a, b) => a + b, 0)) - out.reduce((a, b) => a + b, 0);
  v.map((x, i) => [x - out[i], i]).sort((a, b) => b[0] - a[0]).slice(0, left).forEach(([, i]) => out[i]++);
  return out;
}

/** `whole`: the part's minutes as the bar rounds them. */
function partTip(p: Part, whole: number): string {
  const effective = p.min < 10 ? minutes(num1(p.min)) : minutes(tNumber(whole));
  const line = p.usd !== undefined ? t("effectiveTime.valueCountsAs", { value: price(p.usd), effective }) : !p.real ? t("effectiveTime.countsAs", { effective })
    : p.real === p.min ? effective : t("effectiveTime.valueCountsAs", { value: p.real < 10 ? minutes(num1(p.real)) : wholeMin(p.real), effective });
  return `${t(PART[p.id].name)}\n${line}`;
}

function Bar({ parts, width, max }: { parts: Part[]; width: number; max: number }) {
  const n = wholeParts(parts.map((p) => p.min)), px = (width - parts.length) / max;
  return <span class="et-bar">{parts.map((p, i) => {
    const w = p.min * px, k = KIND[p.kind], v = tNumber(n[i]);
    const text = [...(PART[p.id].words ?? []).flatMap((key) => [`${t(key)} ${minutes(v)}`, `${t(key)} ${v}`]), v].find((s) => textWidth(s) + 5 <= w);
    return <i key={i} style={{ width: w + "px", background: k.colour, color: k.ink }} data-tip={partTip(p, n[i])}>{text}</i>;
  })}</span>;
}

function Row({ row, max, width, best, narrow }: { row: TripRow; max: number; width: number; best: boolean; narrow: boolean }) {
  const { name, colour, Glyph } = wayLook(row.way);
  return <div class={"et-row" + (best ? " et-best" : "")}>
    <span class="et-way"><span class="et-icon" style={{ color: iconInk(colour) }}><Glyph /></span>{name}</span>
    <Bar parts={row.parts} width={width} max={max} />
    {!narrow && <span class="et-num muted">{wholeMin(row.real)}</span>}
    <span class="et-num">{wholeMin(row.total)}</span>
    <span class="et-num">{pctWhole(row.share)}</span>
  </div>;
}

/** The desktop columns beside the bars: the trip, then the three figures (style.css `.et-row`). */
const TRIP_PX = 256, FIGURES_PX = 252;

function Trips({ width, narrow }: { width: number; narrow: boolean }) {
  const trips = exampleTrips();
  const name = Math.max(110, ...trips.flatMap((x) => x.rows.map((r) => Math.ceil(textWidth(wayLook(r.way).name, 14, 700)) + 37)));
  const bar = narrow ? width : width - TRIP_PX - name - FIGURES_PX;
  const key = <div class="et-key">{KINDS.map((k) => <span key={k}><i style={{ background: KIND[k].colour }} />{t(KIND[k].name)}</span>)}</div>;
  return <section style={{ "--et-name": name + "px" }}>
    <div class="et-top">
      <b class="et-head">{t("effectiveTime.tripsHead")}</b>
      {key}
      {!narrow && <b>{t("tripText.time")}</b>}
      <b>{t("tripText.effectiveTime")}</b>
      <b>{t(narrow ? "effectiveTime.share" : "effectiveTime.shareOfTrips")}</b>
    </div>
    {trips.map((x) => {
      const max = Math.max(...x.rows.map((r) => r.total)), most = Math.max(...x.rows.map((r) => r.share)), { name, scene } = TRIP[x.id];
      return <div class="et-trip" key={x.id}>
        <div class="et-what">
          <SceneDrawing scene={scene} cls="et-scene" />
          <div><b>{t(name)}</b><div class="muted">{x.km < 10 ? bigDistance(x.km * 1000) : wholeDistance(x.km * 1000)}</div></div>
        </div>
        <div>{x.rows.map((r) => <Row key={r.way} row={r} max={max} width={bar} best={r.share === most} narrow={narrow} />)}</div>
      </div>;
    })}
  </section>;
}

// ---- the plot

/** A half's labelled distances in the shown unit, the first and last its ends; `narrow`: those a phone has room for. */
type Ticks = { v: number; narrow: boolean }[];
const ticks = (all: number[], narrow: number[]): Ticks => all.map((v) => ({ v, narrow: narrow.includes(v) }));
const NEAR = { half: nearHalf, lo: 9, hi: 170, mins: [10, 20, 50, 100], km: ticks([0.5, 1, 2, 5, 10, 25], [0.5, 2, 5, 10, 25]), mi: ticks([0.25, 0.5, 1, 2, 5, 15], [0.25, 1, 5, 15]) };
const FAR = { half: farHalf, lo: 62, hi: 2250, mins: [100, 200, 500, 1000, 2000], km: ticks([50, 100, 200, 500, 1000, 2000], [50, 200, 2000]), mi: ticks([30, 60, 125, 250, 500, 1000], [30, 125, 1000]) };

const pt = (x: number, y: number) => `${x.toFixed(1)} ${y.toFixed(1)}`;

function PlotHalf({ spec, title, width, narrow, note }: { spec: typeof NEAR; title: string; width: number; narrow: boolean; note?: string }) {
  const unit = distUnit(), marks = spec[metresFromShown(1) === 1000 ? "km" : "mi"];
  const from = metresFromShown(marks[0].v) / 1000, to = metresFromShown(marks[marks.length - 1].v) / 1000;
  const { km, cost, share }: Half = useMemo(() => spec.half(from, to), [spec, from, to]);
  const ways = Object.keys(cost) as Way[], looks = Object.fromEntries(ways.map((w) => [w, wayLook(w)])) as Record<Way, ReturnType<typeof wayLook>>;
  const names = Object.fromEntries(ways.map((w) => [w, chartName(w, looks[w].name, narrow)])) as Record<Way, string[]>;
  const minLabels = spec.mins.map(wholeMin), shareLabel = t("effectiveTime.share");
  const x0 = Math.ceil(Math.max(...[...minLabels, shareLabel].map((s) => textWidth(s, 11)))) + 8;
  const x1 = Math.floor(width - 14 - Math.max(...ways.flatMap((w) => names[w]).map((s) => textWidth(s, 12, 700))));
  const y0 = 26, y1 = narrow ? 290 : 366, stripY = y1 + 10, stripH = 32, height = stripY + stripH + 20;
  const sx = (d: number) => x0 + (Math.log(d / from) / Math.log(to / from)) * (x1 - x0), sy = (v: number) => y1 - (Math.log(v / spec.lo) / Math.log(spec.hi / spec.lo)) * (y1 - y0);
  const at = (w: Way, i: number) => { const v = cost[w]![i]; return v !== null && v <= spec.hi ? v : null; };
  const lowest = km.map((_, i) => ways.reduce<Way | null>((a, w) => (at(w, i) !== null && (a === null || at(w, i)! < at(a, i)!) ? w : a), null));
  const line = (w: Way, i0: number, i1: number, thick: number) => {
    const pts: string[] = [];
    for (let i = i0; i <= i1; i++) { const v = at(w, i); if (v !== null) pts.push(pt(sx(km[i]), sy(v))); }
    return <path key={`${w}${i0}${thick}`} class="tg-edge" style={{ stroke: iconInk(looks[w].colour), strokeWidth: thick }} d={"M" + pts.join("L")} />;
  };
  const last = km.length - 1, best: JSX.Element[] = [];
  for (let i = 0; i <= last;) {
    let j = i;
    while (j < last && lowest[j + 1] === lowest[i]) j++;
    // on to the next point, so two modes' stretches meet
    if (lowest[i]) best.push(line(lowest[i]!, i, Math.min(j + 1, last), 3.6));
    i = j + 1;
  }
  const sum = km.map(() => 0);
  const strips = ways.map((w) => {
    const top = km.map((d, i) => pt(sx(d), stripY + stripH * sum[i]));
    const bottom = km.map((d, i) => pt(sx(d), stripY + stripH * (sum[i] += share[w]![i])));
    return <path key={w} fill={looks[w].colour} fill-opacity=".85" d={`M${top.join("L")}L${bottom.reverse().join("L")}z`} />;
  });
  // the names at the lines' ends, those at the right edge pushed apart
  const ends = ways.map((w) => { let i = last; while (i > 0 && at(w, i) === null) i--; const y = sy(at(w, i)!); return { w, x: sx(km[i]), y, text: y, edge: i === last }; });
  const right = ends.filter((e) => e.edge).sort((a, b) => a.y - b.y);
  for (let n = 0; n < 80; n++) for (let i = 1; i < right.length; i++) {
    // `text` is the middle of a name's lines
    const short = 15 + (names[right[i - 1].w].length + names[right[i].w].length - 2) * NAME_LINE_PX / 2 - (right[i].text - right[i - 1].text);
    if (short > 0) { right[i - 1].text -= short / 2; right[i].text += short / 2; }
  }
  return <div class="et-half">
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={title}>
      <rect class="et-ground" x={x0} width={x1 - x0} y={0} height={y1} />
      {spec.mins.map((v, i) => <g key={v}><line class="tg-grid" x1={x0} x2={x1} y1={sy(v)} y2={sy(v)} /><text class="tg-label" x={x0 - 6} y={sy(v) + 4} text-anchor="end">{minLabels[i]}</text></g>)}
      {marks.filter((m) => m.narrow || !narrow).map(({ v }) => { const x = sx(metresFromShown(v) / 1000); return <g key={v}>
        <line class="tg-grid" x1={x} x2={x} y1={y0} y2={y1} /><text class="tg-label" x={x} y={height - 5} text-anchor="middle">{tNumber(v)} {unit}</text></g>; })}
      {ways.map((w) => line(w, 0, last, 1.8))}
      {best}
      {strips}
      {ends.map((e) => <g key={e.w}>
        {e.edge && <path class="tg-edge" style={{ stroke: iconInk(looks[e.w].colour) }} d={`M${e.x + 1} ${e.y}L${e.x + 9} ${e.text}`} />}
        <text class="et-line-name" y={e.edge ? e.text + 4 - (names[e.w].length - 1) * NAME_LINE_PX / 2 : e.y + 10} style={{ fill: iconInk(looks[e.w].colour) }}>
          {names[e.w].map((s, i) => <tspan key={i} x={e.x + (e.edge ? 12 : 7)} dy={i ? NAME_LINE_PX : 0}>{s}</tspan>)}
        </text>
      </g>)}
      <text class="et-line-name" x={x0 + 8} y={16}>{title}</text>
      <text class="tg-label" x={x0 - 6} y={stripY + stripH / 2 + 4} text-anchor="end">{shareLabel}</text>
    </svg>
    {note && <p class="muted" style={{ right: width - x1 + 8 + "px", bottom: height - y1 + 8 + "px", maxWidth: (x1 - x0) * (narrow ? 0.6 : 0.52) + "px" }}>{note}</p>}
  </div>;
}

function Plot({ width, narrow }: { width: number; narrow: boolean }) {
  const w = narrow ? width : Math.floor(width / 2) - 4;
  return <section>
    <div class="et-head et-between">{t("effectiveTime.plotHead")}</div>
    <div class="et-halves">
      <PlotHalf spec={NEAR} title={t("effectiveTime.toCenter")} width={w} narrow={narrow} />
      <PlotHalf spec={FAR} title={t("effectiveTime.betweenCities")} width={w} narrow={narrow} note={t("effectiveTime.farNote", { percent: pctWhole(LONG_TRIP_MONEY) })} />
    </div>
  </section>;
}

// ---- the lists and the share curve

const Dash = ({ colour, width = 2, dash }: { colour: string; width?: number; dash?: string }) =>
  <svg class="et-dash" viewBox="0 0 24 6" aria-hidden="true"><path d="M0 3h24" style={{ stroke: colour, strokeWidth: width, strokeDasharray: dash }} /></svg>;

function List({ title, rows }: { title: string; rows: { name: string; v: number; text: string; kind: Kind }[] }) {
  const max = Math.max(...rows.map((r) => r.v));
  return <div>
    <div class="et-head">{title}</div>
    <div class="et-list">{rows.map((r) => <><span>{r.name}</span><i style={{ width: (100 * r.v) / max + "%", background: KIND[r.kind].colour }} /><span class="et-num">{minutes(r.text)}</span></>)}</div>
  </div>;
}

/** The selected trip's transit effective time over its car's, as the trip panel shows them; null without both options. */
function selectedRatio(): number | null {
  const x = tripView.value?.trip?.periods[shownPeriod.value];
  if (!x || !x.railOffered || x.apart || !(x.railPerceived > 0) || !(x.roadPerceived > 0)) return null;
  return x.railPerceived / x.roadPerceived;
}

const Q_MAX = 2.5, CURVE_H = 172, DASHED = "5 4";
function ShareCurve({ width }: { width: number }) {
  const x0 = 38, x1 = width - 4, y0 = 6, y1 = 128;
  const sx = (q: number) => x0 + (q / Q_MAX) * (x1 - x0), sy = (v: number) => y1 - v * (y1 - y0);
  const path = (f: (q: number) => number) => "M" + Array.from({ length: 126 }, (_, i) => (i * Q_MAX) / 125).map((q) => pt(sx(q), sy(f(q)))).join("L");
  const town = iconInk(LINE_TYPE_BY_ID.train.colour), far = iconInk(LINE_TYPE_BY_ID.hsr.colour), near = path(ratioShare);
  // a ratio past the axis keeps its own height at the right edge
  const ratio = selectedRatio(), q = ratio === null ? null : Math.min(ratio, Q_MAX), share = ratio === null ? 0 : ratioShare(ratio);
  return <div>
    <div class="et-head et-between">{t("effectiveTime.curveHead")}<span class="et-legend"><Dash colour={town} />{t("effectiveTime.inTown")}<Dash colour={far} dash={DASHED} />{t("effectiveTime.betweenCities")}</span></div>
    <svg class="et-curve" width={width} height={CURVE_H} viewBox={`0 0 ${width} ${CURVE_H}`} role="img" aria-label={t("effectiveTime.curveHead")}>
      {[0, 0.5, 1].map((v) => <g key={v}><line class="tg-grid" x1={x0} x2={x1} y1={sy(v)} y2={sy(v)} /><text class="tg-label" x={x0 - 5} y={sy(v) + 4} text-anchor="end">{pctWhole(v)}</text></g>)}
      <path style={{ fill: town }} fill-opacity=".16" d={`${near}L${sx(Q_MAX)} ${y1}L${x0} ${y1}z`} />
      <path class="tg-edge" style={{ stroke: town, strokeWidth: 2 }} d={near} />
      <path class="tg-edge" style={{ stroke: far, strokeWidth: 2, strokeDasharray: DASHED }} d={path(longShare)} />
      <line class="tg-grid" x1={sx(1)} x2={sx(1)} y1={y0} y2={y1} />
      {[0.5, 1, 1.5, 2].map((v) => <text key={v} class="tg-label" x={sx(v)} y={y1 + 14} text-anchor="middle">{v === 1 ? t("tripInspector.same") : tNumber(v) + "x"}</text>)}
      {q !== null && <g>
        <line class="et-guide" x1={sx(q)} x2={sx(q)} y1={sy(share)} y2={y1} />
        <circle class="et-dot" cx={sx(q)} cy={sy(share)} r="4" />
        <text x={sx(q) + (q > 1.8 ? -6 : 6)} y={y1 - 12} text-anchor={q > 1.8 ? "end" : "start"}>{t("effectiveTime.thisTrip")}</text>
      </g>}
      <text class="tg-label" x={(x0 + x1) / 2} y={CURVE_H - 10} text-anchor="middle">{t("effectiveTime.curveAxis")}</text>
    </svg>
  </div>;
}

const DOLLAR_COUNTRIES = ["US", "JP", "CN", "IN"];

function Lists({ width, narrow }: { width: number; narrow: boolean }) {
  const minute = (name: MessageKey, v: number, kind: Kind = "move") => ({ name: t(name), v, kind, text: tNumber(v, { maximumFractionDigits: 2 }) });
  return <section class="et-lists">
    <List title={t("effectiveTime.minuteHead")} rows={[
      minute("effectiveTime.kindWait", 1, "wait"), minute("tripText.modeWalking", COUNTS.walk, "walk"), minute("effectiveTime.riding", 1),
      minute("effectiveTime.ridingBus", COUNTS.bus), minute("effectiveTime.driving", COUNTS.drive),
      minute("effectiveTime.drivingFar", 1),
    ]} />
    <List title={t("effectiveTime.dollarHead")} rows={DOLLAR_COUNTRIES.map((c) => { const v = fareWeight(c); return { name: tCountry(c), v, kind: "money", text: v < 10 ? fix1(v) : tNumber(Math.round(v)) }; })} />
    <ShareCurve width={narrow ? width : width - 2 * (260 + 52)} />
  </section>;
}

// ---- boarding, transfers and crowding

type Mode = "train" | "metro" | "tram" | "bus" | "ferry" | "cable";
const modeInk = (m: Mode) => iconInk(LINE_TYPE_BY_ID[m].colour), lineName = (m: Mode) => t(LINE_TYPE_BY_ID[m].name);
const modeIcons = (...modes: Mode[]) => modes.map((m) => { const Glyph = Icon[LINE_TYPE_BY_ID[m].icon]; return <span key={m} class="et-icon" style={{ color: modeInk(m) }}><Glyph /></span>; });
const plainIcon = (Glyph: () => JSX.Element) => [<span key="icon" class="et-icon"><Glyph /></span>];

/** What a row adds: its minutes in parts, each with the word for it in the bar. */
type Extra = { icons: JSX.Element[]; name: string; parts: { word?: MessageKey; min: number }[] };
const sumMin = (x: Extra) => x.parts.reduce((a, p) => a + p.min, 0);

function extras(): { perTrip: Extra[]; perTransfer: Extra[] } {
  const ends = (board: number, disembark: number): Extra["parts"] => [{ word: "effectiveTime.barBoard", min: board }, { word: "effectiveTime.barDisembark", min: disembark }];
  return {
    perTrip: [
      { icons: modeIcons("train", "metro", "tram"), name: t("effectiveTime.boardStation"), parts: ends(COUNTS.boarding, COUNTS.disembarking) },
      { icons: modeIcons("cable"), name: lineName("cable"), parts: ends(COUNTS.cableBoarding, COUNTS.cableDisembarking) },
      { icons: modeIcons("bus", "tram", "ferry"), name: t("effectiveTime.boardStop"), parts: ends(COUNTS.stopBoarding, COUNTS.stopDisembarking) },
    ],
    perTransfer: [
      { icons: plainIcon(Icon.station), name: t("effectiveTime.transferStation"), parts: [{ min: COUNTS.changing }] },
      { icons: plainIcon(Icon.building), name: t("effectiveTime.transferBuilding"), parts: [{ min: COUNTS.changingInBuilding }] },
      { icons: plainIcon(Icon.islandPlatform), name: t("effectiveTime.transferIsland"), parts: [{ min: COUNTS.changingAcrossIsland }] },
    ],
  };
}

/** `px`: a minute's width. The parts of one bar all take the same form, the longest that fits each. */
function ExtraRow({ row, px }: { row: Extra; px: number }) {
  const shown = row.parts.filter((p) => p.min > 0), { colour, ink } = KIND.hassle;
  const forms = [(p: Extra["parts"][0]) => p.word && `${t(p.word)} ${minutes(tNumber(p.min))}`, (p: Extra["parts"][0]) => p.word && `${t(p.word)} ${tNumber(p.min)}`];
  const form = forms.find((f) => shown.every((p) => { const s = f(p); return s && textWidth(s) + 5 <= p.min * px; })) ?? ((p: Extra["parts"][0]) => tNumber(p.min));
  return <div class="et-extra">
    <span class="et-way">{row.icons}<span>{row.name}</span></span>
    <span class="et-bar">{shown.map((p, i) => <i key={i} style={{ width: p.min * px - 2 + "px", background: colour, color: ink }}>{form(p)}</i>)}</span>
    <span class="et-num">{wholeMin(sumMin(row))}</span>
  </div>;
}

/** The load at which a curve of `RIDING` reaches `v`. */
function loadAt(curve: readonly number[], v: number): number {
  const i = Math.max(1, curve.findIndex((x) => x >= v));
  return (i - (curve[i] - v) / (curve[i] - curve[i - 1])) * RIDING.step;
}

const CROWD_H = 230, GRID_MIN = [1, 5, 10], TRAIN_NAMES: Mode[] = ["train", "metro", "tram", "ferry"];
/** Where the curves' names stand, as shares of the chart: the heights of the trains' and the bus's, and where the bus's starts. */
const NAME_AT = { train: 0.71, bus: 0.36, busStart: 0.89 };

function CrowdCurve({ width }: { width: number }) {
  const top = Math.max(...RIDING.train, ...RIDING.bus, ...RIDING.cable) * 1.06, min1 = (v: number) => minutes(num1(v));
  const grid = GRID_MIN.filter((v) => v < top).map((v) => ({ v, label: wholeMin(v) })), bold = (s: string) => textWidth(s, 12, 700);
  const last = (curve: readonly number[]) => curve[curve.length - 1], rated = RIDING.train[Math.round(1 / RIDING.step)];
  const x0 = Math.ceil(Math.max(...grid.map((g) => textWidth(g.label, 11)))) + 8, x1 = width - Math.ceil(Math.max(bold(min1(last(RIDING.train))), bold(min1(last(RIDING.bus))))) - 10;
  const y0 = 4, y1 = CROWD_H - 48, sx = (q: number) => x0 + (q / RIDING.max) * (x1 - x0), sy = (v: number) => y1 - (v / top) * (y1 - y0);
  const curve = (m: "train" | "bus" | "cable") => <path class="tg-edge" style={{ stroke: modeInk(m), strokeWidth: 2 }} d={"M" + RIDING[m].map((v, i) => pt(sx(i * RIDING.step), sy(v))).join("L")} />;
  const label = (m: Mode, text: string, x: number, y: number, anchor: "start" | "end" = "start") => <text class="et-line-name" x={x} y={y} text-anchor={anchor} style={{ fill: modeInk(m) }}>{text}</text>;
  const dot = (m: Mode, q: number, v: number) => <circle cx={sx(q)} cy={sy(v)} r="3" style={{ fill: modeInk(m) }} />;
  /** Where `curve` passes the height `y`, px. */
  const xAt = (curve: readonly number[], y: number) => sx(loadAt(curve, ((y1 - y) / (y1 - y0)) * top));

  // two lines where the one is wider than the room left of the curve, both ending where the lower one clears it
  const names = TRAIN_NAMES.map(lineName), whole = tSeries(names), tail = tSeries(names.slice(2)), nameY = sy(NAME_AT.train * top);
  const split = bold(whole) > xAt(RIDING.train, nameY) - 7 - x0, lines = split ? [whole.slice(0, -tail.length).trim(), tail] : [whole];
  const nameX = xAt(RIDING.train, nameY + (lines.length - 1) * 14) - 7;
  // a long name moves left from the edge, then down until the curve is clear of its top
  const inside = (x: number, name: string) => Math.min(x, x1 - 4 - bold(name)), busX = inside(sx(NAME_AT.busStart * RIDING.max), lineName("bus"));
  let busY = sy(NAME_AT.bus * top);
  while (busY < sy(RIDING.bus[0]) - 4 && xAt(RIDING.bus, busY - 10) + 6 > busX) busY++;

  return <div>
    <div class="et-head">{t("effectiveTime.ridingHead")}</div>
    <div class="et-half"><svg width={width} height={CROWD_H} viewBox={`0 0 ${width} ${CROWD_H}`} role="img" aria-label={t("effectiveTime.ridingHead")}>
      <rect class="et-ground" x={x0} width={x1 - x0} y={y0} height={y1 - y0} />
      {grid.map(({ v, label }) => <g key={v}><line class="tg-grid" x1={x0} x2={x1} y1={sy(v)} y2={sy(v)} /><text class="tg-label" x={x0 - 6} y={sy(v) + 4} text-anchor="end">{label}</text></g>)}
      {[0.5, 1].map((q) => <line key={q} class="tg-grid" x1={sx(q)} x2={sx(q)} y1={y0} y2={y1} />)}
      {[0, 0.5, 1, RIDING.max].map((q) => <text key={q} class="tg-label" x={sx(q)} y={y1 + 14} text-anchor="middle">{pctWhole(q)}</text>)}
      <text class="tg-label" x={sx(1)} y={y1 + 28} text-anchor="middle">{t("effectiveTime.rated")}</text>
      <text class="tg-label" x={sx(RIDING.max)} y={y1 + 28} text-anchor="middle">{t("modesSheet.crush")}</text>
      <text class="tg-label" x={(x0 + x1) / 2} y={y1 + 44} text-anchor="middle">{t("effectiveTime.howFull")}</text>
      {curve("bus")}{curve("train")}{curve("cable")}
      {dot("train", 1, rated)}{label("train", min1(rated), sx(1) - 7, sy(rated) - 4, "end")}
      {(["train", "bus"] as const).map((m) => <g key={m}>{dot(m, RIDING.max, last(RIDING[m]))}{label(m, min1(last(RIDING[m])), x1 + 8, sy(last(RIDING[m])) + 4)}</g>)}
      {dot("cable", 1, last(RIDING.cable))}{label("cable", lineName("cable"), inside(sx(1) + 6, lineName("cable")), sy(last(RIDING.cable)) + 13)}
      {lines.map((s, i) => <g key={i}>{label("train", s, nameX, nameY + i * 14, "end")}</g>)}
      {label("bus", lineName("bus"), busX, busY)}
    </svg></div>
    <p class="muted et-after">{t("effectiveTime.noRoom")}</p>
  </div>;
}

const RIDING_GAP = 52, CROWD_MIN_PX = 400;
function Riding({ width, narrow }: { width: number; narrow: boolean }) {
  const { perTrip, perTransfer } = extras(), all = [...perTrip, ...perTransfer], most = Math.max(...all.map(sumMin));
  const name = Math.ceil(Math.max(...all.map((x) => x.icons.length * 27 + textWidth(x.name, 14)))) + 12;
  const figure = Math.ceil(Math.max(46, ...all.map((x) => textWidth(wholeMin(sumMin(x)), 14))));
  const left = (px: number) => name + most * px + figure, room = (px: number) => width - left(px) - RIDING_GAP;
  const beside = narrow ? undefined : [47, 40].find((px) => room(px) >= CROWD_MIN_PX), px = beside ?? width / most;
  const rows = (list: Extra[]) => list.map((x) => <ExtraRow key={x.name} row={x} px={px} />);
  return <section class={"et-riding" + (beside ? "" : " et-stacked")} style={{ "--et-left": left(px) + "px", "--et-bars": most * px + "px", "--et-figure": figure + "px" }}>
    <div>
      <div class="et-head">{t("effectiveTime.boardHead")}</div>
      <div class="et-group muted">{t("effectiveTime.oncePerTrip")}</div>
      {rows(perTrip)}
      <div class="et-group muted">{t("effectiveTime.eachTransfer")}</div>
      {rows(perTransfer)}
    </div>
    <CrowdCurve width={beside ? room(px) : width} />
  </section>;
}

/** Under this the trips' columns and the plot's halves stack. */
const NARROW_PX = 860;

function Measured({ children }: { children: (width: number) => ComponentChildren }) {
  const ref = useRef<HTMLDivElement>(null), [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current!, read = () => setWidth(el.clientWidth);
    read();
    const seen = new ResizeObserver(read);
    seen.observe(el);
    return () => seen.disconnect();
  }, []);
  return <div ref={ref} class={width < NARROW_PX ? "et-narrow" : undefined}>{width > 0 && children(width)}</div>;
}

export function EffectiveTimeSheet() {
  const close = () => { effectiveTimeOpen.value = false; };
  return <Modal open={effectiveTimeOpen.value} onClose={close} title={t("helpTopic.timeTitle")} cls="effective-panel">
    <p class="et-intro">{t("helpTopic.timeIntro")}</p>
    <Measured>{(width) => <>
      <Trips width={width} narrow={width < NARROW_PX} />
      <Plot width={width} narrow={width < NARROW_PX} />
      <Lists width={width} narrow={width < NARROW_PX} />
      <Riding width={width} narrow={width < NARROW_PX} />
    </>}</Measured>
    <button class="btn text" onClick={() => { close(); openModes(); }}><Icon.train />{t("buildTab.modesHead")}</button>
  </Modal>;
}
