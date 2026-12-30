// The Money tab: cash, the ledger, the fare curve and the fleet.

import { FareLimitNote } from "./MoneyText";
import { boatRunRule, busRouteRule, busRunRule, currencySpec, distUnit, perUnitText, fromShown, money, moneyCash, price, priceTyped, runCostHere, runCostLine, runCostRule, toShown, trainKind, upkeepHereLines, upkeepLines } from "../game/format";
import { roundTo } from "../game/currency";
import { borrow, repay, setFareBus, setFareCityScale, setFareFerry, setRailFare, setFareRef, setFareScale, setFareTransfer, stationsById, world } from "../game/world";
import { LOAN_AMOUNTS, LOAN_RATE, LOAN_TERM, loanAllowed, loanBalance, loanPayment, loanProfit, type Loan } from "../game/loan";
import { liveMoney, moneyState, stationCity, stationCountry } from "../game/money";
import { cityById, HOME_CITY, isCity, viewedZone, zoneCountry } from "../game/cities";
import { BRT_FARE, brtFare, BUS_FARE, busFare, FERRY_FARES, ferryFare, RAIL_FARES, railFare, type RailFare, isCustomCurve, passesLimit, scaleNodes, tidyHsr, tidyTransfer, transferFare, type FareNode, type Fares } from "../game/fareCurve";
import { boatOf, boatRunKm, MEDIUM, type Boat } from "../game/boats";
import { boatFleet, FLEETS, fleetMode, fleetStock, type Fleet } from "../game/fleets";
import { inModeOrder } from "../game/modes";
import { vehiclesInUse } from "../game/lineRunning";
import { SPARE_TAN } from "../game/palette";
import { TRANSIT_COLOURS } from "../game/transitModes";
import { shownEstimate } from "../game/fareEstimate";
import { faresIn, roundedDefault } from "../game/fareDefault";
import { tPlace } from "../i18n/places";
import type { StationInput } from "../game/types";
import { defaultScale, FARE_BASELINE, fareScale, runScale, SHOWN_STEP, shownScale, storedScale } from "../game/income";
import { gameStartZone } from "../game/realms";
import { selection } from "../game/ui";
import { scopeZone, viewCentre } from "../game/listScope";
import { regionLedger } from "../game/regionMoney";
import type { DayLedger, MoneyState } from "../workers/protocol";
import { tipBullet } from "./tip";
import { Icon, Row, SegBar, Stepper } from "./widgets";
import { Money } from "./MoneyText";
import { START_CASH } from "../workers/saveFile";
import { advancedFares, FareButtons, FareGraph, FareNodeRows, farePreview } from "./FareGraph";
import { MoneyHistory } from "./MoneyHistory";
import { ScopeToggle } from "./listParts";
import { t, tCountry, tNumber, tSeries } from "../i18n";

/** two decimals, in the language's digits */
const fix2 = (v: number) => tNumber(v, { minimumFractionDigits: 2, maximumFractionDigits: 2 });

const ledgerNet = (d: DayLedger) => d.fares - d.running - (d.upkeep ?? 0) - (d.loan ?? 0) - d.trains - d.build;

/** T-867: the Upkeep row's hover: the rule and the network's track and stations behind it. */
function upkeepTip(m: MoneyState, country: string): string {
  // T-1838: Anita's lines, nothing else; T-3922: and station upgrades' share of their price
  const share = tNumber(m.upkeepUpgradeShare ?? 0, { style: "percent", maximumSignificantDigits: 2 });
  return [upkeepLines(m), t("moneyTab.upgradesUpkeep", { share }), ...upkeepHereLines([country])].join("\n");
}

/** The New trains row's hover once the network has buses or boats (T-1464, T-2194). */
function vehiclesTip(m: MoneyState): string | undefined {
  const bus = fleetHeld(m, "buses"), boat = fleetHeld(m, "mediumBoats");
  return bus && boat ? t("moneyTab.boughtAll") : bus ? t("moneyTab.boughtBuses") : boat ? t("moneyTab.boughtBoats") : undefined;
}

/** T-284: the cash as fares land, to the dollar, as in the top bar. */
function LiveCash() {
  return <Money dollars={liveMoney.value.cash * 1e6} cash full />;
}

/** T-284: one figure of today's column as fares land; the network's or a region's (T-531). */
function TodayCell({ v, zone }: { v: (d: DayLedger) => number; zone: string | null }) {
  const d = regionLedger(zone).today;
  return <td class="num">{d ? <Money dollars={v(d) * 1e6} /> : ""}</td>;
}

/** T-531: how a region's money is counted, in the scope toggle's hover. */
const regionSplit = () => t("moneyTab.regionSplit");

/** T-1690: the country (T-3766: or the city, `of`) of the built station nearest the view's centre, null with none built. */
function nearestBuilt(w: NonNullable<typeof world.value>, of: (st: StationInput) => string | null = stationCountry): string | null {
  const at = viewCentre.value;
  if (!at) return null;
  const [lng, lat] = at, k = Math.cos((lat * Math.PI) / 180);
  let best = Infinity, country: string | null = null;
  for (const st of w.save.stations) {
    if (!st.built) continue;
    const d = ((st.lng - lng + 540) % 360 - 180) ** 2 * k * k + (st.lat - lat) ** 2;
    if (d >= best) continue;
    const c = of(st);
    if (c) { best = d; country = c; }
  }
  return country;
}

/** T-3766: the city whose fares the panel shows with fares by city, as `fareCountry` picks a country. */
export function fareCity(): string {
  const s = selection.value, w = world.value;
  let c: string | null | undefined = null;
  if (s?.kind === "station" && w) {
    const st = stationsById(w).get(s.station);
    c = st && stationCity(st);
  } else if (s?.kind === "city" && isCity(s.city)) c = s.city;
  if (!c && w) c = nearestBuilt(w, stationCity);
  if (!c) {
    const z = viewedZone.value;
    c = z && isCity(z) ? z : null;
  }
  return c ?? HOME_CITY;
}
/** T-3766: where the fare controls look: a city (zone id) with fares by city, else a country. */
export const farePlace = (f: Pick<Fares, "byCity">): string => (f.byCity ? fareCity() : fareCountry());
/** T-3766: a place's shown name, a city's or a country's. */
export const placeName = (f: Pick<Fares, "byCity">, place: string): string => (f.byCity && isCity(place) ? tPlace(place, cityById(place).name) : tCountry(place));
/** T-3766: what the fare controls charge at `place` (`farePlace`'s): its country, its city (null for a country),
 * its fare scale and the curve as charged there (a country's rounded default while untouched, T-1662). */
export function chargedAt(f: Fares, place: string): { country: string | undefined; city: string | null; scale: number; nodes: FareNode[] } {
  const city = f.byCity && isCity(place) ? place : null, country = city ? zoneCountry(city) ?? undefined : place;
  const here = faresIn(f, city), scale = fareScale(country, here.scales);
  return { country, city, scale, nodes: roundedDefault(here, country)?.nodes ?? scaleNodes(f.nodes, scale) };
}

/** T-1277: the country whose fares the panel shows: the selected station's or city's, else the
 * nearest country the player has built in (T-1690), else the zone in view's, else the home city's. */
export function fareCountry(): string {
  const s = selection.value, w = world.value;
  let c: string | null | undefined = null;
  if (s?.kind === "station" && w) {
    const st = stationsById(w).get(s.station);
    c = st && stationCountry(st);
  } else if (s?.kind === "city" && isCity(s.city)) c = cityById(s.city).country;
  if (!c && w) c = nearestBuilt(w);
  if (!c) {
    const z = viewedZone.value;
    c = z && isCity(z) ? cityById(z).country : null;
  }
  return c ?? cityById(HOME_CITY).country ?? FARE_BASELINE;
}


/** T-2679: the reference country, whose fares the panel's multiples are of: the game's (its first
 * built station's, or the player's pick), else the start zone's, else the home city's. */
export function fareRef(f: Fares): string {
  const z = gameStartZone();
  return f.ref ?? (z && isCity(z) ? cityById(z).country : undefined) ?? cityById(HOME_CITY).country ?? FARE_BASELINE;
}

/** T-1277: a place's fare multiple (`chargedAt`'s), as a multiple of the reference country's fares (T-2679; T-3766:
 * with fares by city, of its default fares, since no country's own multiple applies then): its scale, the shown
 * multiple, whether the player set one, the default's multiple, and setting or clearing it. */
export function placeMultiple(f: Fares, place: string) {
  const ref = fareRef(f), at = chargedAt(f, place), country = at.country ?? "";
  const scales = faresIn(f, at.city).scales, refScale = fareScale(ref, faresIn(f, null).scales);
  return {
    ref, refScale, isRef: !at.city && place === ref,
    shown: shownScale(at.scale, refScale),
    own: at.city ? f.cityScales?.[at.city] !== undefined : f.scales?.[place] !== undefined,
    usual: shownScale(defaultScale(country, scales), refScale),
    set: (v: number | null) => {
      const s = v === null ? null : storedScale(v, country, scales, refScale);
      return at.city ? setFareCityScale(at.city, s) : setFareScale(place, s);
    },
  };
}
/** A step of a multiple stepper: to the next 0.05x up or down (a default is an odd multiple like 0.63x). */
export const stepMultiple = (shown: number, d: number): number => (d > 0 ? Math.floor(shown / SHOWN_STEP + 1e-6) + d : Math.ceil(shown / SHOWN_STEP - 1e-6) + d) * SHOWN_STEP;

/** T-1277: the fare scale where the panel looks, as a multiple of the reference country's (T-2679):
 * the reference itself a plain 1.00x; any other a stepper to the next 0.05x up or down, typed on a click, a button
 * that makes it the reference (a country), and one back to its default once the player has set one. */
export function FareScaleRow({ f, place }: { f: Fares; place: string }) {
  const name = placeName(f, place);
  const text = (v: number) => `${fix2(v)}x`;
  const m = placeMultiple(f, place);
  if (m.isRef) {
    return (
      <li>
        <span class="fr-what">{t("moneyTab.countryFares", { name })}</span>
        <span class="fr-ref" data-tip={t("moneyTab.referenceTip", { name })}>{text(1)}</span>
        <span />
      </li>
    );
  }
  const set = (v: number) => void m.set(v);
  return (
    <li>
      <span class="fr-what">{t("moneyTab.countryFares", { name })}</span>
      <Stepper quiet value={text(m.shown)} wide label={t("moneyTab.fareScale")} onStep={(d) => set(stepMultiple(m.shown, d))}
        type={{ text: m.shown.toFixed(2), set, tip: t("moneyTab.countryFaresTip", { name, ref: tCountry(m.ref) }) }} />
      <span class="group">
        {!f.byCity && <button class="btn icon" aria-label={t("moneyTab.makeRef")} data-tip={`${t("moneyTab.makeRef")}\n${t("moneyTab.makeRefSame")}`} onClick={() => void setFareRef(place)}><Icon.anchor /></button>}
        {m.own && <button class="btn icon" aria-label={t("moneyTab.backToDefault")} data-tip={t("moneyTab.backTo", { value: text(m.usual) })} onClick={() => void m.set(null)}><Icon.undo /></button>}
      </span>
    </li>
  );
}

/** T-1626: the fare multiplier on high-speed lines: a stepper by 0.05, typed on a click, and a
 * button back to the default once the player has set another. */
export function RailFareRow({ kind, fares }: { kind: RailFare; fares: Parameters<typeof railFare>[1] }) {
  const mul = railFare(kind, fares), usual = RAIL_FARES[kind], own = mul !== usual;
  const set = (v: number) => void setRailFare(kind, tidyHsr(v));
  const text = (v: number) => `${fix2(v)}x`;
  return (
    <li>
      <span class="fr-what" data-tip={t(kind === "hsr" ? "moneyTab.hsrTip" : "moneyTab.maglevTip")}>{t(kind === "hsr" ? "moneyTab.hsr" : "moneyTab.maglev")}</span>
      <Stepper quiet value={text(mul)} wide label={t(kind === "hsr" ? "moneyTab.hsrFare" : "moneyTab.maglevFare")} onStep={(d) => set(Math.round(mul * 100) / 100 + d * 0.05)}
        type={{ text: mul.toFixed(2), set, tip: t(kind === "hsr" ? "moneyTab.hsrTip" : "moneyTab.maglevTip") }} />
      {own
        ? <button class="btn icon" aria-label={t("moneyTab.backToUsual")} data-tip={t("moneyTab.backTo", { value: text(usual) })} onClick={() => set(usual)}><Icon.undo /></button>
        : <span />}
    </li>
  );
}

/** T-3028: the fare multiplier on bus lines, as the ferry one; T-3915: on BRT lines with `brt`. */
export function BusFareRow({ mul, brt = false }: { mul: number; brt?: boolean }) {
  const set = (v: number) => void setFareBus(tidyHsr(v), brt);
  const text = (v: number) => `${fix2(v)}x`;
  const usual = brt ? BRT_FARE : BUS_FARE;
  const [label, fare, tip] = brt ? [t("busInspector.brt"), t("moneyTab.brtFare"), t("moneyTab.brtFareTip")]
    : [t("moneyTab.busFareRow"), t("moneyTab.busFare"), t("moneyTab.busFareTip")];
  return (
    <li>
      <span class="fr-what" data-tip={tip}>{label}</span>
      <Stepper quiet value={text(mul)} wide label={fare} onStep={(d) => set(Math.round(mul * 100) / 100 + d * 0.05)}
        type={{ text: mul.toFixed(2), set, tip }} />
      {mul !== usual
        ? <button class="btn icon" aria-label={t("moneyTab.backToUsual")} data-tip={t("moneyTab.backTo", { value: text(usual) })} onClick={() => set(usual)}><Icon.undo /></button>
        : <span />}
    </li>
  );
}
/** T-3915: which kinds of line run, for the fare rows: high speed, plain bus, BRT, and the boat sizes Small to
 * Large; each kind's row shows only while one of its lines exists. */
export function fareKindsInUse(w: NonNullable<typeof world.value>) {
  let fast = false, maglev = false, bus = false, brt = false;
  const boats = new Set<Boat>();
  for (const l of w.save.lines) {
    const st = w.lineStats[l.id];
    if (!st) continue;
    if (st.type === "highSpeed") fast = true;
    if (st.type === "maglev") maglev = true;
    if (st.bus?.ferry) boats.add(boatOf(st.bus));
    else if (st.bus) (st.bus.brt ? (brt = true) : (bus = true));
  }
  return { fast, maglev, bus, brt, boats: ([0, 1, 2] as const).filter((b) => boats.has(b)) };
}

/** T-2194: the fare multiplier on ferry lines, as the high-speed one (notes/T-2177.md 3.7); T-3892: one per boat
 * size, each with its own default. */
export function FerryFareRow({ mul, boat = MEDIUM }: { mul: number; boat?: Boat }) {
  const set = (v: number) => void setFareFerry(tidyHsr(v), boat);
  const text = (v: number) => `${fix2(v)}x`;
  const usual = FERRY_FARES[boat];
  const [label, fare, tip] = boat === 0 ? [t("moneyTab.ferrySmall"), t("moneyTab.ferrySmallFare"), t("moneyTab.ferrySmallTip")]
    : boat === 2 ? [t("moneyTab.ferryLarge"), t("moneyTab.ferryLargeFare"), t("moneyTab.ferryLargeTip")]
    : [t("moneyTab.ferry"), t("moneyTab.ferryFare"), t("moneyTab.ferryTip")];
  return (
    <li>
      <span class="fr-what" data-tip={tip}>{label}</span>
      <Stepper quiet value={text(mul)} wide label={fare} onStep={(d) => set(Math.round(mul * 100) / 100 + d * 0.05)}
        type={{ text: mul.toFixed(2), set, tip }} />
      {mul !== usual
        ? <button class="btn icon" aria-label={t("moneyTab.backToUsual")} data-tip={t("moneyTab.backTo", { value: text(usual) })} onClick={() => set(usual)}><Icon.undo /></button>
        : <span />}
    </li>
  );
}
const fleetHeld = (m: MoneyState, f: Fleet): boolean => { const k = fleetStock(m, f); return k.owned > 0 || k.needed > 0; };
/** T-3892: the boat sizes with boats owned or needed, Small to Large. */
const boatSizesHeld = (m: MoneyState): Boat[] => ([0, 1, 2] as const).filter((b) => fleetHeld(m, boatFleet(b)));
const SIZE_NAMES = ["small", "medium", "large"] as const;

/** Medium boats are just "Boats" while they are the only size held. */
const plainBoats = (sizes: readonly Boat[]) => sizes.length === 1 && sizes[0] === MEDIUM;

/** What one of a fleet's vehicles costs to buy and run, in the hover on its name. */
function fleetCostTip(m: MoneyState, f: Fleet): string {
  const price = money(fleetStock(m, f).price * 1e6);
  const boat = (b: Boat) => t("moneyTab.boatTip", { price, rule: boatRunRule({ runCostBoatKm: boatRunKm(m, b) }), port: money(m.portPrice * 1e6) });
  switch (f) {
    case "cableCars": return t("moneyTab.cableCarTip", { price, cost: perUnitText(trainKind(m, "cabin").runCostTrainKm), unit: distUnit() });
    case "cars": return t("moneyTab.carTip", { price, rule: runCostRule(m) });
    case "fastCars": return t("moneyTab.hsCarTip", { price, rule: runCostRule({ runCostTrainKm: m.hsRunCostTrainKm, runCostCarKm: m.hsRunCostCarKm }) });
    case "tramCars": return t("moneyTab.tramCarTip", { price, rule: runCostRule(m) });
    case "monorailCars": return t("moneyTab.monorailCarTip", { price, rule: runCostRule(trainKind(m, "monorail")) });
    case "maglevCars": return t("moneyTab.maglevCarTip", { price, rule: runCostRule(trainKind(m, "maglev")) });
    case "rubberCars": return t("moneyTab.rubberCarTip", { price, rule: runCostRule(trainKind(m, "rubberTyred")) });
    case "buses": return t("moneyTab.busTip", { price, rule: busRunRule(m), route: busRouteRule(m) });
    case "artBuses": return t("moneyTab.artBusTip", { price, rule: busRunRule({ runCostBusKm: m.runCostArtBusKm }) });
    case "smallBoats": return boat(0);
    case "mediumBoats": return boat(1);
    case "largeBoats": return boat(2);
  }
}

const vehicleOrder = inModeOrder(FLEETS, fleetMode);

/** T-7679: a row per kind of vehicle owned: its name, a bar and the count. A bar's length grows with the log of the count, the
 * most owned filling the column; its parts are true shares, since a log split would misstate how many run. */
function VehicleRows({ m }: { m: MoneyState }) {
  const running = vehiclesInUse.value, plain = plainBoats(boatSizesHeld(m));
  const held = vehicleOrder.map((f) => ({ f, ...fleetStock(m, f) })).filter((k) => k.owned > 0);
  if (!held.length) return null;
  const most = Math.log1p(Math.max(...held.map((k) => k.owned)));
  return (
    <>
      <div class="h">{t("moneyTab.vehicles")}</div>
      <ul class="rows vehicles">
        {held.map(({ f, owned, needed }) => {
          const name = t("moneyTab.fleetName", { fleet: plain && f === "mediumBoats" ? "boats" : f });
          // a count typed but not yet applied can run ahead of what the clock says is owned
          const wanted = Math.min(needed, owned), inUse = Math.min(running[f], wanted);
          const colour = TRANSIT_COLOURS[fleetMode(f)];
          const parts = [
            { n: inUse, colour, text: t("moneyTab.vehiclesInUse", { count: tNumber(inUse) }) },
            { n: wanted - inUse, colour: `color-mix(in srgb, ${colour} 30%, var(--bg))`, text: t("moneyTab.vehiclesNotInUse", { count: tNumber(wanted - inUse) }) }, // i18n-ignore (CSS)
            { n: owned - wanted, colour: SPARE_TAN, text: t("moneyTab.vehiclesSpare", { count: tNumber(owned - wanted) }) },
          ];
          const tip = [name, t("moneyTab.vehiclesOwned", { count: tNumber(owned) }), ...parts.map((p) => tipBullet("", p.colour) + p.text)].join("\n");
          return (
            <li key={f}>
              <span class="vh-name" data-tip={fleetCostTip(m, f)}>{name}</span>
              <span class="vh-bar" data-tip={tip}>
                <span style={{ width: `${(100 * Math.log1p(owned)) / most}%` }}>
                  <SegBar kind="fleet-bar" label={tSeries(parts.map((p) => p.text))} parts={parts.map((p) => ({ share: p.n / owned, colour: p.colour }))} />
                </span>
              </span>
              <span class="val" data-tip={tip}>{tNumber(owned)}</span>
            </li>
          );
        })}
      </ul>
    </>
  );
}
/** T-3892: the Running trains row's hover lines for the boats, one per size held (unnamed while Medium is the only one). */
function boatsCostLines(m: MoneyState): string {
  const sizes = boatSizesHeld(m), plain = plainBoats(sizes);
  return sizes.map((b) => {
    const rule = boatRunRule({ runCostBoatKm: boatRunKm(m, b) });
    return "\n" + (plain ? t("moneyTab.boatsCost", { rule }) : t("moneyTab.sizedBoatsCost", { size: SIZE_NAMES[b], rule }));
  }).join("");
}

/** T-3892: the ferry fare rows of the boat sizes in `sizes`, Small to Large. */
export function FerryFareRows({ fares, sizes }: { fares: Fares; sizes: readonly Boat[] }) {
  return <>{sizes.map((b) => <FerryFareRow key={b} boat={b} mul={ferryFare(fares, b)} />)}</>;
}

/** T-1801: the transfer fare as charged where the panel looks (times its scale): a stepper by
 * $0.25, typed on a click, as the base fare. */
export function TransferFareRow({ fare, base, scale }: { fare: number; base: number; scale: number }) {
  const shown = fare * scale, baseShown = base * scale; // T-3689: at most the base fare
  const set = (v: number) => void setFareTransfer(tidyTransfer(Math.min(Math.max(0, v), baseShown) / scale));
  return (
    <li>
      <span class="fr-what">{t("moneyTab.transferFare")}</span>
      {/* T-2798: in the shown currency, stepped from the figure shown, back to US$ for the game */}
      <Stepper quiet value={price(shown)} wide label={t("moneyTab.transferFareLabel")} onStep={(d) => set(fromShown(roundTo(toShown(shown), currencySpec().grain) + d * currencySpec().fareStep))}
        type={{ text: priceTyped(shown), set: (v) => set(fromShown(v)), tip: t("moneyTab.transferTip") }} />
      <span />
    </li>
  );
}

/** T-1300: what the fare being dragged, or one demand has yet to solve, would do to rail trips and
 * fare income a day; nothing otherwise. */
export function FareEffect({ preview, scale }: { preview: FareNode[] | null; scale: number }) {
  const e = shownEstimate(preview && scaleNodes(preview, 1 / scale));
  if (!e) return null;
  const dr = e.riders / e.ridersNow - 1, df = e.fares - e.faresNow;
  const pct = Math.round(100 * dr);
  return (
    <ul class="rows">
      <Row label={t("moneyTab.ridersPerDay")}>
        <span data-tip={t("moneyTab.fareImpact")}>{pct > 0 ? "+" : pct < 0 ? "−" : ""}{tNumber(Math.abs(pct))}%</span>
      </Row>
      <Row label={t("moneyTab.faresPerDay")}>
        <span data-tip={t("moneyTab.fareImpact")}>{df > 0 ? "+" : ""}<Money dollars={df} /></span>
      </Row>
    </ul>
  );
}

export function MoneyTab() {
  const w = world.value;
  const m = moneyState.value;
  if (!w || !m) return null;
  // T-284: the cash and today's column follow fares as they land (`liveMoney`, own components)
  // T-531: the ledger is the viewed region's unless the whole world is chosen, as in the lists
  const zone = scopeZone();
  const todayDay = m.ledger[m.ledger.length - 1]?.day ?? 0;
  const prevAll = m.ledger.find((d) => d.day === todayDay - 1) ?? null;
  const prev = zone === null || !prevAll ? prevAll
    : regionLedger(zone).ledger.find((d) => d.day === todayDay - 1) ?? { day: todayDay - 1, fares: 0, running: 0, trains: 0, build: 0 };
  const cell = (d: DayLedger | null, v: (d: DayLedger) => number) => <td class="num">{d ? <Money dollars={v(d) * 1e6} /> : ""}</td>;
  // T-1277: the curve as charged in the country of the selected station or city, else the one in view
  // (T-3766: the city, with fares by city)
  const place = farePlace(m.fares);
  const { scale, nodes: shown } = chargedAt(m.fares, place);
  const country = fareCountry();
  const f = farePreview.value ?? shown;
  // T-1626, T-2194, T-3028, T-3915: each kind's multiple shown once one of its lines exists
  const kinds = fareKindsInUse(w);
  return (
    <>
      <ul class="rows">
        {m.mode === "sandbox"
          // T-728: a sandbox's cash is not shown; its money since the start is
          ? <Row label={<span data-tip={t("moneyTab.sinceDay1Tip") + "\n" + t("moneyTab.scaleTip")}>{t("moneyTab.sinceDay1")}</span>} bold><Money dollars={(liveMoney.value.cash - START_CASH) * 1e6} /></Row>
          : <Row label={<span data-tip={t("moneyTab.scaleTip")}>{t("moneyTab.cash")}</span>} bold><LiveCash /></Row>}
      </ul>
      <table class="ledger">
        <tr>
          <th><ScopeToggle tip={regionSplit()} /></th>
          <th data-tip={t("moneyTab.scaleTip")}>{t("moneyTab.yesterday")}</th>
          <th data-tip={t("moneyTab.scaleTip")}>{t("moneyTab.today")}</th>
        </tr>
        <tr>
          <td>{t("moneyTab.fares")}</td>
          {cell(prev, (d) => d.fares)}
          <TodayCell zone={zone} v={(d) => d.fares} />
        </tr>
        <tr>
          <td data-tip={runCostLine(m) + (runScale(country) !== 1 ? "\n" + runCostHere(tCountry(country), runScale(country)) : "") + (fleetHeld(m, "buses") ? "\n" + t("moneyTab.busesCost", { rule: busRunRule(m) }) : "") + (fleetHeld(m, "artBuses") ?"\n" + t("moneyTab.artBusesCost", { rule: busRunRule({ runCostBusKm: m.runCostArtBusKm }) }) : "") + boatsCostLines(m)}>{t("moneyTab.runningTrains")}</td>
          {cell(prev, (d) => -d.running)}
          <TodayCell zone={zone} v={(d) => -d.running} />
        </tr>
        <tr>
          <td data-tip={upkeepTip(m, country)}>{t("moneyTab.upkeep")}</td>
          {cell(prev, (d) => -(d.upkeep ?? 0))}
          <TodayCell zone={zone} v={(d) => -(d.upkeep ?? 0)} />
        </tr>
        {zone === null && (m.loan || (prev?.loan ?? 0) > 0) && (
          <tr>
            <td data-tip={t("moneyTab.loanTerm", { days: LOAN_TERM })}>{t("moneyTab.ledgerLoan")}</td>
            {cell(prev, (d) => -(d.loan ?? 0))}
            <TodayCell zone={zone} v={(d) => -(d.loan ?? 0)} />
          </tr>
        )}
        <tr>
          <td data-tip={vehiclesTip(m)}>{t("moneyTab.newTrains")}</td>
          {cell(prev, (d) => -d.trains)}
          <TodayCell zone={zone} v={(d) => -d.trains} />
        </tr>
        <tr>
          <td>{t("moneyTab.construction")}</td>
          {cell(prev, (d) => -d.build)}
          <TodayCell zone={zone} v={(d) => -d.build} />
        </tr>
        <tr class="b">
          <td>{t("moneyTab.net")}</td>
          {cell(prev, ledgerNet)}
          <TodayCell zone={zone} v={ledgerNet} />
        </tr>
      </table>
      <div class="h">{t("moneyTab.fare")}<span class="right fare-head">
        {/* T-3739: the Advanced fares panel, opened on this country */}
        <button class="btn text mini fare-advanced" aria-pressed={advancedFares.value !== null} onClick={() => (advancedFares.value = place)}>{t("moneyTab.advanced")}</button>
        <FareButtons nodes={f} />
      </span></div>
      <FareGraph nodes={shown} scale={scale} />
      <FareNodeRows nodes={f} scale={scale} custom={isCustomCurve(m.fares.nodes) ? t("moneyTab.fareCustom") : undefined}
        last={<>
          {kinds.fast && <RailFareRow kind="hsr" fares={m.fares} />}
          {kinds.maglev && <RailFareRow kind="maglev" fares={m.fares} />}
          {kinds.bus && <BusFareRow mul={busFare(m.fares)} />}
          {kinds.brt && <BusFareRow mul={brtFare(m.fares)} brt />}
          <FerryFareRows fares={m.fares} sizes={kinds.boats} />
          <TransferFareRow fare={transferFare(m.fares)} base={m.fares.nodes[0]?.[1] ?? m.fares.base} scale={scale} />
          <FareScaleRow f={m.fares} place={place} />
          {passesLimit(shown, 1) && <FareLimitNote />}
        </>} />
      <FareEffect preview={farePreview.value} scale={scale} />
      <MoneyHistory zone={zone} />
      <VehicleRows m={m} />
      <ul class="rows">
        <Row label={t("moneyTab.built")}><Money dollars={w.money.builtValue} /></Row>
      </ul>
      {m.mode !== "sandbox" && <LoanRows loan={m.loan} ledger={m.ledger} />}
    </>
  );
}

/** T-1906: why a loan of `amount` US$M is refused, null if it is not. */
function loanRefusal(amount: number, profit: ReturnType<typeof loanProfit>): string | null {
  if (loanAllowed(amount, profit)) return null;
  if (!profit) return t("moneyTab.loanFirst", { amount: money(LOAN_AMOUNTS[0] * 1e6) });
  return t("moneyTab.loanRefused", { payment: money(loanPayment(amount) * 1e6), yesterday: profit.days === 1, days: profit.days, profit: money(profit.perDay * 1e6) });
}

/** T-1661: the loan at the bottom of the tab: three sizes to borrow while none is out, each refused
 * past what profits pay (T-1906); the loan, its payment a day, the days left and Repay while one is (T-2022). */
function LoanRows({ loan, ledger }: { loan: Loan | null; ledger: DayLedger[] }) {
  if (!loan) {
    const profit = loanProfit(ledger, liveMoney.value.today?.day ?? ledger[ledger.length - 1]?.day ?? 0);
    return (
      <>
        <div class="h">{t("moneyTab.loan")}</div>
        <ul class="rows">
          <Row label={t("moneyTab.borrow")}>
            <span class="group">
              {LOAN_AMOUNTS.map((a) => {
                const no = loanRefusal(a, profit);
                return <button class="btn text" disabled={no !== null} data-tip={no ?? t("moneyTab.borrowTip", { amount: money(a * 1e6), payment: money(loanPayment(a) * 1e6), days: LOAN_TERM })} onClick={() => void borrow(a)}>{moneyCash(a * 1e6)}</button>;
              })}
            </span>
          </Row>
        </ul>
      </>
    );
  }
  const left = loanBalance(loan);
  const canPay = liveMoney.value.cash >= left;
  return (
    <>
      <div class="h">{t("moneyTab.loan")}</div>
      <ul class="rows">
        <Row label={t("moneyTab.borrowed")}><Money dollars={loan.amount * 1e6} /></Row>
        <Row label={t("moneyTab.paymentPerDay")}><span data-tip={t("moneyTab.interest", { rate: tNumber(LOAN_RATE * 100) })}><Money dollars={loan.pay * 1e6} /></span></Row>
        <Row label={t("moneyTab.daysLeft")}>{Math.ceil(loan.days)}</Row>
        <Row label={<button class="btn text" disabled={!canPay} data-tip={canPay ? t("moneyTab.repayTip", { amount: money(left * 1e6) }) : t("moneyTab.repayNeeds", { amount: money(left * 1e6) })} onClick={() => void repay()}>{t("moneyTab.repay")}</button>} />
      </ul>
    </>
  );
}
