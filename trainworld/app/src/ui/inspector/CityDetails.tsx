// The city view's own rows (T-1438), around what a bubble click shows (CityInspector.tsx): the train
// share, points, profit a day and goals reached, then for a city with stops its boardings by
// purpose and its busiest lines and stations, each a click away from its own view. Lines and
// stations count boardings at the city's stops in the past 24 hours, as the Stations tab does.
// The country and all cities views share the rows and lists here, so the three count lines alike.

import { type City, type CityId } from "../../game/cities";
import { t as tr, tSpaced } from "../../i18n";
import { complexTitle } from "../../game/complexLead";
import { complexes } from "../../game/complexView";
import { membersOf } from "../../game/complexes";
import { cityDemandViews, demandView, ridesOf } from "../../game/demand";
import { count, exact, money, moneyNegative } from "../../game/format";
import { stationZone } from "../../game/listScope";
import { moneyState } from "../../game/money";
import { GOAL_SHARES, goalsReached, pointsShown, pointsText, STAR_SHARE } from "../../game/points";
import { splitTable, splitTip } from "../../game/splitTip";
import { zoneTransit } from "../../game/transitModes";
import { lengthsOf } from "../../game/zoneLengths";
import { lineBoardingsAt, stationsToday, today, useToday } from "../../game/today";
import { selection, shownDay, shownDayOn, shownDayPhrase } from "../../game/ui";
import { builtCities } from "../../game/worldTotals";
import { AVERAGE_DAY } from "../../game/days";
import { linesAtMap, stopsById, world } from "../../game/world";
import type { LineInput, StationInput, WorldView } from "../../game/types";
import { figures, moneyTip, net, pointsTip, type placesTotals } from "../Cities";
import { goalTip } from "../GoalTicks";
import { BoardingsHeader, Chip, Icon } from "../widgets";
import { PurposeSplit, purposeSplit, type SplitScope } from "./PurposeSplit";
import { pct1, pctWhole } from "../../game/tripText";

/** How many lines and stations the city view lists. */
const TOP = 5;

/** The lines of these places: each with a built stop there, a street bus stop's included, with the ids of those stops
 * (both runs on an exact-stops line). */
function cityScope(ids: ReadonlySet<CityId>, w: WorldView): { line: LineInput; stations: string[] }[] {
  const byLine = new Map<LineInput, string[]>(), atMap = linesAtMap(w);
  for (const s of stopsById(w).values()) {
    if (!s.built || !ids.has(stationZone(s)!)) continue;
    for (const l of atMap.get(s.id) ?? []) (byLine.get(l) ?? byLine.set(l, []).get(l)!).push(s.id);
  }
  return [...byLine].map(([line, st]) => ({ line, stations: st }));
}

export function CityFigures({ city, built }: { city: City; built: boolean }) {
  const v = cityDemandViews.value.get(city.id);
  const day = shownDay.value === AVERAGE_DAY ? "" : tSpaced(shownDayOn.value);
  const rides = v ? ridesOf(v) : null;
  const m = moneyState.value;
  const f = built && m ? figures(city.id, m) : null;
  const at = goalsReached(city.id);
  const reached = GOAL_SHARES.map((g, k) => ({ g, t: at[k] })).filter((x) => x.t !== undefined);
  // T-1892: the same counts as the Cities tab's hover and Trips column, and the lines that stop here
  const w = world.value;
  const stations = builtCities().get(city.id) ?? 0;
  const lines = w ? cityScope(new Set([city.id]), w).length : 0;
  return (
    <>
    <ul class="rows">
      <li>
        <span class="grow">{tr("cityDetails.trainShare")}</span>
        <span class="val" data-tip={splitTable(tr("cityDetails.where", { city: city.name, day }), v?.split ?? null, rides, lengthsOf(city.id), "", zoneTransit(v, city.id))}>{v ? pct1(v.split.train / 100) : "–"}</span>
      </li>
      {built && (
        <>
          <li>
            <span class="grow">{tr("cityDetails.stations")}</span>
            <span class="val">{exact(stations)}</span>
          </li>
          <li>
            <span class="grow">{tr("cityDetails.lines")}</span>
            <span class="val">{exact(lines)}</span>
          </li>
          <li>
            <span class="grow">{tr("cityDetails.trainTrips")}</span>
            <span class="val" data-tip={v ? tr("cityDetails.tripsTip", { count: exact(v.railTripsPerDay), phrase: shownDayPhrase.value, city: city.name }) : undefined}>{v ? tr("inspector.perDay", { value: count(v.railTripsPerDay) }) : "–"}</span>
          </li>
          <li>
            <span class="grow">{tr("cityDetails.points")}</span>
            <span class="val" data-tip={pointsTip(city.id, city.name)}>{pointsText(pointsShown.value?.get(city.id) ?? 0)}</span>
          </li>
          <li>
            <span class="grow">{tr("cityDetails.profit")}</span>
            <span class={"val" + (f && moneyNegative(net(f.d) * 1e6) ? " money-neg" : "")} data-tip={f ? moneyTip(city.name, f) : undefined}>{f ? tr("inspector.perDay", { value: money(net(f.d) * 1e6) }) : "–"}</span>
          </li>
          <li>
            <span class="grow">{tr("cityDetails.goalsReached")}</span>
            <span class="val goals-reached">
              {reached.length ? reached.map(({ g, t }) => (
                <span class="goal-mark" data-tip={goalTip(city, g, t)}>{g === STAR_SHARE && <Icon.star />}{pctWhole(g / 100)}</span>
              )) : tr("cityDetails.none")}
            </span>
          </li>
        </>
      )}
    </ul>
    </>
  );
}

export const CityNetwork = ({ city }: { city: City }) => <PlacesNetwork ids={new Set([city.id])} name={city.name} />;

/** T-2395, T-4631: the rows of the all cities and country views: the sums over `ids`, `name` naming them in the profit hover. */
export function PlacesFigures({ ids, totals, name }: { ids: ReadonlySet<CityId>; totals: ReturnType<typeof placesTotals>; name: string }) {
  const w = world.value;
  if (!w) return null;
  const split = totals.modes?.split ?? null, f = totals.money;
  return (
    <ul class="rows">
      <li>
        <span class="grow">{tr("cityDetails.trainShare")}</span>
        <span class="val" data-tip={splitTip(totals.where, split, totals.modes?.rides ?? null, "", totals.transit)}>{split ? pct1(split.train / 100) : "–"}</span>
      </li>
      <li>
        <span class="grow">{tr("cityDetails.cities")}</span>
        <span class="val">{exact(totals.cities)}</span>
      </li>
      <li>
        <span class="grow">{tr("cityDetails.stations")}</span>
        <span class="val">{exact(totals.stations)}</span>
      </li>
      <li>
        <span class="grow">{tr("cityDetails.lines")}</span>
        <span class="val">{exact(cityScope(ids, w).length)}</span>
      </li>
      <li>
        <span class="grow">{tr("cityDetails.trainTrips")}</span>
        <span class="val" data-tip={totals.modes ? tr("cities.tripsTip", { count: exact(totals.modes.rides.train), where: totals.where.trim() }) : undefined}>{totals.modes ? tr("inspector.perDay", { value: count(totals.modes.rides.train) }) : "–"}</span>
      </li>
      <li>
        <span class="grow">{tr("cityDetails.points")}</span>
        <span class="val" data-tip={totals.pointsTip}>{pointsText(totals.pointsPast)}</span>
      </li>
      <li>
        <span class="grow">{tr("cityDetails.profit")}</span>
        <span class={"val" + (f && moneyNegative(net(f.d) * 1e6) ? " money-neg" : "")} data-tip={f ? moneyTip(name, f) : undefined}>{f ? tr("inspector.perDay", { value: money(net(f.d) * 1e6) }) : "–"}</span>
      </li>
    </ul>
  );
}

/** T-4631: a city's, or a country's, boardings by purpose and its top lines and stations. T-4646: `headed` false (the
 * country view) leaves the purpose bar without its heading, and says so while the trips behind it are still being calculated. */
export function PlacesNetwork({ ids, name, headed = true }: { ids: ReadonlySet<CityId>; name: string; headed?: boolean }) {
  useToday();
  const w = world.value;
  if (!w) return null;
  const byId = stopsById(w);
  const scope = cityScope(ids, w);
  if (!scope.length) return null;
  const t = today.value, known = t.size > 0;
  const lineRows = scope
    .map(({ line, stations }) => ({ line, n: stations.reduce((s, id) => s + lineBoardingsAt(t.get(line.id), id), 0) }))
    .sort((a, b) => b.n - a.n)
    .slice(0, TOP);
  const cx = complexes.value, by = stationsToday.value, atMap = linesAtMap(w);
  const seen = new Set<string>();
  const stationRows: { lead: StationInput; n: number }[] = [];
  for (const s of w.save.stations) {
    if (!s.built || seen.has(s.id) || !ids.has(stationZone(s)!)) continue;
    const members = membersOf(cx, s.id);
    let lead = s, n = 0;
    for (const id of members) {
      seen.add(id);
      const m = byId.get(id);
      if (m && (atMap.get(id)?.length ?? 0) > (atMap.get(lead.id)?.length ?? 0)) lead = m;
      n += by.get(id) ?? 0;
    }
    stationRows.push({ lead, n });
  }
  stationRows.sort((a, b) => b.n - a.n);
  const purposeScope: SplitScope = [{ stations: [...new Set(scope.flatMap((x) => x.stations))] }];
  const purposes = purposeSplit(demandView.value, purposeScope);
  return (
    <>
      {purposes && purposes.parts.some((p) => p.n > 0) && (
        <>
          {headed && <div class="h">{tr("cityDetails.byPurpose")}</div>}
          <ul class="rows">
            <PurposeSplit scope={purposeScope} unit={tr("cityDetails.boardingsIn", { city: name })} />
          </ul>
        </>
      )}
      {!headed && !purposes && <p class="muted">{tr("cityInspector.calculating")}</p>}
      <div class="h">{tr("cityDetails.topLines")}<BoardingsHeader /></div>
      <ul class="rows pick">
        {lineRows.map(({ line, n }) => (
          <li onClick={() => (selection.value = { kind: "line", line: line.id })}>
            <Chip line={line} />
            <span class="grow">{line.name}</span>
            <span class="val" data-tip={known ? tr("cityDetails.lineBoardings", { count: count(n), line: line.name, city: name }) : undefined}>{known ? count(n) : ""}</span>
          </li>
        ))}
      </ul>
      {stationRows.length > 0 && (
        <>
          <div class="h">{tr("cityDetails.topStations")}<BoardingsHeader /></div>
          <ul class="rows pick">
            {stationRows.slice(0, TOP).map(({ lead, n }) => (
              <li onClick={() => (selection.value = { kind: "station", station: lead.id })}>
                <span class="grow">{complexTitle(lead)}</span>
                <span class="val" data-tip={known ? tr("cityDetails.stationBoardings", { count: count(n), station: complexTitle(lead) }) : undefined}>{known ? count(n) : ""}</span>
              </li>
            ))}
          </ul>
        </>
      )}
    </>
  );
}
