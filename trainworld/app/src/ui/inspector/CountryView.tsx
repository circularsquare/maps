// T-4631: the country view, opened from the Cities tab's countries list: the city view's figures added up
// over the country's built cities (the all cities view's way), then its boardings by purpose and its top
// lines and stations. Trips within, trips to other places, trip lengths, destinations and goals are left out
// (notes/T-4617-design.md section 7).

import { countryLabel, placesTotals } from "../Cities";
import { moneyTip, net, whereIn } from "../Cities";
import { exact, count, money, moneyNegative } from "../../game/format";
import { t as tr } from "../../i18n";
import { pointsText } from "../../game/points";
import { splitTip } from "../../game/splitTip";
import { stationZone } from "../../game/listScope";
import { builtCities, builtCountries } from "../../game/worldTotals";
import { listedLines, stopsById, world } from "../../game/world";
import { locateCountry } from "../locate";
import { Icon } from "../widgets";
import { PlacesNetwork } from "./CityDetails";
import { pct1 } from "./tripText";

export function CountryView({ cc }: { cc: string }) {
  const w = world.value;
  if (!w) return null;
  const name = countryLabel(cc);
  const built = builtCities(), ids = builtCountries().get(cc) ?? [];
  const set = new Set(ids), byId = stopsById(w);
  const t = placesTotals(ids, built, whereIn(name), (points) => tr("cities.pointsPast", { points, city: name }));
  const split = t.modes?.split ?? null, f = t.money;
  const lines = listedLines(w).filter((l) => l.stops.some((s) => { const st = byId.get(s); return !!st && st.built && set.has(stationZone(st)!); })).length;
  return (
    <>
      <div class="title">
        <span class="name">{name}</span>
        {ids.length > 0 && <button class="btn icon" data-tip={tr("cityInspector.goTo", { city: name })} aria-label={tr("cityInspector.goTo", { city: name })} onClick={() => locateCountry(ids)}>
          <Icon.locate />
        </button>}
      </div>
      {ids.length > 0 && (
        <>
          <ul class="rows">
            <li>
              <span class="grow">{tr("cityDetails.trainShare")}</span>
              <span class="val" data-tip={splitTip(t.where, split, t.modes?.rides ?? null, "", t.transit)}>{split ? pct1(split.train / 100) : "–"}</span>
            </li>
            <li><span class="grow">{tr("cityDetails.cities")}</span><span class="val">{exact(t.cities)}</span></li>
            <li><span class="grow">{tr("cityDetails.stations")}</span><span class="val">{exact(t.stations)}</span></li>
            <li><span class="grow">{tr("cityDetails.lines")}</span><span class="val">{exact(lines)}</span></li>
            <li>
              <span class="grow">{tr("cityDetails.trainTrips")}</span>
              <span class="val" data-tip={t.modes ? tr("cities.tripsTip", { count: exact(t.modes.rides.train), where: t.where.trim() }) : undefined}>{t.modes ? tr("inspector.perDay", { value: count(t.modes.rides.train) }) : "–"}</span>
            </li>
            <li>
              <span class="grow">{tr("cityDetails.points")}</span>
              <span class="val" data-tip={t.pointsTip}>{pointsText(t.pointsPast)}</span>
            </li>
            <li>
              <span class="grow">{tr("cityDetails.profit")}</span>
              <span class={"val" + (f && moneyNegative(net(f.d) * 1e6) ? " money-neg" : "")} data-tip={f ? moneyTip(name, f) : undefined}>{f ? tr("inspector.perDay", { value: money(net(f.d) * 1e6) }) : "–"}</span>
            </li>
          </ul>
          <PlacesNetwork ids={set} name={name} />
        </>
      )}
    </>
  );
}
