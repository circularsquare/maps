// T-4631: the country view, opened from the Cities tab's countries list: the city view's figures added up
// over the country's built cities (the all cities view's way), then its boardings by purpose and its top
// lines and stations. Trips within, trips to other places, trip lengths, destinations and goals are left out
// (notes/T-4617-design.md section 7). T-4617: then its border multipliers with its touching and nearest countries,
// which a sandbox can change.

import { countryLabel, placesTotals } from "../Cities";
import { moneyTip, net, whereIn } from "../Cities";
import { exact, count, money, moneyNegative } from "../../game/format";
import { t as tr } from "../../i18n";
import { pointsText } from "../../game/points";
import { splitTip } from "../../game/splitTip";
import { stationZone } from "../../game/listScope";
import { builtCities, builtCountries } from "../../game/worldTotals";
import { stopsById, world } from "../../game/world";
import { locateCountry } from "../locate";
import { Icon } from "../widgets";
import { PlacesNetwork } from "./CityDetails";
import { pct1 } from "../../game/tripText";
import { useEffect, useState } from "preact/hooks";
import { borderOrder, borderText, borderTrips, borderValues, countriesNear, countrySums, ownFactor, pairKey, stepBorder } from "../../game/borderMults";
import type { BorderSums } from "../../game/marketRule";
import type { NearCountries } from "../../game/countryNear";
import { changeBorder } from "../../game/fareUndo";
import { BORDER_TOP, isBorderValue } from "../../workers/saveFile";
import { moneyState } from "../../game/money";
import { selection, shownDay, shownDayPhrase } from "../../game/ui";
import { Stepper } from "../widgets";

export function CountryView({ cc }: { cc: string }) {
  const w = world.value;
  if (!w) return null;
  const name = countryLabel(cc);
  const built = builtCities(), ids = builtCountries().get(cc) ?? [];
  const set = new Set(ids), byId = stopsById(w);
  const t = placesTotals(ids, built, whereIn(name), (points) => tr("cities.pointsPast", { points, city: name }), [cc]);
  const split = t.modes?.split ?? null, f = t.money;
  const lines = w.save.lines.filter((l) => l.stops.some((s) => { const st = byId.get(s); return !!st && st.built && set.has(stationZone(st)!); })).length;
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
          <PlacesNetwork ids={set} name={name} headed={false} />
        </>
      )}
      <BorderRows cc={cc} name={name} />
    </>
  );
}

/** How many countries the border multipliers list before "Show more +" */
const BORDERS_SHOWN = 10;

/** T-4617: the border multipliers with the countries touching or nearest `cc`: each one's trips a day with it and
 * the long-trip factor, which a sandbox can take back to the pair's own. */
function BorderRows({ cc, name }: { cc: string; name: string }) {
  const [got, setGot] = useState<{ cc: string; near: NearCountries; sums: Map<string, BorderSums> } | null>(null);
  const [all, setAll] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    void Promise.all([countriesNear(cc), countrySums(cc)]).then(([near, sums]) => { if (live) setGot({ cc, near, sums }); }, (err) => console.warn("Border multipliers:", err));
    return () => { live = false; };
  }, [cc]);
  const sandbox = moneyState.value?.mode === "sandbox", values = borderValues.value, day = shownDay.value;
  const order = got?.cc === cc ? borderOrder(cc, got.near, got.sums) : null;
  const shown = order ? (all === cc ? order : order.slice(0, BORDERS_SHOWN)) : [];
  return (
    <>
      <div class="h">{tr("countryView.borders")}</div>
      <ul class="rows border-rows">
        {shown.map((o) => {
          const key = pairKey(cc, o), s = got!.sums.get(o), other = countryLabel(o);
          const own = ownFactor(key, s), set = values[key];
          const v = set ?? own, trips = s ? borderTrips(key, s, day) : 0;
          const tip = tr("countryView.borderTip", { country: other });
          // a step or a typed value on the pair's own factor takes the pair back to it
          const put = (x: number) => {
            if (Math.abs(x - own) < 1e-9) void changeBorder(key, null);
            else if (isBorderValue(x)) void changeBorder(key, x);
          };
          return (
            <li key={o}>
              <span class="grow place-link" onClick={() => (selection.value = { kind: "country", country: o })}>{other}</span>
              <span class="val border-trips" data-tip={tr("cityInspector.destinationTip", { count: exact(trips), phrase: shownDayPhrase.value, city: name, place: other })}>{tr("inspector.perDay", { value: count(trips) })}</span>
              {sandbox
                ? <Stepper quiet value={borderText(v)} label={tr("countryView.borderLabel")} onStep={(d) => put(stepBorder(v, own, d))}
                    type={{ text: Number.isFinite(v) ? String(Number(v.toPrecision(3))) : "", set: (x) => { if (!Number.isFinite(x)) return false; put(Math.min(BORDER_TOP, Math.max(0, x))); return true; }, tip }} />
                : <span class="val border-mult" data-tip={tip + "\n" + tr("countryView.sandboxOnly")}>{borderText(v)}</span>}
              {sandbox && (set !== undefined
                ? <button class="btn icon" aria-label={tr("moneyTab.backTo", { value: borderText(own) })} data-tip={tr("moneyTab.backTo", { value: borderText(own) })} onClick={() => void changeBorder(key, null)}><Icon.undo /></button>
                : <span class="border-back" />)}
            </li>
          );
        })}
        {order && all !== cc && order.length > BORDERS_SHOWN && (
          <li><button class="btn text mini show-more" onClick={() => setAll(cc)}>{tr("countryView.showMore")}</button></li>
        )}
      </ul>
    </>
  );
}
