// T-8511: the Demand window's map of the trips between countries: an arc a pair, and a pointed-at or pinned country's own.
// T-8563: a fourth view has one country's regions (CountryRegions.tsx).

import type { JSX } from "preact";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { arcsFrom, arcsMap, arcsOn, loadCountryArcs, type ArcsMap } from "../game/countryArcs";
import { borderRatios } from "../game/borderTable";
import { count } from "../game/format";
import { shownDay } from "../game/ui";
import { t, tNumber } from "../i18n";
import { tipGrid } from "./tip";
import { countryLabel } from "./Cities";
import { ArcLines, colourOf, curve, dotAt, frameOf, hotOf, litOf, n1, pickAt, pickedCountry, Pointing, TALLEST_WIDE, TripsKey, unpick, WIDE_PX, type Box, type Frame, type Layout } from "./countryMap";
import { CountryRegions } from "./CountryRegions";
import { Segmented } from "./widgets";

type View = "world" | "europe" | "asia";
/** What each view holds at least */
const BOX: Record<View, Box> = { world: [-135, -46, 185, 72], europe: [-11, 34.5, 34, 62], asia: [60, -11, 150, 54] };
/** The most of its width a view is high on a phone. */
const TALLEST = 0.8;
/** The world is drawn once each way round, for a view across the 180th meridian. */
const TURNS = [-360, 0, 360];

/** Each country and arc each way round that is on the view. */
function layoutOf(f: Frame, { countries }: ArcsMap): Layout {
  return {
    dots: (code) => TURNS.map((off): [number, number] => [f.x(countries.get(code)!.lon + off), f.y(countries.get(code)!.lat)]).filter(([x]) => x > 0 && x < f.w),
    curves: ({ a, b }) => {
      let [p, q] = [countries.get(a)!, countries.get(b)!].sort((u, v) => u.lon - v.lon), turn = 0;
      if (q.lon - p.lon > 180) [p, q, turn] = [q, p, 360];
      return TURNS.map((off) => [f.x(p.lon + off), f.x(q.lon + turn + off)]).filter(([x0, x1]) => x1 >= -40 && x0 <= f.w + 40)
        .map(([x0, x1]) => curve(x0, f.y(p.lat), x1, f.y(q.lat)));
    },
  };
}

function Drawing({ m, view, w }: { m: ArcsMap; view: View; w: number }) {
  const day = shownDay.value;
  const picked = pickedCountry.value, { pin, over } = picked;
  const f = useMemo(() => frameOf(BOX[view], w, Math.round(w * (w > WIDE_PX ? TALLEST_WIDE : TALLEST))), [view, w]);
  const layout = useMemo(() => layoutOf(f, m), [f, m]);
  const arcs = useMemo(() => arcsOn(m, day), [m, day, borderRatios.value]);
  const lit = litOf(picked), mine = lit ? arcsFrom(arcs, lit) : [], hot = hotOf(picked, mine);
  const land = useMemo(() => <path class="ds-coast" d={TURNS.flatMap((off) => m.land
    .filter((r) => r.some(([lon]) => { const x = f.x(lon + off); return x > 0 && x < f.w; }))
    .map((r) => "M" + r.map(([lon, lat]) => `${n1(f.x(lon + off))},${n1(f.y(lat))}`).join("L") + "Z")).join("")} />, [m, f]);
  let tag = "";
  if (hot) {
    const other = hot.a === pin ? hot.b : hot.a;
    tag = [countryLabel(pin!), countryLabel(other), tipGrid([
      [t("demandSheet.tripsPerDay"), count(hot.trips)],
      [t("demandSheet.multiplier"), tNumber(hot.multiplier, { maximumSignificantDigits: 2 })],
    ])].join("\n");
  } else if (lit && over && "place" in over && over.place === lit) tag = `${countryLabel(lit)}\n${t("demandSheet.abroad", { trips: count(arcs.total.get(lit)!) })}`;
  return <svg class="ds-map" style={{ width: `${f.w}px`, height: `${f.h}px` }} viewBox={`0 0 ${f.w} ${f.h}`}>
    {land}
    <ArcLines layout={layout} mine={mine} rest={arcs.world} lit={lit} hot={hot} />
    <Pointing picked={pickedCountry} w={f.w} h={f.h} tag={tag} onPoint={(p) => pickAt(pickedCountry, p, layout, mine, m.countries.keys(), (dot) => {
      // right on its dot, a country too small to have land on the grid (Singapore) comes first, or its neighbour's would cover it
      if (dot && m.countries.get(dot)!.tiny) return dot;
      return m.landAt(f.lon(p.x), f.lat(p.y)) ?? dotAt(layout, m.countries.keys(), p.x, p.y, p.reach);
    })} />
  </svg>;
}

const KEY_MULTIPLIERS = [0.2, 0.5, 1, 2, 5];

/** `home`: the country of the city in view */
export function CountryArcs({ home }: { home: string | null }) {
  const m = arcsMap.value, box = useRef<HTMLDivElement>(null);
  // a country's code for its regions
  const [w, setW] = useState(0), [view, setView] = useState<string | null>(null);
  useEffect(loadCountryArcs, []);
  useEffect(() => () => unpick(pickedCountry), []);
  useLayoutEffect(() => {
    if (!box.current) return;
    const seen = new ResizeObserver(([e]) => setW(Math.floor(e.contentRect.width)));
    seen.observe(box.current);
    return () => seen.disconnect();
  }, [!m]);
  if (!m) return null;
  const isView = (v: string): v is View => v in BOX;
  const shown = view ?? (w > WIDE_PX ? "world" : "europe"), named = isView(shown) ? pickedCountry.value.pin ?? home : shown;
  const show = (v: string) => { pickedCountry.value = { pin: pickedCountry.peek().pin, over: null }; setView(v); };
  return <section class={isView(shown) ? "ds-between" : "ds-between ds-regions"} ref={box}>
    <div class="ds-between-head">
      <b>{t(isView(shown) ? "demandSheet.between" : "demandSheet.holidayVisitors")}</b>
      <Segmented<string> options={[["world", t("topBar.world")], ["europe", t("continents.europe")], ["asia", t("continents.asia")],
        ...(named && m.regions[named] ? [[named, <span class="ds-country">{countryLabel(named)}</span>] as [string, JSX.Element]] : [])]} value={shown} onChange={show} />
    </div>
    {w > 0 && (isView(shown) ? <Drawing key={shown} m={m} view={shown} w={w} />
      : <CountryRegions key={shown} code={shown} hotels={m.regions[shown]} w={w} onNone={() => show("world")} />)}
    {isView(shown) && <>
      <TripsKey />
      <div class="ds-key">
        <span class="muted">{t("demandSheet.multiplier")}</span>
        {KEY_MULTIPLIERS.map((v) => <span key={v}><i class="ds-key-swatch" style={{ background: colourOf(v) }} />{tNumber(v)}</span>)}
      </div>
    </>}
  </section>;
}
