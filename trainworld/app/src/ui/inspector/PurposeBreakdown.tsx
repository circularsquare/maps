import { useState } from "preact/hooks";
import type { PurposeTrips } from "../../game/demand";
import { capitalise, count } from "../../game/format";
import { t, tList, tSeries } from "../../i18n";
import { pctWhole } from "../../game/tripText";
import { hourSpan, PERIOD_HOURS, PERIODS } from "../../game/periods";
import { shownDayPhrase } from "../../game/ui";
import { purposeColour, purposeName, shownKey, type PurposeKey } from "../../game/purposes";
import { Spinner } from "../Spinner";

const LABELS = PERIODS.map((p) => hourSpan(p.from, p.to));

type Row = { key: PurposeKey; name: string; outward: number[]; returning: number[]; total: number };

function PurposePie({ rows, total, rail }: { rows: Row[]; total: number; rail: boolean }) {
  let angle = 0;
  const pct = (n: number) => pctWhole(total > 0 ? n / total : 0);
  // T-194: every slice and key entry gives its count, not only its share
  const words = (p: Row) => t("purposeBreakdown.words", { name: p.name, count: count(p.total), rail, phrase: shownDayPhrase.value, share: pct(p.total) });
  return <div class="purpose-summary">
    <svg class="purpose-pie" viewBox="0 0 100 100" role="img" aria-label={total > 0 ? t("purposeBreakdown.shares", { parts: tSeries(rows.map(p => `${p.name} ${pct(p.total)}`)) }) : t("purposeBreakdown.noTrips")}>
      {total <= 0 ? <circle cx="50" cy="50" r="48" fill="var(--shade)" /> : rows.filter(p => p.total > 0).map(p => {
        const start = angle, sweep = 2*Math.PI*p.total/total;
        angle += sweep;
        const point = (a: number) => `${50+48*Math.sin(a)} ${50-48*Math.cos(a)}`;
        return sweep >= 2*Math.PI-1e-8
          ? <circle key={p.key} cx="50" cy="50" r="48" fill={purposeColour(p.key)} data-tip={words(p)} />
          : <path key={p.key} d={`M 50 50 L ${point(start)} A 48 48 0 ${sweep > Math.PI ? 1 : 0} 1 ${point(angle)} Z`} fill={purposeColour(p.key)} data-tip={words(p)} />;
      })}
    </svg>
    <ul class="purpose-legend">
      {rows.map(p => <li key={p.key} data-tip={words(p)}><i class="sw" style={{background: purposeColour(p.key)}} /><span>{p.name}</span><b>{pct(p.total)}</b></li>)}
    </ul>
  </div>;
}

/**
 * One purpose's departures through the day (T-193): a bar per period, trips towards the
 * destination up from a shared baseline and trips home down from it, both as departures an hour
 * on one scale. Each bar's hover gives the count, or with no `total` (the row then holds shares of an unknown
 * number of trips) its share of the day.
 */
export function Timing({ row, colour, rail }: { row: Pick<Row, "outward" | "returning"> & { total?: number }; colour: string; rail: boolean }) {
  const max = Math.max(...row.outward.map((v, q) => v / PERIOD_HOURS[q]), ...row.returning.map((v, q) => v / PERIOD_HOURS[q]));
  const sumOut = row.outward.reduce((a, b) => a + b, 0), sumBack = row.returning.reduce((a, b) => a + b, 0);
  const tip = (dir: string, v: number, q: number, all: number) => {
    const span = LABELS[q], share = pctWhole(all > 0 ? v / all : 0);
    return row.total === undefined ? t("purposeBreakdown.slotShare", { dir, span, share })
      : t("purposeBreakdown.slotTip", { dir, span, count: count(v), rail, perHour: count(v / PERIOD_HOURS[q]), share });
  };
  const h = (v: number, q: number) => `${max > 0 ? 100 * (v / PERIOD_HOURS[q]) / max : 0}%`;
  return <div class="purpose-mirror">
    {LABELS.map((_, q) => <div class="slot" key={q}>
      <div class="up" data-tip={tip(t("purposeBreakdown.outward"), row.outward[q], q, sumOut)}><i style={{ background: colour, height: h(row.outward[q], q) }} /></div>
      <div class="down" data-tip={tip(t("purposeBreakdown.returning"), row.returning[q], q, sumBack)}><i style={{ background: colour, height: h(row.returning[q], q) }} /></div>
    </div>)}
  </div>;
}

/** The selected bubble's actual departure-period mode counts, including crowding. */
export function PurposeBreakdown({ purposes }: { purposes?: PurposeTrips[] }) {
  const [railOnly, setRailOnly] = useState(false);
  const periodCounts = (v: number[][]) => LABELS.map((_, q) => v[0][q] + (railOnly ? 0 : v[1][q] + v[2][q]));
  // T-192: the model's school and university are one row, "School"
  let rows: Row[] | undefined;
  if (purposes) {
    const byKey = new Map<PurposeKey, Row>();
    for (const p of purposes) {
      const key = shownKey(p.key), outward = periodCounts(p.outward), returning = periodCounts(p.returning);
      const r = byKey.get(key);
      if (!r) byKey.set(key, { key, name: purposeName(key), outward, returning, total: 0 });
      else outward.forEach((v, q) => { r.outward[q] += v; r.returning[q] += returning[q]; });
    }
    rows = [...byKey.values()];
    for (const r of rows) r.total = [...r.outward, ...r.returning].reduce((a, b) => a + b, 0);
  }
  const all = rows?.reduce((a,p) => a+p.total,0) ?? 0;
  /** what a purpose covers */
  const coverage = (key: PurposeKey): string | undefined =>
    key === "school" ? t("purposeBreakdown.coverSchool")
    : key === "airport" ? t("purposeBreakdown.coverAirport")
    : key === "medical" ? t("purposeBreakdown.coverMedical")
    : key === "attractions" ? t("purposeBreakdown.coverAttraction")
    : undefined;
  const school = purposes?.some(p => p.key === "school");
  const university = purposes?.some(p => p.key === "university");
  // T-142: a city without an airport (Springfield) still lists the purpose, at zero
  const airport = purposes?.some(p => p.key === "airport");
  const medical = purposes?.some(p => p.key === "medical");
  const missing = [!school && t("purposeBreakdown.noSchool"), !university && t("purposeBreakdown.noUniversity"), !airport && t("purposeBreakdown.noAirport"), !medical && t("purposeBreakdown.noMedical")].filter((s): s is string => !!s);
  const missingText = missing.length ? t("purposeBreakdown.notModeled", { list: tList(missing), count: missing.length }) : "";
  return <>
    <div class="h"><span data-tip={missingText ? capitalise(missingText) : undefined}>{t("purposeBreakdown.title")}</span></div>
    <div class="purpose-scope">
      <button type="button" aria-pressed={!railOnly} class={!railOnly ? "on" : ""} onClick={() => setRailOnly(false)}>{t("purposeBreakdown.allModes")}</button>
      <button type="button" aria-pressed={railOnly} class={railOnly ? "on" : ""} onClick={() => setRailOnly(true)}>{t("purposeBreakdown.trainOnly")}</button>
    </div>
    {!rows ? <p class="muted"><Spinner tip={t("purposeBreakdown.working")} /></p> : <>
      <p class="muted small" data-tip={t("purposeBreakdown.barsTip")}>{t("purposeBreakdown.legs", { count: count(all), rail: railOnly, phrase: shownDayPhrase.value })}</p>
      <PurposePie rows={rows} total={all} rail={railOnly} />
      {rows.map(p => <div class="purpose-item" key={p.key}>
        <div class="purpose-heading"><span data-tip={coverage(p.key)}><i class="sw" style={{background: purposeColour(p.key)}} /> {p.name}</span><span>{count(p.total)} · {all>0 ? Math.round(100*p.total/all) : 0}%</span></div>
        <Timing row={p} colour={purposeColour(p.key)} rail={railOnly} />
        <div class="purpose-axis">{LABELS.map(l => <span key={l}>{l}</span>)}</div>
      </div>)}
    </>}
  </>;
}
