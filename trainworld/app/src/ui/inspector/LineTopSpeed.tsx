// A rail line's top speed and its speed limit (T-2987): the row shows the fastest its trains reach on
// the route; its button adds a row with a stepper that caps them everywhere on it.

import { useEffect, useState } from "preact/hooks";
import { speed } from "../../game/format";
import { pctWhole } from "../../game/tripText";
import { t } from "../../i18n";
import { SLOW_SAVING_AT, TRAIN_TYPES } from "../../game/trackSpecs";
import { edit } from "../../game/world";
import type { LineInput, LineStats } from "../../game/types";
import { Icon, Row, Stepper } from "../widgets";

const STEP = 10;
const MIN = 40;

export function LineTopSpeed({ l, st }: { l: LineInput; st: LineStats }) {
  // the limit as asked, until the world shows it (an edit takes a moment, and clicks come faster)
  const [asked, setAsked] = useState<number | null>(null);
  useEffect(() => { if (asked !== null && asked === st.limit) setAsked(null); }, [st.limit, asked]);
  const kindTop = TRAIN_TYPES[st.type!].topKmh;
  const canLimit = kindTop > MIN;
  const limit = canLimit ? Math.min(asked ?? st.limit, kindTop) : 0;
  const saving = st.saving ?? 0;
  const reached = Math.max(0, ...st.stretches.map((s) => s.reached));
  if (!(reached > 0)) return null;
  const send = (kmh: number) => {
    setAsked(kmh);
    return edit({ op: "lineLimit", line: l.num, kmh }).then((a) => {
      if (!a.ok) setAsked(null);
      return a.ok;
    });
  };
  const toggle = () => void send(limit > 0 ? 0 : Math.max(MIN, Math.min(kindTop, Math.floor(reached / STEP) * STEP)));
  // the fastest limit that saves the most, a stop of the stepper beside the tens
  const slow = Math.floor(kindTop * SLOW_SAVING_AT);
  const step = (d: number) => {
    const next = d < 0
      ? Math.max((Math.ceil(limit / STEP) - 1) * STEP, slow < limit ? slow : 0)
      : Math.min((Math.floor(limit / STEP) + 1) * STEP, slow > limit ? slow : kindTop);
    const to = Math.max(MIN, Math.min(kindTop, next));
    return to === limit ? false : send(to);
  };
  const saved = Math.round(saving * 100) > 0 && (
    <span class="limit-saving" data-tip={t("lineInspector.limitSavingTip")}>
      <Icon.money /><Icon.arrowDown />{pctWhole(saving)}
    </span>
  );
  return (
    <ul class="rows top-speed">
      <Row label={t("lineInspector.topSpeed")}>
        {limit === 0 && saved}
        {speed(reached)}
        {canLimit && <button class={"btn text mini" + (limit > 0 ? " on" : "")} aria-pressed={limit > 0} onClick={toggle}>{t("lineInspector.limit")}</button>}
      </Row>
      {limit > 0 && (
        <Row label={t("lineInspector.speedLimit")}>
          {saved}
          <Stepper sizes={[speed(kindTop)]} label={t("lineInspector.speedLimit")} value={speed(limit)} onStep={step} />
        </Row>
      )}
    </ul>
  );
}
