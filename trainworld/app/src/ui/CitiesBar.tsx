// T-7505: the bar while cities are picked to be inactive (tool `cities`, game/pickCities.ts): what the pick will do, and
// the way to save and reload with it. docs/ui-panels.md "Cities tab".

import { cityById } from "../game/cities";
import { CLICK_MODE_COLOURS } from "../game/palette";
import { cityBoxMode, pickAll, pickResult } from "../game/pickCities";
import { t, tSeries } from "../i18n";
import { tPlace } from "../i18n/places";
import { live } from "../map/live";
import { leavingGame, reloadIntoGame } from "../workers/clockClient";
import { watchSelectionHeight } from "./Blueprint";
import { Chip, Icon } from "./widgets";

/** The most lines, or cities left without a line, named; the rest are counted. */
const NAMED = 5;

export function CitiesBar() {
  const { cities, lines, alsoActive, noLines, all, changed, list } = pickResult.value;
  const box = cityBoxMode.value, tip = t("citiesBar.drag");
  const more = (n: number) => (n > NAMED ? t("citiesBar.more", { count: n - NAMED }) : "");
  return (
    <div ref={watchSelectionHeight} class="tool-bar cities-bar" role="group" aria-label={t("citiesBar.title")} style={{ "--mode": CLICK_MODE_COLOURS.cities }}>
      <div class="cb-head">
        <span>{t("citiesBar.count", { cities, lines })}</span>
        <button type="button" class={"btn icon" + (box ? " on" : "")} aria-pressed={box} aria-label={tip} data-tip={tip}
          onClick={() => (cityBoxMode.value = !box)}><Icon.marquee /></button>
      </div>
      {alsoActive.length > 0 && (
        <div class="cb-lines">
          <span>{t("citiesBar.alsoServe")}</span>
          {alsoActive.slice(0, NAMED).map((l) => <Chip key={l.id} line={l} size="sm" plain />)}
          {more(alsoActive.length)}
        </div>
      )}
      {noLines.length > 0 && <div>{t("citiesBar.noLines", { cities: tSeries(noLines.slice(0, NAMED).map((id) => tPlace(id, cityById(id).name))) })} {more(noLines.length)}</div>}
      <div class="cb-actions">
        <button class="btn text" onClick={() => pickAll(!all)}>{all ? t("citiesBar.activateAll") : t("citiesBar.deactivateAll")}</button>
        <button class="btn text" onClick={() => live.tools?.exit()}>{t("toolNotes.cancel")}</button>
        <button class="btn text" disabled={!changed || leavingGame.value} onClick={() => reloadIntoGame({ inactive: list })}>{t("citiesBar.save")}</button>
      </div>
    </div>
  );
}
