import { AVERAGE_DAY } from "../game/days";
import { display, setDisplay, shownDay, type DisplaySettings } from "../game/ui";
import { t, type MessageKey } from "../i18n";
import { Segmented } from "./widgets";

export type DayShown = DisplaySettings["dayShown"];
const DAYS: [DayShown, MessageKey][] = [["average", "settingsTab.average"], ["weekday", "settingsTab.weekday"], ["saturday", "settingsTab.sat"], ["sunday", "settingsTab.sun"]];

/** The day every demand figure is for (T-2345). A superholiday's day, picked in Settings, lights none of the four. */
export function DayChoice() {
  return <Segmented<DayShown> options={DAYS.map(([v, k]) => [v, t(k)])} value={shownDay.value === AVERAGE_DAY ? "average" : display.value.dayShown}
    onChange={(v) => setDisplay("dayShown", v)} />;
}
