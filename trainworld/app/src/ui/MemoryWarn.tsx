// T-3329: the question before opening a saved game bigger than the device can give (game/memoryEstimate.ts).
import { bigForTab, deviceText, estimateGB, gbText } from "../game/memoryEstimate";
import { t } from "../i18n";

/** The warning for a game of `stations`, with Open anyway and Cancel. T-3940: `died`, the game's last load in this
 * browser never finished. */
export function MemoryWarn({ stations, died, onGo, onCancel }: { stations: number; died?: boolean; onGo: () => void; onCancel: () => void }) {
  const text = died ? t("savesPanel.memoryWarnDied")
    : bigForTab(stations) ? t("savesPanel.memoryWarnPhone")
    : t("savesPanel.memoryWarn", { need: gbText(estimateGB(stations)), have: deviceText() });
  return <div class="callout bad memory-warn" role="alert">
    <p>{text}</p>
    <div class="pane-foot">
      <button class="btn text danger" onClick={onGo}>{t("savesPanel.openAnyway")}</button>
      <button class="btn text" onClick={onCancel}>{t("savesPanel.openCancel")}</button>
    </div>
  </div>;
}
