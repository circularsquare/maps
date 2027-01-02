// The Build tab: the tools and the blueprint quote. The track and station tools' options are on the
// map while the tool is on (ToolBar.tsx, T-2282).

import { MODE_BY_ID, modeShown } from "../game/modes";
import { iconInk } from "../game/palette";
import { tool } from "../game/ui";
import { t } from "../i18n";
import { tipKeys } from "./tip";
import { Icon } from "./widgets";
import { BlueprintControls } from "./Blueprint";
import { BUS_KEY, FERRY_KEY, pickTool, TOOLS } from "./toolKeys";
import { newBusLine, newFerryLine } from "../game/lineActions";
import { live } from "../map/live";

/** The building tools, then the blueprint's quote and construction. */
export function BuildTab() {
  const cur = tool.value;
  // T-4481: a tool stays while active even if its mode is unticked
  const bus = cur === "bus" || modeShown("bus"), ferry = cur === "ferry" || modeShown("ferry");
  return (
    <>
      <div class="build-options">
        <div class="group tool-pick">
          {TOOLS.map(([id, label, I, key, title, note]) => (
            <button class={"btn text" + (cur === id ? " on" : "")} data-guide={id === "track" ? "track" : id === "station" ? "stations" : undefined} data-tip={tipKeys(title.replace(/\n|$/, ` (${key})$&`))} data-tip-muted={note || undefined} onClick={() => pickTool(id)}>
              <I />
              <span class="tool-label">{label}</span>
              <span class="key muted">{key}</span>
            </button>
          ))}
          {(bus || ferry) && <div class="tool-modes">
            {/* T-1514: the bus tool */}
            <button class={"btn text tool-bus" + (cur === "bus" ? " on" : "") + (bus ? "" : " slot-off")} style={{ "--icon": iconInk(MODE_BY_ID.bus.colour) }} data-tip={tipKeys(t("buildTab.busTip", { key: BUS_KEY.toUpperCase() }))}
              onClick={() => (cur === "bus" ? live.tools?.exit() : newBusLine())}>
              <Icon.bus />
              <span class="tool-label">{t("buildTab.bus")}</span>
              <span class="key muted">{BUS_KEY.toUpperCase()}</span>
            </button>
            {/* T-2194: the ferry tool beside it, placing ports */}
            <button class={"btn text tool-ferry" + (cur === "ferry" ? " on" : "") + (ferry ? "" : " slot-off")} style={{ "--icon": iconInk(MODE_BY_ID.ferry.colour) }} data-tip={tipKeys(t("buildTab.ferryTip", { key: FERRY_KEY.toUpperCase() }))}
              onClick={() => (cur === "ferry" ? live.tools?.exit() : newFerryLine())}>
              <Icon.ferry />
              <span class="tool-label">{t("buildTab.ferry")}</span>
              <span class="key muted">{FERRY_KEY.toUpperCase()}</span>
            </button>
          </div>}
        </div>
      </div>
      <BlueprintControls />
    </>
  );
}
