// The Build tab: the tools and the blueprint quote. The track and station tools' options are on the
// map while the tool is on (ToolBar.tsx, T-2282).

import { useEffect, useRef, useState } from "preact/hooks";
import { GEAR_MODES, modeChecked, modesHad, modeShown, setModeChecked, SHOW_MODES_GEAR } from "../game/modes";
import { tool } from "../game/ui";
import { world } from "../game/world";
import { t } from "../i18n";
import { Icon } from "./widgets";
import { BlueprintControls, BlueprintPick } from "./Blueprint";
import { BUS_KEY, FERRY_KEY, pickTool, TOOLS } from "./toolKeys";
import { newBusLine, newFerryLine } from "../game/lineActions";
import { live } from "../map/live";

/** T-4480 (T-4334 stage G2): the Build tab's mode gear and its popover (same pattern as LinesGear.tsx). */
function ModesGear() {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    if (!open) return;
    // before main.ts's Escape, which would clear the tool or selection too
    const key = (e: KeyboardEvent) => { if (e.key !== "Escape") return; setOpen(false); e.preventDefault(); e.stopImmediatePropagation(); };
    const away = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false); };
    window.addEventListener("keydown", key, true);
    window.addEventListener("pointerdown", away, true);
    return () => { window.removeEventListener("keydown", key, true); window.removeEventListener("pointerdown", away, true); };
  }, [open]);
  const had = open ? modesHad(world.value) : null;
  return (
    <span class="modes-gear" ref={box}>
      <button class={"btn icon" + (open ? " on" : "")} data-tip={t("buildTab.modesGear")} aria-label={t("buildTab.modesGear")} aria-expanded={open}
        onClick={() => setOpen(!open)}><Icon.gear /></button>
      {open && (
        <div class="modes-gear-pop" role="group" aria-label={t("buildTab.modesGear")}>
          <div class="gear-sec">
            <div class="h">{t("buildTab.modesHead")}</div>
            <div class="checks">
              {GEAR_MODES.map((m) => {
                const on = modeChecked(m.id);
                const kept = !on && had!.has(m.id);
                const I = Icon[m.icon];
                return (
                  <label class="check" key={m.id} data-tip={kept ? t("buildTab.modeKept") : undefined}>
                    <input type="checkbox" checked={on} onChange={() => setModeChecked(m.id, !on)} />
                    <span class="mode-icon" style={{ color: m.colour }}><I /></span>
                    <span>{t(m.name)}</span>
                  </label>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </span>
  );
}

/** The building tools, then the blueprint's quote and construction. */
export function BuildTab() {
  const cur = tool.value;
  return (
    <>
      <div class="build-options">
        <div class="group tool-pick">
          {TOOLS.map(([id, label, I, key, title, note]) => (
            <button class={"btn text" + (cur === id ? " on" : "")} data-guide={id === "track" ? "track" : id === "station" ? "stations" : undefined} data-tip={title.replace(/\n|$/, ` (${key})$&`)} data-tip-muted={note || undefined} onClick={() => pickTool(id)}>
              <I />
              <span class="tool-label">{label}</span>
              <span class="key muted">{key}</span>
            </button>
          ))}
          <div class="tool-modes">
            {/* T-1514: the bus tool; T-4481: stays while active even if Bus is unticked */}
            {(cur === "bus" || modeShown("bus")) && (
              <button class={"btn text tool-bus" + (cur === "bus" ? " on" : "")} data-tip={t("buildTab.busTip", { key: BUS_KEY.toUpperCase() })}
                onClick={() => (cur === "bus" ? live.tools?.exit() : newBusLine())}>
                <Icon.bus />
                <span class="tool-label">{t("buildTab.bus")}</span>
                <span class="key muted">{BUS_KEY.toUpperCase()}</span>
              </button>
            )}
            {/* T-2194: the ferry tool beside it, placing ports */}
            {(cur === "ferry" || modeShown("ferry")) && (
              <button class={"btn text tool-ferry" + (cur === "ferry" ? " on" : "")} data-tip={t("buildTab.ferryTip", { key: FERRY_KEY.toUpperCase() })}
                onClick={() => (cur === "ferry" ? live.tools?.exit() : newFerryLine())}>
                <Icon.ferry />
                <span class="tool-label">{t("buildTab.ferry")}</span>
                <span class="key muted">{FERRY_KEY.toUpperCase()}</span>
              </button>
            )}
            {SHOW_MODES_GEAR && <ModesGear />}
          </div>
        </div>
        <BlueprintPick />
      </div>
      <BlueprintControls />
    </>
  );
}
