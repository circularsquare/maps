// T-7981: the Modes window, opened by the plus after the track bar's mode icons: the modes by group, each with its box.
import { signal } from "@preact/signals";
import type { ComponentChildren } from "preact";
import { MODE_GROUPS, modeShown, modesHeld, MODES, setModeChecked, type GearMode, type ModeSpec } from "../game/modes";
import { iconInk } from "../game/palette";
import { noteModesHeld } from "../game/modesHeld";
import { t } from "../i18n";
import { Modal } from "./Modal";
import { Icon } from "./widgets";

const modesOpen = signal(false);

export function openModes() {
  noteModesHeld();
  modesOpen.value = true;
}

const name = (m: ModeSpec) => {
  const I = Icon[m.icon];
  return <><span class="mode-icon" style={{ color: iconInk(m.colour) }}><I /></span><span>{t(m.name)}</span></>;
};

/** One box over `modes` (those with a box among them). A mode the game has some of stays ticked. */
function Box({ modes, label, cls = "" }: { modes: readonly ModeSpec[]; label: ComponentChildren; cls?: string }) {
  const boxed = modes.filter((m) => m.gear !== undefined);
  const held = boxed.some((m) => modesHeld.value.has(m.id));
  const on = boxed.some((m) => modeShown(m.id));
  return (
    <label class={"check" + cls} data-tip={held ? t("modesSheet.held") : undefined}>
      <input type="checkbox" checked={on} disabled={held} onChange={() => boxed.forEach((m) => setModeChecked(m.id as GearMode, !on))} />
      {label}
    </label>
  );
}

export function ModesSheet() {
  return (
    <Modal open={modesOpen.value} onClose={() => (modesOpen.value = false)} title={t("buildTab.modesHead")} cls="modes-panel">
      {MODE_GROUPS.map((g) => {
        const modes = MODES.filter((m) => m.group === g.id);
        return (
          <div class="modes-group" role="group" aria-label={t(g.name)} key={g.id}>
            {g.oneBox ? <Box modes={modes} cls=" muted" label={<span>{t(g.name)}</span>} /> : <div class="muted">{t(g.name)}</div>}
            {modes.map((m) => (!g.oneBox && m.gear !== undefined
              ? <Box modes={[m]} label={name(m)} key={m.id} />
              : <span class="modes-row" key={m.id}>{name(m)}</span>))}
          </div>
        );
      })}
    </Modal>
  );
}
