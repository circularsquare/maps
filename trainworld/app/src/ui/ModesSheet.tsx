import { signal } from "@preact/signals";
import type { ComponentChildren } from "preact";
import { MODE_GROUPS, modeShown, modesHeld, MODES, setModeChecked, type GearMode, type ModeSpec } from "../game/modes";
import { iconInk, inkOn, levelColour } from "../game/palette";
import { modeFigures } from "../game/modeFigures";
import { moneyState } from "../game/money";
import { levelLabel } from "../game/format";
import { noteModesHeld } from "../game/modesHeld";
import { t } from "../i18n";
import { Modal } from "./Modal";
import { chargedAt, farePlace } from "./MoneyTab";
import { playBuild } from "../map/buildSound";
import { twoLines } from "./twoLines";
import { Icon } from "./widgets";

const modesOpen = signal(false);

export function openModes() {
  noteModesHeld();
  modesOpen.value = true;
}

function LevelChip({ level, lowest }: { level: number; lowest?: number }) {
  const colour = levelColour(level);
  const unavailable = lowest !== undefined && level < lowest;
  return <span class="mode-level" aria-hidden={unavailable} style={{ background: colour, color: inkOn(colour), opacity: unavailable ? 0.2 : 1 }}>{levelLabel(level)}</span>;
}

/** One box over `modes` (those with a box among them). A mode the game has some of stays ticked. */
function Box({ modes, label }: { modes: readonly ModeSpec[]; label: ComponentChildren }) {
  const boxed = modes.filter((m) => m.gear !== undefined);
  const held = boxed.some((m) => modesHeld.value.has(m.id));
  const on = boxed.some((m) => modeShown(m.id));
  return (
    <label class="check" data-tip={held ? t("modesSheet.held") : undefined}>
      <input type="checkbox" checked={on} disabled={held} onChange={() => {
        boxed.forEach((m) => setModeChecked(m.id as GearMode, !on));
        playBuild("pop");
      }} />
      {label}
    </label>
  );
}

type Table = ReturnType<typeof modeFigures>[number];
type Column = Table["columns"][number];

const wrapping = (text?: string) => twoLines(text).join("");

function HeadCell({ c }: { c: Column }) {
  const [first, gap, second] = twoLines(c.title);
  const title = first + gap + second;
  return <>
    {c.label ? <><span aria-hidden="true">{title}</span><span class="sr-only">{c.label}</span></> : title}
    {/* the globe is the second line of a heading with no break, else it stays on the second */}
    {c.country && <>{gap ? "\u00a0" : " "}<span role="img" aria-label={t("modesSheet.country")}><Icon.globe /></span></>}
  </>;
}

/** `aside`: beside the table, under it where there is no room. */
function Figures({ table: { title, columns, rows }, boxes, aside }: { table: Table; boxes: boolean; aside?: ComponentChildren }) {
  const grouped = columns.some(c => c.group);
  // grouped columns with no unit of their own are named on the unit line
  const inlineGroups = grouped && columns.every(c => !c.group || !c.sub);
  return <section class={aside ? "modes-beside" : undefined}>
    <div class="modes-scroll" tabIndex={0} role="region" aria-label={title}>
      <table aria-label={title}>
        <thead>
          {grouped && <tr class={inlineGroups ? undefined : "muted"}>
            <th />
            {columns.map((c, i) => {
              if (!c.group) {
                return inlineGroups
                  ? <th scope="col" class={c.left ? "start" : ""} data-tip={c.tip}><HeadCell c={c} /></th>
                  : <th />;
              }
              if (columns[i - 1]?.group === c.group) return null;
              return <th scope="colgroup" colSpan={columns.filter(x => x.group === c.group).length} data-tip={c.groupTip}>{wrapping(c.group)}</th>;
            })}
          </tr>}
          <tr>
            <th scope="col">{t("tripGraph.byMode")}</th>
            {columns.map(c => {
              if (inlineGroups) {
                if (c.level !== undefined) return <th scope="col" data-tip={c.tip}><LevelChip level={c.level} /></th>;
                return <th scope="col" class={c.left ? "start muted" : "muted"}>{wrapping(c.group ? c.title : c.sub)}</th>;
              }
              return <th scope="col" class={c.left ? "start" : ""} data-tip={c.tip}>
                {c.level !== undefined ? <LevelChip level={c.level} /> : <HeadCell c={c} />}
                {c.sub && <div class="muted">{wrapping(c.sub)}</div>}
              </th>;
            })}
          </tr>
        </thead>
        {MODE_GROUPS.map(g => <tbody key={g.id}>
          <tr class="muted"><th scope="rowgroup">
            {boxes && g.oneBox ? <Box modes={MODES.filter(m => m.group === g.id)} label={<span>{t(g.name)}</span>} /> : t(g.name)}
          </th></tr>
          {rows.filter(r => r.mode.group === g.id).map(({ mode, line, name, cells }) => {
            const I = Icon[line.icon];
            const label = <><span class="mode-icon" aria-hidden="true" style={{ color: iconInk(line.colour) }}><I /></span><span>{t(name)}</span></>;
            return <tr key={name}>
              <th scope="row">{boxes && !g.oneBox && mode.gear !== undefined
                ? <Box modes={[mode]} label={label} /> : <span class="modes-row">{label}</span>}</th>
              {cells.map((c, i) => {
                const Unit = c.icon && Icon[c.icon];
                return <td class={columns[i].left ? "start" : ""} style={{ background: c.shade }} data-tip={c.tip}>
                  {c.text}{Unit && <> <span role="img" aria-label={t(c.icon === "train" ? "modesSheet.perTrain" : "modesSheet.perRider")}>/<Unit /></span></>}
                  {c.levels?.map(level => <LevelChip level={level} lowest={c.lowest} />)}
                </td>;
              })}
            </tr>;
          })}
        </tbody>)}
      </table>
    </div>
    {aside}
  </section>;
}

function Tables() {
  const m = moneyState.value;
  const note = <div class="modes-note">
    <p>{t("modesSheet.gameDay")}</p>
    <p>{t("modesSheet.beforeScaling")}</p>
  </div>;
  return <>{m && modeFigures(m, chargedAt(m.fares, farePlace(m.fares))).map((table, i, all) => <Figures table={table} boxes={i === 0} aside={i === all.length - 1 && note} />)}</>;
}

export function ModesSheet() {
  const key = <div class="modes-key muted">
    <span><span aria-hidden="true"><Icon.globe /></span> {t("modesSheet.country")}</span>
  </div>;
  return <Modal open={modesOpen.value} onClose={() => (modesOpen.value = false)} title={t("buildTab.modesHead")} head={key} cls="modes-panel">
    <Tables />
  </Modal>;
}
