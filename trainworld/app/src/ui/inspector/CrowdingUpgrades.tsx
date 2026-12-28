// T-3456 Stage 3: Per-station eligible upgrade toggles aligned under CrowdingPanel's station columns,
// plus sticky left-end Build all / Remove all bulk actions with confirmation and Shift+click bypass.

import { useRef } from "preact/hooks";
import { money } from "../../game/format";
import { oneEach, stationNodes } from "../../game/links";
import { moneyState } from "../../game/money";
import { ahead } from "../../game/pending";
import { boughtUpkeep } from "../../game/regionRules";
import type { StationInput, WorldView } from "../../game/types";
import { ask } from "../../game/ui";
import { housedStationIds, oneTrackAny, upgradeBulkLists, upgradeCellState, type UpgradeCellState } from "../../game/upgradeEligibility";
import { NO_PASSING, passingFromBatchCosts, UPGRADE, UPGRADE_TEXT, type PassingInfo, type UpgradeText } from "../../game/upgrades";
import { edit, say } from "../../game/world";
import { t } from "../../i18n";
import { shownStation } from "../../map/stationAhead";
import { useClockQuery } from "../useClockQuery";
import { Price } from "../MoneyText";
import { Icon, shakeEl } from "../widgets";
import { priceLines, UPGRADE_ICONS, UpgradeButton, useTerminalHover } from "./StationUpgrades";

export interface UpgradeColumn {
  /** Closing stop of a loop (same station as stop 0): renders empty cell, deduplicated from bulk actions. */
  loopClose: boolean;
  /** Resolved station for rail/tram/port/BRT stops; null for plain bus stops. */
  station: StationInput | null;
}

interface RowProps {
  u: UpgradeText;
  shownCols: UpgradeColumn[];
  toBuild: StationInput[];
  toRemove: StationInput[];
  stateOf: (s: StationInput) => UpgradeCellState;
  priceOf: (s: StationInput) => number;
  passingStateOf: (s: StationInput) => number;
  housedSet: Set<string>;
}

function UpgradeMatrixRow({ u, shownCols, toBuild, toRemove, stateOf, priceOf, passingStateOf, housedSet }: RowProps) {
  const Ic = UPGRADE_ICONS[u.bit];
  const busy = useRef(false);
  const buildBtn = useRef<HTMLButtonElement>(null);
  const removeBtn = useRef<HTMLButtonElement>(null);
  const hover = useTerminalHover(u.bit === UPGRADE.terminal ? toBuild : []);

  const builtCost = toBuild.reduce((sum, s) => sum + (s.built ? priceOf(s) : 0), 0);
  const anyRemoveBuilt = toRemove.some((s) => s.built);

  const runBuild = async () => {
    if (busy.current || !toBuild.length) return;
    busy.current = true;
    try {
      const a = await ahead({ cost: builtCost > 1e-9 ? builtCost : 0 }).send(() =>
        edit({ op: "stationUpgrade", nodes: toBuild.map((s) => s.num), bit: u.bit, on: true }),
      );
      if (!a.ok) { shakeEl(buildBtn.current); return; }
      say(a.charge > 1e-9
        ? t("crowdingPanel.builtAll", { name: u.name, count: toBuild.length, price: money(a.charge * 1e6) })
        : t("crowdingPanel.addedAll", { name: u.name, count: toBuild.length }));
    } finally {
      busy.current = false;
    }
  };

  const runRemove = async () => {
    if (busy.current || !toRemove.length) return;
    busy.current = true;
    try {
      const a = await edit({ op: "stationUpgrade", nodes: toRemove.map((s) => s.num), bit: u.bit, on: false });
      if (!a.ok) { shakeEl(removeBtn.current); return; }
      say(t("crowdingPanel.removedAll", { name: u.name, count: toRemove.length, built: anyRemoveBuilt }));
    } finally {
      busy.current = false;
    }
  };

  const buildLabel = u.bit === UPGRADE.terminal ? t("crowdingPanel.buildEnds") : t("crowdingPanel.buildAll");

  const onBuildClick = (shiftKey: boolean) => {
    if (!toBuild.length) return;
    if (shiftKey) { void runBuild(); return; }
    const priced = builtCost > 1e-9;
    const builtUpkeep = priced ? boughtUpkeep(toBuild.filter((s) => s.built), priceOf, moneyState.value) : 0;
    ask.value = {
      text: t("crowdingPanel.buildAllAsk", {
        name: u.name,
        count: toBuild.length,
        priced,
        price: money(builtCost * 1e6),
        hasUpkeep: priced && builtUpkeep > 0,
        upkeep: money(builtUpkeep),
      }),
      yes: buildLabel,
      no: t("toolNotes.cancel"),
      run: () => void runBuild(),
    };
  };

  const onRemoveClick = (shiftKey: boolean) => {
    if (!toRemove.length) return;
    if (shiftKey) { void runRemove(); return; }
    ask.value = {
      text: t("crowdingPanel.removeAllAsk", {
        name: u.name,
        count: toRemove.length,
        built: anyRemoveBuilt,
      }),
      yes: t("crowdingPanel.removeAll"),
      no: t("toolNotes.cancel"),
      run: () => void runRemove(),
    };
  };

  const buildTip = toBuild.length
    ? [t("crowdingPanel.buildAllTip", { name: u.name, count: toBuild.length }),
       ...hover.warnings.map(({ name, text }) => t("tripText.labelValue", { label: name, value: text })),
       priceLines(toBuild, priceOf)].join("\n")
    : undefined;
  const removeTip = toRemove.length
    ? `${t("crowdingPanel.removeAllTip", { name: u.name, count: toRemove.length })}${anyRemoveBuilt ? `\n${t("crowdingPanel.noRefund")}` : ""}`
    : undefined;

  return (
    <>
      <div class="cp-sticky cp-upg-sticky">
        <div class="cp-upg-head">
          <span class="cp-upg-icon" aria-hidden="true"><Ic /></span>
          <span class="cp-upg-name">{u.name}</span>
        </div>
        <div class="cp-upg-bulk">
          <button
            ref={buildBtn}
            {...hover.events}
            type="button"
            class="btn text mini cp-bulk-btn"
            disabled={!toBuild.length}
            data-tip={buildTip}
            data-tip-muted={toBuild.length ? t("common.shiftSkip") : undefined}
            onClick={(e) => onBuildClick(e.shiftKey)}
            onAnimationEnd={() => buildBtn.current?.classList.remove("shake")}
          >
            {buildLabel}
            {builtCost > 1e-9 && <small class="cp-bulk-price"><Price dollars={builtCost * 1e6} /></small>}
          </button>
          <button
            ref={removeBtn}
            type="button"
            class={"btn icon cp-bulk-btn cp-bulk-remove" + (!toRemove.length ? " hidden" : "")}
            disabled={!toRemove.length}
            aria-hidden={!toRemove.length || undefined}
            tabIndex={!toRemove.length ? -1 : undefined}
            aria-label={t("crowdingPanel.removeAll")}
            data-tip={removeTip}
            data-tip-muted={toRemove.length ? t("common.shiftSkip") : undefined}
            onClick={(e) => onRemoveClick(e.shiftKey)}
            onAnimationEnd={() => removeBtn.current?.classList.remove("shake")}
          >
            <Icon.cross />
          </button>
        </div>
      </div>
      {shownCols.map((col, c) => {
        const s = col.loopClose ? null : col.station;
        const show = !!s && stateOf(s) !== "ineligible";
        return (
          <div key={`upg-${u.bit}-${c}`} class="cp-upg-cell">
            {show && s && (
              <UpgradeButton
                s={s}
                u={u}
                price={priceOf(s)}
                housed={housedSet.has(s.id)}
                passingState={passingStateOf(s)}
              />
            )}
          </div>
        );
      })}
      <div class="cp-gap" />
    </>
  );
}

/** Aligned upgrade matrix rows inside CrowdingPanel's `.cp-grid`. Renders nothing if no station on the line has any eligible upgrade. */
export function CrowdingUpgrades({ w, columns }: { w: WorldView; columns: UpgradeColumn[] }) {
  const shownCols: UpgradeColumn[] = columns.map((col) => ({
    loopClose: col.loopClose,
    station: col.station ? shownStation(col.station) : null,
  }));
  const uniqueStations = oneEach(
    shownCols.filter((c) => !c.loopClose && c.station).map((c) => c.station!),
  );
  const allNums = uniqueStations.map((s) => s.num);
  const numsKey = allNums.join(",");
  const housedSet = housedStationIds();

  // Base geometry eligibility (before passingBarred from sim price query) to skip unneeded queries on ferry/BRT/bus lines.
  const geoById = new Map<string, { oneTrack: boolean; housed: boolean }>();
  for (const s of uniqueStations) {
    geoById.set(stationNodes(s.id)[0], {
      oneTrack: oneTrackAny(s, w),
      housed: housedSet.has(s.id),
    });
  }
  const geoOf = (s: StationInput) =>
    geoById.get(stationNodes(s.id)[0]) ?? {
      oneTrack: oneTrackAny(s, w),
      housed: housedSet.has(s.id),
    };

  const mayNeed = (bit: number) =>
    uniqueStations.some((s) => upgradeCellState(s, bit, { ...geoOf(s), passingBarred: false }) !== "ineligible");

  const needTerm = allNums.length > 0 && mayNeed(UPGRADE.terminal);
  const needPark = allNums.length > 0 && mayNeed(UPGRADE.parkRide);
  const needWait = allNums.length > 0 && mayNeed(UPGRADE.waitingRoom);
  const needPass = allNums.length > 0 && mayNeed(UPGRADE.passing);

  const termCosts = useClockQuery(needTerm ? { what: "upgradeCosts", nodes: allNums, bit: UPGRADE.terminal } : null, [numsKey, w.version, needTerm], (d) => Array.from(d));
  const parkCosts = useClockQuery(needPark ? { what: "upgradeCosts", nodes: allNums, bit: UPGRADE.parkRide } : null, [numsKey, w.version, needPark], (d) => Array.from(d));
  const waitCosts = useClockQuery(needWait ? { what: "upgradeCosts", nodes: allNums, bit: UPGRADE.waitingRoom } : null, [numsKey, w.version, needWait], (d) => Array.from(d));
  const passCosts = useClockQuery(needPass ? { what: "upgradeCosts", nodes: allNums, bit: UPGRADE.passing } : null, [numsKey, w.version, needPass], (d) => Array.from(d));

  if (!uniqueStations.length) return null;

  const keyToIdx = new Map<string, number>();
  uniqueStations.forEach((s, idx) => keyToIdx.set(stationNodes(s.id)[0], idx));

  const costsByBit: Record<number, number[] | null> = {
    [UPGRADE.terminal]: termCosts,
    [UPGRADE.parkRide]: parkCosts,
    [UPGRADE.waitingRoom]: waitCosts,
  };

  const infoOf = (bit: number, s: StationInput): PassingInfo => {
    const idx = keyToIdx.get(stationNodes(s.id)[0]);
    if (bit === UPGRADE.passing) return passingFromBatchCosts(passCosts, idx ?? -1, uniqueStations.length);
    const p = costsByBit[bit]?.[idx ?? -1];
    return { ...NO_PASSING, price: Number.isFinite(p) ? p! : 0 };
  };
  const stateOf = (s: StationInput, bit: number): UpgradeCellState => {
    const { passingBarred, passingState } = infoOf(bit, s);
    return upgradeCellState(s, bit, { ...geoOf(s), passingBarred, passingState });
  };

  const visibleRows = UPGRADE_TEXT.filter((u) => uniqueStations.some((s) => stateOf(s, u.bit) !== "ineligible"));
  if (!visibleRows.length) return null;

  const isLoop = shownCols.some((c) => c.loopClose);
  const endStations = isLoop || !shownCols.length
    ? []
    : oneEach(
        [shownCols[0].station, shownCols[shownCols.length - 1].station].filter(
          (s): s is StationInput => !!s,
        ),
      );

  return (
    <>
      <div class="cp-sticky cp-upg-section">{t("crowdingPanel.upgradesHeading")}</div>
      <div class="cp-upg-rule" style={{ gridColumn: "2 / -1" }} />
      {visibleRows.map((u) => {
        const buildPool = u.bit === UPGRADE.terminal ? endStations : uniqueStations;
        const { toBuild, toRemove } = upgradeBulkLists(buildPool, uniqueStations, u.bit, (s) => stateOf(s, u.bit), passCosts);
        return (
          <UpgradeMatrixRow
            key={u.bit}
            u={u}
            shownCols={shownCols}
            toBuild={toBuild}
            toRemove={toRemove}
            stateOf={(s) => stateOf(s, u.bit)}
            priceOf={(s) => infoOf(u.bit, s).price}
            passingStateOf={(s) => infoOf(u.bit, s).passingState}
            housedSet={housedSet}
          />
        );
      })}
    </>
  );
}
