// The station panel's row of upgrades (T-1281): each icon a toggle, outlined when not built, dashed
// while in the blueprint, filled when built. On a built station a click pays at once, as the
// junction inspector's flyover does. The passage (the player's link, T-197) starts a pick of the
// other station instead; its passages are listed below the row.

import { useState } from "preact/hooks";
import { millionsRange, money, perArea, roughDistance, upkeepHereLines } from "../../game/format";
import { LINK_MAX_M } from "../../game/complexes";
import { BUILDING_PER_M2, offeredRectangle } from "../../game/buildings";
import { buildingDraft, buildingOf } from "../../game/buildingView";
import { complexOf } from "../../game/complexView";
import { groundScale } from "../../game/coords";
import { END_WHY, endingRuns, endWhys, endWhyText } from "../../game/endWhy";
import { tool } from "../../game/ui";
import { t } from "../../i18n";
import { live } from "../../map/live";
import { cancelLink, linking, linksAmong, oneEach, startLink, stationNodes } from "../../game/links";
import type { StationInput } from "../../game/types";
import { inBuilding, oneTrackAny, upgradeCellState } from "../../game/upgradeEligibility";
import { hasUpgrade, PASSAGE_BASE, PASSAGE_PER_KM, passingFromStationCost, UPGRADE, UPGRADE_BITS, UPGRADE_TEXT, upgradeUpkeep, type UpgradeText } from "../../game/upgrades";
import { moneyState } from "../../game/money";
import { boughtUpkeep, upkeepScaleAt } from "../../game/regionRules";
import { zoneCountry } from "../../game/cities";
import { stationZone } from "../../game/zonePlace";
import { stationVehicle, type Vehicle } from "../../game/vehicle";
import { edit, linesAt, say, stationsById, world } from "../../game/world";
import { useClockQuery } from "../useClockQuery";
import { ahead } from "../../game/pending";
import { shownStation } from "../../map/stationAhead";

type PriceOf = (s: StationInput) => number;
const priceOfAll = (list: readonly StationInput[], priceOf: PriceOf) => list.reduce((a, s) => a + priceOf(s), 0);
/** T-3922: the hover's price line for an upgrade at each of `list` and, once the money has come, its upkeep line under it. */
export function priceLines(list: readonly StationInput[], priceOf: PriceOf): string {
  const m = moneyState.value, costs = t("stationUpgrades.costs", { price: money(priceOfAll(list, priceOf) * 1e6) });
  return m ? `${costs}\n${t("common.upkeepDay", { amount: money(boughtUpkeep(list, priceOf, m)) })}` : costs;
}

export const UPGRADE_ICONS: Record<number, () => preact.JSX.Element> = {
  // two sidings running on past a platform's end
  [UPGRADE.terminal]: () => <svg viewBox="0 0 16 16"><path d="M1.5 6h6M1.5 10h6M7.5 6l3 1.5h4M7.5 10l3-1.5h4" /><path class="solid" d="M1.5 7h5v2h-5z" /></svg>,
  [UPGRADE.parkRide]: () => <svg viewBox="0 0 16 16"><path d="M5.5 13V3h3.5a3 3 0 010 6H5.5" /></svg>,
  // a bench under a roof
  [UPGRADE.waitingRoom]: () => <svg viewBox="0 0 16 16"><path d="M2 6l6-3.5L14 6M3.5 10.5h9M4.5 10.5v3M11.5 10.5v3M4.5 8h7" /></svg>,
  // a through track, and a track each side bowing out round the platforms and back
  [UPGRADE.passing]: () => <svg viewBox="0 0 16 16"><path d="M1 8h14M1 8c2.5 0 2.5-4 5-4h4c2.5 0 2.5 4 5 4M1 8c2.5 0 2.5 4 5 4h4c2.5 0 2.5-4 5-4" /></svg>,
};
// two platforms and the walkway between them
const PassageIcon = () => <svg viewBox="0 0 16 16"><path class="solid" d="M1.5 3.5h3v9h-3zM11.5 3.5h3v9h-3z" /><path d="M4.5 8h7" /></svg>;
const housedText = () => t("stationUpgrades.housed");
// a hall round a platform
const BuildingIcon =() => <svg viewBox="0 0 16 16"><path d="M1.5 3.5h13v9h-13z" /><path class="solid" d="M4 7h8v2H4z" /></svg>;

/** `members`: the complex's stations in complex view, where park and ride and the waiting room are
 * built for all of them at once as one shared facility (T-1528), and the passage. */
export function StationUpgrades({ s, members }: { s: StationInput; members?: string[] }) {
  // T-3964: a price is the whole station's, so it is asked again after any edit (a join or separate changes it with s unchanged)
  const prices = useClockQuery(members ? null : { what: "upgradeCost", node: s.num }, [s.num, world.value?.version], (d) => Array.from(d));
  if (members) return (
    <div class="upgrades" role="group" aria-label={t("stationUpgrades.complexGroup")}>
      {UPGRADE_TEXT.filter((u) => u.doesAll).map((u) => <ComplexUpgrade u={u} members={members} />)}
      <PassageButton s={s} />
      <BuildingButton s={s} />
    </div>
  );
  const w = world.value;
  // T-2308: a station building is its members' waiting room (T-2276), so one bought there adds nothing
  const housed = inBuilding([s.id]);
  const oneTrack = oneTrackAny(s, w);
  // T-3972: passing tracks only where the sim can lay them, where already laid (1 = planned, 2 = built), or greyed where
  // only the room to join the line is missing
  const passing = passingFromStationCost(prices);
  const priceOf = (bit: number) => (bit === UPGRADE.passing ? passing.price : prices?.[UPGRADE_BITS.indexOf(bit)] ?? 0);
  const noRoom = (bit: number) => bit === UPGRADE.passing && passing.noRoom;
  const ctx = { oneTrack, housed, passingBarred: passing.passingBarred, passingState: passing.passingState };
  return (
    <div class="upgrades" role="group" aria-label={t("stationUpgrades.group")}>
      {UPGRADE_TEXT.filter((u) => upgradeCellState(s, u.bit, ctx) !== "ineligible" || noRoom(u.bit)).map((u) => (
        <UpgradeButton s={s} u={u} price={priceOf(u.bit)} housed={housed} noRoom={noRoom(u.bit)} passingState={u.bit === UPGRADE.passing ? passing.passingState : 0} />
      ))}
      <PassageButton s={s} />
      {!s.tram && !s.port && !s.brt && <BuildingButton s={s} />}
    </div>
  );
}

/** Why the lines ending at `s` turn on one platform, 0 where one of them has no reason. */
function stationEndWhy(s: StationInput, preview?: Map<number, number[]>): number {
  const ids = stationNodes(s.id);
  const whys = ids.flatMap(linesAt).flatMap((line) =>
    endWhys(line, world.value?.lineStats[line.id], ids, preview ? preview.get(line.num) ?? [] : undefined));
  return whys.includes(0) ? 0 : Math.max(0, ...whys);
}

function noRoomText(s: StationInput, preview?: Map<number, number[]>) {
  return stationEndWhy(s, preview) === END_WHY.noRoom ? endWhyText(END_WHY.noRoom, stationVehicle(s)) : undefined;
}

export function useTerminalHover(stations: StationInput[]) {
  const w = world.value;
  const nodes = stations.map((s) => s.num);
  const key = nodes.join(",");
  const [asked, setAsked] = useState<{ key: string; version: number } | null>(null);
  const current = asked?.key === key && asked.version === w?.version;
  const ask = () => {
    if (w && !current) setAsked({ key, version: w.version });
  };
  const lines = new Set<number>();
  if (current) for (const s of stations) {
    const ids = stationNodes(s.id);
    for (const line of ids.flatMap(linesAt)) {
      if (endingRuns(line, w?.lineStats[line.id], ids).length) lines.add(line.num);
    }
  }
  const preview = useClockQuery(lines.size ? { what: "terminalWhys", nodes, lines: [...lines] } : null,
    [key, w?.version, [...lines].join(",")], (data) => {
      const rows = new Map<number, number[]>();
      for (let i = 0; i < data.length; i += 3) rows.set(data[i], [data[i + 1], data[i + 2]]);
      return rows;
    }, true);
  const warnings = preview ? stations.flatMap((s) => {
    const text = noRoomText(s, preview);
    return text ? [{ name: s.name, text }] : [];
  }) : [];
  return { events: stations.length ? { onPointerEnter: ask, onPointerMove: ask } : {}, warnings };
}

/** `stationEndWhy` of a station with a terminal, as text; none while the sim has yet to count the terminal. */
function terminalWhy(s: StationInput): string | undefined {
  const why = stationEndWhy(s);
  return why === END_WHY.noTerminal ? undefined : endWhyText(why, stationVehicle(s));
}

/** One station's own upgrade as a toggle: build or add it, or take it away. */
export function UpgradeButton({ s, u, price, housed = false, noRoom = false, passingState = 0 }: { s: StationInput; u: UpgradeText; price: number; housed?: boolean; noRoom?: boolean; passingState?: number }) {
  const track = u.bit === UPGRADE.passing;
  const on = track ? passingState > 0 : hasUpgrade(s.upgrades, u.bit);
  const hover = useTerminalHover(!on && u.bit === UPGRADE.terminal ? [s] : []);
  const state = !on ? "" : (track ? passingState === 2 : s.built) ? " on" : " planned";
  const act = on
    ? t(s.built ? "stationUpgrades.actBuilt" : "stationUpgrades.actPlanned")
    : t(!track && s.built ? "stationUpgrades.actBuild" : "stationUpgrades.actAdd");
  const Ic = UPGRADE_ICONS[u.bit];
  if (track && passingState > 0) return (
    <button class={"btn icon upgrade" + state} aria-label={u.name} aria-pressed disabled
      data-tip={`${u.name}\n${u.does(stationVehicle(s))}`}>
      <Ic />
    </button>
  );
  if (s.brt && u.bit === UPGRADE.waitingRoom) return (
    <button class={"btn icon upgrade" + " on"} aria-label={u.name} aria-pressed disabled data-tip={`${u.name}
${u.does(stationVehicle(s))}
${t("stationUpgrades.brtBuiltIn")}`}>
      <Ic />
    </button>
  );
  if (noRoom) return (
    <button class="btn icon upgrade" aria-label={u.name} disabled data-tip={`${u.name}\n${t("issues.passingHere")}`}>
      <Ic />
    </button>
  );
  const toggle = async () => {
    // T-4146: the button and the cash at the click, from the price shown; T-3972: passing tracks are track, laid in the
    // blueprint and paid at Construct
    const a = await ahead({ cost: !on && s.built && !track ? price : 0 }).send(() => edit({ op: "stationUpgrade", nodes: [s.num], bit: u.bit, on: !on }));
    if (!a.ok) return;
    if (!on) {
      const done = a.charge > 0 && !track ? t("stationUpgrades.built", { name: u.name, station: s.name, price: money(a.charge * 1e6) }) : t("stationUpgrades.added", { name: u.name });
      const warning = u.bit === UPGRADE.terminal && noRoomText(s);
      say(warning ? `${done} ${warning}` : done);
    } else if (s.built) say(t("stationUpgrades.removed", { name: u.name, station: s.name }));
  };
  if (u.bit === UPGRADE.waitingRoom && housed && !on) return (
    <button class="btn icon upgrade" aria-label={u.name} disabled data-tip={`${u.name}\n${u.does(stationVehicle(s))}\n${housedText()}`}>
      <Ic />
    </button>
  );
  const description = hover.warnings[0]?.text || (on && u.bit === UPGRADE.terminal && terminalWhy(s)) || u.does(stationVehicle(s));
  return (
    <button class={"btn icon upgrade" + state} aria-label={u.name} aria-pressed={on}
      {...hover.events}
      data-tip={`${u.name}\n${description}\n${priceLines([s], () => price)}\n${act}`}
      onClick={() => void toggle()}>
      <Ic />
    </button>
  );
}

/** T-3154: a station's terminal button in a complex's list, the one the station view has (a tram stop
 * or a port has none). */
export function TerminalButton({ s }: { s: StationInput }) {
  const u = UPGRADE_TEXT.find((x) => x.bit === UPGRADE.terminal)!;
  const prices = useClockQuery({ what: "upgradeCosts", nodes: [s.num], bit: UPGRADE.terminal }, [s.num, world.value?.version], (d) => Array.from(d));
  if (upgradeCellState(s, UPGRADE.terminal, { oneTrack: oneTrackAny(s, world.value), housed: false, passingBarred: false }) === "ineligible") return null;
  return <UpgradeButton s={s} u={u} price={prices?.[0] ?? 0} />;
}

/** T-2218: the station building tool, started on the complex's building, or on the smallest rectangle
 * round its boxes when it has none. */
function BuildingButton({ s }: { s: StationInput }) {
  const members = complexOf(s.id);
  const b = buildingOf(members);
  const d = buildingDraft.value;
  const drawing = tool.value === "building" && !!d && (b ? d.id === b.id : d.id === null);
  const state = drawing || b ? " on" : "";
  const lines = t("stationUpgrades.buildingTip", { price: perArea(BUILDING_PER_M2 * 1e6), upkeep: perArea(upgradeUpkeep(BUILDING_PER_M2, moneyState.value, 1), true), act: drawing ? "stop" : b ? "built" : "new" }).split("\n");
  // under the upkeep, above what a click does
  lines.splice(-1, 0, ...upkeepHereLines([zoneCountry(stationZone(s))]));
  const tip = lines.join("\n");
  const click = () => {
    if (drawing) return live.tools?.exit();
    const w = world.peek();
    if (!w || !live.tools) return;
    if (b) return live.tools.building.begin(b.corners, b.id, s.id);
    const byId = stationsById(w);
    const rect = offeredRectangle(members.map((id) => byId.get(id)).filter((x): x is StationInput => !!x), groundScale);
    live.tools.building.begin(rect, null, s.id);
  };
  return (
    <button class={"btn icon upgrade" + state} aria-label={t("stationUpgrades.building")} aria-pressed={drawing} data-tip={tip} onClick={click}>
      <BuildingIcon />
    </button>
  );
}

/** Park and ride or the waiting room for a whole complex (T-1528): on at every station or none, one
 * station's own price (a joined station's is every stop node's) at each station that has none yet; a complex where only some
 * have it shows as not built, and a click builds it at the rest. */
function ComplexUpgrade({ u, members }: { u: UpgradeText; members: string[] }) {
  const w = world.value;
  const byId = w ? stationsById(w) : new Map<string, StationInput>();
  // T-4012: a BRT station's waiting room is built in, so it is no part of the count
  // T-3964: a joined station once (its price is every stop node's)
  const st = oneEach(members.map((id) => byId.get(id)).filter((x): x is StationInput => !!x && !(x.brt && u.bit === UPGRADE.waitingRoom)).map(shownStation));
  const nums = st.map((x) => x.num);
  const costs = useClockQuery({ what: "upgradeCosts", nodes: nums, bit: u.bit }, [nums.join(","), w?.version], (d) => Array.from(d));
  const priceOf = (x: StationInput) => costs?.[nums.indexOf(x.num)] ?? 0;
  const have = st.filter((x) => hasUpgrade(x.upgrades, u.bit)), missing = st.filter((x) => !hasUpgrade(x.upgrades, u.bit));
  const all = missing.length === 0, built = st.some((x) => x.built), name = st[0]?.name ?? "";
  const vehicle: Vehicle = st.length > 0 && st.every((x) => stationVehicle(x) === "tram") ? "tram" : st.length > 0 && st.every((x) => stationVehicle(x) === "cabin") ? "cabin" : "train";
  const state = !all ? "" : have.some((x) => x.built) ? " on" : " planned";
  const Ic = UPGRADE_ICONS[u.bit];
  if (u.bit === UPGRADE.waitingRoom && !all && st.length && inBuilding(st.map((x) => x.id), true)) return (
    <button class="btn icon upgrade" aria-label={u.name} disabled data-tip={`${u.name}\n${u.doesAll!(vehicle)}\n${housedText()}`}>
      <Ic />
    </button>
  );
  const act = all
    ? built ? t("stationUpgrades.allBuilt", { count: st.length }) : t("stationUpgrades.actPlanned")
    : t("stationUpgrades.someAct", { some: have.length > 0, have: have.length, count: st.length, missing: missing.length, blueprint: !built });
  const click = async () => {
    const to = all ? st : missing;
    const a = await ahead({ cost: all ? 0 : priceOfAll(to.filter((x) => x.built), priceOf) }).send(() => edit({ op: "stationUpgrade", nodes: to.map((x) => x.num), bit: u.bit, on: !all }));
    if (!a.ok) return;
    if (!all) say(a.charge > 0 ? t("stationUpgrades.built", { name: u.name, station: name, price: money(a.charge * 1e6) }) : t("stationUpgrades.added", { name: u.name }));
    else if (built) say(t("stationUpgrades.removed", { name: u.name, station: name }));
  };
  return (
    <button class={"btn icon upgrade" + state} aria-label={u.name} aria-pressed={all}
      data-tip={`${u.name}\n${u.doesAll!(vehicle)}\n${priceLines(all ? st : missing, priceOf)}\n${act}`} onClick={() => void click()}>
      <Ic />
    </button>
  );
}

function PassageButton({ s }: { s: StationInput }) {
  const picking = linking.value === s.id;
  const w = world.value;
  const byId = w ? stationsById(w) : new Map<string, StationInput>();
  const pairs = linksAmong([s.id]);
  const built = pairs.some(([a, b]) => byId.get(a)?.built && byId.get(b)?.built);
  const state = picking ? " on" : built ? " on" : pairs.length ? " planned" : "";
  const most = Math.round(PASSAGE_BASE + PASSAGE_PER_KM * LINK_MAX_M / 1000), m = moneyState.value, scale = upkeepScaleAt(stationZone(s));
  // T-3922: a range as `millionsRange` writes one
  const upkeep = `${money(upgradeUpkeep(PASSAGE_BASE, m, scale))}-${money(upgradeUpkeep(most, m, scale))}`; // i18n-ignore
  const lines = t("stationUpgrades.passageTip", { distance: roughDistance(LINK_MAX_M), range: millionsRange(PASSAGE_BASE, most), upkeep, picking }).split("\n");
  // T-4079: at a BRT station a transfer with no passage takes a minute more (sim demand `CONNECTION_MIN`), said after what it does
  if (s.brt) lines.splice(2, 0, t("stationUpgrades.passageSaves"));
  const tip = lines.join("\n");
  return (
    <button class={"btn icon upgrade" + state} aria-label={t("stationUpgrades.passage")} aria-pressed={picking} data-tip={tip}
      onClick={() => (picking ? cancelLink() : startLink(s.id))}>
      <PassageIcon />
    </button>
  );
}
