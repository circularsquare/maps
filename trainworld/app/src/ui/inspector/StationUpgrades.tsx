// The station panel's row of upgrades (T-1281): each icon a toggle, outlined when not built, dashed
// while in the blueprint, filled when built. On a built station a click pays at once, as the
// junction inspector's flyover does. The passage (the player's link, T-197) starts a pick of the
// other station instead; its passages are listed below the row.

import { millionsRange, money, perArea, roughDistance } from "../../game/format";
import { LINK_MAX_M } from "../../game/complexes";
import { BUILDING_PER_M2, offeredRectangle } from "../../game/buildings";
import { buildingDraft, buildingMembersById, buildingOf } from "../../game/buildingView";
import { complexOf } from "../../game/complexView";
import { groundScale } from "../../game/coords";
import { tool } from "../../game/ui";
import { t } from "../../i18n";
import { live } from "../../map/live";
import { cancelLink, linking, linksAmong, oneEach, startLink, stationNodes } from "../../game/links";
import type { StationInput } from "../../game/types";
import { hasUpgrade, PASSAGE_BASE, PASSAGE_PER_KM, UPGRADE, UPGRADE_BITS, UPGRADE_TEXT, upgradeUpkeep, type UpgradeText } from "../../game/upgrades";
import { moneyState } from "../../game/money";
import { edit, say, stationsById, world } from "../../game/world";
import { useClockQuery } from "../useClockQuery";
import { ahead } from "../../game/pending";
import { shownStation } from "../../map/stationAhead";

/** T-3922: the hover's price line and, once the money has come, its upkeep line under it. */
function priceLines(price: number): string {
  const m = moneyState.value, costs = t("stationUpgrades.costs", { price: money(price * 1e6) });
  return m ? `${costs}\n${t("common.upkeepDay", { amount: money(upgradeUpkeep(price, m)) })}` : costs;
}

const ICONS: Record<number, () => preact.JSX.Element> = {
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
/** Whether any of `ids` (`every`: each of them) is a station building's member. */
const housedText = () => t("stationUpgrades.housed");
function inBuilding(ids: readonly string[], every = false): boolean {
  const housed = new Set([...buildingMembersById.value.values()].flat());
  return every ? ids.every((id) => housed.has(id)) : ids.some((id) => housed.has(id));
}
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
  // T-2231: passing tracks work on double track only
  const double = !!world.value?.edges.some((e) => (e.a === s.num || e.b === s.num) && e.tracks === 2);
  // T-2308: a station building is its members' waiting room (T-2276), so one bought there adds nothing
  const housed = inBuilding([s.id]);
  const one = oneTrackAny(s);
  // T-4770: no passing tracks where a way already stops at two platforms (the sim prices them NaN)
  const priceOf = (bit: number) => prices?.[UPGRADE_BITS.indexOf(bit)] ?? 0;
  const barred = Number.isNaN(priceOf(UPGRADE.passing));
  return (
    <div class="upgrades" role="group" aria-label={t("stationUpgrades.group")}>
      {/* T-3332: a one-track station has no terminal and no passing tracks */}
      {/* T-3574: a tram stop takes the terminal and passing tracks as a rail station does; T-4247: and park and ride */}
      {/* T-4012: a BRT station has its waiting room built in, shown bought; a park and ride from an older save shows so it can be removed */}
      {UPGRADE_TEXT.filter((u) => (s.brt ? u.bit === UPGRADE.waitingRoom || (u.bit === UPGRADE.parkRide && hasUpgrade(s.upgrades, u.bit)) : (!s.tram && !s.port) || u.bit === UPGRADE.waitingRoom || (s.tram && !s.port && (u.bit === UPGRADE.terminal || u.bit === UPGRADE.passing || u.bit === UPGRADE.parkRide))) && (u.bit !== UPGRADE.passing || double || hasUpgrade(s.upgrades, u.bit))
        && !((one || (barred && u.bit === UPGRADE.passing)) && (u.bit === UPGRADE.terminal || u.bit === UPGRADE.passing) && !hasUpgrade(s.upgrades, u.bit))).map((u) => (
        <UpgradeButton s={s} u={u} price={Number.isNaN(priceOf(u.bit)) ? 0 : priceOf(u.bit)} housed={housed} />
      ))}
      {!s.port && <PassageButton s={s} />}
      {!s.tram && !s.port && !s.brt && <BuildingButton s={s} />}
    </div>
  );
}

/** T-3332, T-3964: a one-track stop node of the station: no terminal and no passing tracks for any (they are shared). */
function oneTrackAny(s: StationInput): boolean {
  const nodes = stationNodes(s.id), w = world.value;
  if (nodes.length < 2 || !w) return !!s.one;
  const byId = stationsById(w);
  return nodes.some((id) => byId.get(id)?.one);
}

/** One station's own upgrade as a toggle: build or add it, or take it away. */
function UpgradeButton({ s, u, price, housed = false }: { s: StationInput; u: UpgradeText; price: number; housed?: boolean }) {
  const on = hasUpgrade(s.upgrades, u.bit);
  const state = !on ? "" : s.built ? " on" : " planned";
  const act = on
    ? t(s.built ? "stationUpgrades.actBuilt" : "stationUpgrades.actPlanned")
    : t(s.built ? "stationUpgrades.actBuild" : "stationUpgrades.actAdd");
  const Ic = ICONS[u.bit];
  if (s.brt && u.bit === UPGRADE.waitingRoom) return (
    <button class={"btn icon upgrade" + " on"} aria-label={u.name} aria-pressed disabled data-tip={`${u.name}
${u.does(s.tram, !!s.port)}
${t("stationUpgrades.brtBuiltIn")}`}>
      <Ic />
    </button>
  );
  const toggle = async () => {
    // T-4146: the button and the cash at the click, from the price shown
    const a = await ahead({ cost: !on && s.built ? price : 0 }).send(() => edit({ op: "stationUpgrade", nodes: [s.num], bit: u.bit, on: !on }));
    if (!a.ok) return;
    if (!on) say(a.charge > 0 ? t("stationUpgrades.built", { name: u.name, station: s.name, price: money(a.charge * 1e6) }) : t("stationUpgrades.added", { name: u.name }));
    else if (s.built) say(t("stationUpgrades.removed", { name: u.name, station: s.name }));
  };
  if (u.bit === UPGRADE.waitingRoom && housed && !on) return (
    <button class="btn icon upgrade" aria-label={u.name} disabled data-tip={`${u.name}\n${u.does(s.tram, !!s.port)}\n${housedText()}`}>
      <Ic />
    </button>
  );
  return (
    <button class={"btn icon upgrade" + state} aria-label={u.name} aria-pressed={on}
      data-tip={`${u.name}\n${u.does(s.tram, !!s.port)}\n${priceLines(price)}\n${act}`}
      onClick={() => void toggle()}>
      <Ic />
    </button>
  );
}

/** T-3154: a station's terminal button in a complex's list, the one the station view has (a tram stop
 * or a port has none). */
export function TerminalButton({ s }: { s: StationInput }) {
  const u = UPGRADE_TEXT.find((x) => x.bit === UPGRADE.terminal)!;
  const prices = useClockQuery({ what: "upgradeCost", node: s.num }, [s.num, world.value?.version], (d) => Array.from(d));
  if (s.port || s.brt || (oneTrackAny(s) && !hasUpgrade(s.upgrades, UPGRADE.terminal))) return null;
  return <UpgradeButton s={s} u={u} price={prices?.[UPGRADE_BITS.indexOf(u.bit)] ?? 0} />;
}

/** T-2218: the station building tool, started on the complex's building, or on the smallest rectangle
 * round its boxes when it has none. */
function BuildingButton({ s }: { s: StationInput }) {
  const members = complexOf(s.id);
  const b = buildingOf(members);
  const d = buildingDraft.value;
  const drawing = tool.value === "building" && !!d && (b ? d.id === b.id : d.id === null);
  const state = drawing || b ? " on" : "";
  const tip = t("stationUpgrades.buildingTip", { price: perArea(BUILDING_PER_M2 * 1e6), upkeep: perArea(upgradeUpkeep(BUILDING_PER_M2, moneyState.value), true), act: drawing ? "stop" : b ? "built" : "new" });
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
  const priceOf = (list: StationInput[]) => list.reduce((a, x) => a + (costs?.[nums.indexOf(x.num)] ?? 0), 0);
  const have = st.filter((x) => hasUpgrade(x.upgrades, u.bit)), missing = st.filter((x) => !hasUpgrade(x.upgrades, u.bit));
  const all = missing.length === 0, built = st.some((x) => x.built), name = st[0]?.name ?? "", allTram = st.length > 0 && st.every((x) => x.tram);
  const state = !all ? "" : have.some((x) => x.built) ? " on" : " planned";
  const Ic = ICONS[u.bit];
  if (u.bit === UPGRADE.waitingRoom && !all && st.length && inBuilding(st.map((x) => x.id), true)) return (
    <button class="btn icon upgrade" aria-label={u.name} disabled data-tip={`${u.name}\n${u.doesAll!(allTram)}\n${housedText()}`}>
      <Ic />
    </button>
  );
  const cost = priceOf(all ? st : missing);
  const act = all
    ? built ? t("stationUpgrades.allBuilt", { count: st.length }) : t("stationUpgrades.actPlanned")
    : t("stationUpgrades.someAct", { some: have.length > 0, have: have.length, count: st.length, missing: missing.length, blueprint: !built });
  const click = async () => {
    const to = all ? st : missing;
    const a = await ahead({ cost: all ? 0 : priceOf(to.filter((x) => x.built)) }).send(() => edit({ op: "stationUpgrade", nodes: to.map((x) => x.num), bit: u.bit, on: !all }));
    if (!a.ok) return;
    if (!all) say(a.charge > 0 ? t("stationUpgrades.built", { name: u.name, station: name, price: money(a.charge * 1e6) }) : t("stationUpgrades.added", { name: u.name }));
    else if (built) say(t("stationUpgrades.removed", { name: u.name, station: name }));
  };
  return (
    <button class={"btn icon upgrade" + state} aria-label={u.name} aria-pressed={all}
      data-tip={`${u.name}\n${u.doesAll!(allTram)}\n${priceLines(cost)}\n${act}`} onClick={() => void click()}>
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
  const most = Math.round(PASSAGE_BASE + PASSAGE_PER_KM * LINK_MAX_M / 1000), m = moneyState.value;
  // T-3922: a range as `millionsRange` writes one
  const upkeep = `${money(upgradeUpkeep(PASSAGE_BASE, m))}-${money(upgradeUpkeep(most, m))}`; // i18n-ignore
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
