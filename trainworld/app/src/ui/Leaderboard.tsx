// T-973: the leaderboards, a centred modal opened by the trophy at the top of the Cities tab, beside
// the achievements (`LeaderboardButton`, T-2179). Points (Anita, 2026-10-23), or with the Points / Profit switch (T-3879,
// T-3885) weekday profit, on the same places: the world board, continents (`continent_<id>`), countries (`country_<cc>`),
// named regions (`region_<realm>`), and cities (`points_<city>`), this game's places first. The top 50, the player's own
// row under them when lower, and at the bottom Sign in to be listed, a name with Join, or Leave the leaderboards. Each
// person once per board, with their best normal game there at its current figures (T-3248; shonei-server's trainworld.go).

import { FindInput } from "./FindInput";
import { useEffect, useMemo, useState } from "preact/hooks";
import { normalise } from "../game/search";
import { tPlace } from "../i18n/places";
import { findStart } from "./NewGame";
import { CITIES, cityById, zoneCountry } from "../game/cities";
import { ALL_COUNTRIES, REGION_REALMS, isRegionRealm, realmName, regionOf } from "../game/realms";
import { CONTINENT_IDS, continentEnglishName, continentId, continentIdLabel, continentOf, type ContinentId } from "../game/continents";
import { accountConfig, accountId, accountOpen,accountState, boardSetting, boards, boardsOpen, fetchBoards, scoresRefused, session, setBoard, type BoardRow } from "../game/account";
import { BETA_BUILD } from "../game/trackBuild";
import { exact, money, moneyExact } from "../game/format";
import { language, t, tCountry } from "../i18n";
import { countryName } from "../i18n/intl";
import { moneyState } from "../game/money";
import { POINTS_PER_KM, POINTS_PER_TRIP, pointsScore, pointsShort } from "../game/points";
import { Modal } from "./Modal";
import { CommunityButton } from "./Community";
import { Named } from "./Flag";
import { Icon, Segmented } from "./widgets";
import { composing } from "../game/keys";

export const WORLD = "points";
export const COUNTRY = "country_";
/** T-3132, T-4332: region places, `region_<realm id>` (the server's key too) */
export const REGION = "region_";
/** T-4332: continent places, `continent_<id>` (the server's key too) */
export const CONTINENT = "continent_";
/** T-3879, T-3885, T-4332: the weekday profit boards, one beside each points board */
export const PROFIT = "profit";
const isProfit = (key: string) => key === PROFIT || key.startsWith(PROFIT + "_");
/** a place's profit board, from its points key (the world, a continent, a country, a region or a city) */
const profitOf = (place: string) =>
  place === WORLD ? PROFIT : place.startsWith(WORLD + "_") ? PROFIT + place.slice(WORLD.length) : `${PROFIT}_${place}`;
/** a board's place, as its points key */
const placeOf = (key: string) => {
  if (!isProfit(key)) return key;
  if (key === PROFIT) return WORLD;
  const rest = key.slice(PROFIT.length + 1);
  return rest.startsWith(COUNTRY) || rest.startsWith(REGION) || rest.startsWith(CONTINENT) ? rest : `${WORLD}_${rest}`;
};
const cityName = (id: string) => CITIES.find((c) => c.id === id)?.name ?? id;
const collate = new Intl.Collator(undefined, { sensitivity: "base" }).compare;

const continentOfZone = (id: string): ContinentId | null => {
  const c = cityById(id);
  if (!c?.country) return null;
  const cont = continentOf(c.country, c.center[0], c.center[1]);
  return cont ? continentId(cont) : null;
};

function Row({ r, board, mine }: { r: BoardRow; board: string; mine: boolean }) {
  return <li class={mine ? "me" : ""}>
    <span class="lb-rank num">{r.rank}</span>
    <span class="lb-name"><Named name={r.name} flag={r.flag} /></span>
    {isProfit(board)
      ? <span class="lb-value num" data-tip={t("leaderboard.profitTip", { money: moneyExact(r.value) })}>{money(r.value)}</span>
      : <span class="lb-value num" data-tip={t("leaderboard.valueTip", { points: exact(r.value), world: board === WORLD, city: board === WORLD ? "" : boardLabel(board) }) + "\n" + t("leaderboard.pointsRule", { trip: POINTS_PER_TRIP, km: POINTS_PER_KM })}>{t("leaderboard.value", { points: pointsShort(r.value) })}</span>}
  </li>;
}

/** `top`: the way in (sign in, or a name with Join) above the boards, so players see they can join; the foot holds Leave. */
function Join({ top }: { top?: boolean }) {
  const b = boardSetting.value;
  const joined = !!session.value && !!b?.on;
  const [name, setName] = useState(b?.name ?? "");
  const [msg, setMsg] = useState("");
  const run = (f: () => Promise<unknown>) => { setMsg(""); f().then(() => fetchBoards()).catch((e) => setMsg(e.message)); };
  useEffect(() => { if (b?.name) setName(b.name); }, [b?.name]);
  if (!!top === joined) return null;
  return <div class={top ? "lb-foot lb-join" : "lb-foot"}>
    {moneyState.value?.mode === "sandbox" && <p class="small muted">{t("leaderboard.sandbox")}</p>}
    {moneyState.value?.mode !== "sandbox" && moneyState.value?.modded && <p class="small muted">{t("leaderboard.modded")}</p>}
    {!moneyState.value?.modded && moneyState.value?.mode !== "sandbox" && BETA_BUILD && <p class="small muted">{t("leaderboard.beta")}</p>}
    {!moneyState.value?.modded && moneyState.value?.mode !== "sandbox" && !BETA_BUILD && scoresRefused.value && <p class="small muted">{t("leaderboard.unpublished")}</p>}
    {!session.value
      ? <button class="btn text" onClick={() => { boardsOpen.value = false; accountOpen.value = true; }}>{t("leaderboard.signIn")}</button>
      : b?.on
        ? <button class="btn text" onClick={() => run(() => setBoard(false))}>{t("leaderboard.leave")}</button>
        : <form class="acct-row" onSubmit={(e) => { e.preventDefault(); if (name.trim()) run(() => setBoard(true, name)); }}>
          <input maxLength={24} placeholder={t("leaderboard.name")} aria-label={t("leaderboard.name")} value={name} onInput={(e) => setName((e.target as HTMLInputElement).value)} />
          <button class="btn text acct-go" type="submit">{t("leaderboard.join")}</button>
        </form>}
    {msg && <p class="acct-msg">{msg}</p>}
  </div>;
}

const MAX_SHOWN = 8;
const shownName = (id: string) => tPlace(id, cityName(id));
const countryLabel = (cc: string) => tCountry(cc.toUpperCase());
/** T-3116: a country board is named for the country, in the player's language or in English. */
const countryHit = (cc: string, q: string) => wordHit([countryLabel(cc), countryName("en", cc.toUpperCase())], q);
/** T-4332: a continent board matches in the player's language or in English. */
const continentHit = (id: string, q: string) => wordHit([continentIdLabel(id), continentEnglishName(id)], q);
/** a name matches a typed query at the start of any of its words */
const wordHit = (names: string[], q: string) => names.some((n) => ` ${normalise(n)}`.includes(` ${normalise(q)}`));
/** Picker places beyond cities and countries (T-3132: regions; T-4332: continents), each with its name. */
export interface MorePlaces { continents?: string[]; regions?: string[]; findContinents?: string[]; findCountries?: string[]; findRegions?: string[]; regionName?: (id: string) => string }
const boardLabel = (key: string, more?: MorePlaces) =>
  key === WORLD ? t("leaderboard.world")
    : key.startsWith(CONTINENT) ? continentIdLabel(key.slice(CONTINENT.length))
    : key.startsWith(COUNTRY) ? countryLabel(key.slice(COUNTRY.length))
    : key.startsWith(REGION) ? (more?.regionName ?? realmName)(key.slice(REGION.length))
    : shownName(key.slice(WORLD.length + 1));

/** T-2813: the board picker works as the new game's city search does: type, and every matching
 * board is listed (arrows and Enter to choose); with nothing typed it lists the world and this game's places. `onPick`: Community's, in place of loading that board.
 * `more` (Community T-3132, Leaderboards T-4332): continents and regions offered like `countries`, and places found when typed. */
export function CityPick({ boardKey, mine, all, countries, more, onPick }: { boardKey: string; mine: string[]; all: ReadonlySet<string>; countries?: string[]; more?: MorePlaces; onPick?: (key: string) => void }) {
  const [text, setText] = useState<string | null>(null);
  const [cursor, setCursor] = useState(0);
  const current = boardLabel(boardKey, more);
  const q = text?.trim() ?? "";
  const items = useMemo(() => {
    if (text === null) return [];
    const world = { key: WORLD, label: t("leaderboard.world"), sub: "" };
    const city = (id: string) => ({ key: `${WORLD}_${id}`, label: shownName(id), sub: "" });
    const country = (cc: string) => ({ key: COUNTRY + cc, label: countryLabel(cc), sub: "" });
    const regionName = more?.regionName ?? realmName;
    const region = (id: string) => ({ key: REGION + id, label: regionName(id), sub: "" });
    const continent = (id: string) => ({ key: CONTINENT + id, label: continentIdLabel(id), sub: "" });
    const conts0 = (more?.continents ?? []).slice(0, 2).map(continent);
    const lands0 = (countries ?? []).slice(0, 2).map(country);
    const near = (more?.regions ?? []).slice(0, 2).map(region);
    const top = [world, ...conts0, ...lands0, ...near];
    if (!q) return [...top, ...mine.slice(0, Math.max(0, MAX_SHOWN - top.length)).map(city)];
    const hits = findStart(q, all).map(({ city: c, matched }) => ({ key: `${WORLD}_${c.id}`, label: shownName(c.id), sub: matched ? t("newGame.matched", { alias: matched }) : "" }));
    const conts = [...new Set([...(more?.continents ?? []), ...(more?.findContinents ?? [])])].filter((id) => continentHit(id, q)).sort((a, b) => collate(continentIdLabel(a), continentIdLabel(b))).map(continent);
    const lands = [...new Set([...(countries ?? []), ...(more?.findCountries ?? [])])].filter((cc) => countryHit(cc, q)).sort((a, b) => collate(countryLabel(a), countryLabel(b))).map(country);
    const areas = [...new Set([...(more?.regions ?? []), ...(more?.findRegions ?? [])])].filter((id) => wordHit([regionName(id)], q)).sort((a, b) => collate(regionName(a), regionName(b))).map(region);
    return (normalise(t("leaderboard.world")).startsWith(normalise(q)) ? [world] : []).concat(conts, lands, areas, hits).slice(0, MAX_SHOWN);
  }, [text, mine, all, countries, more, language.value]);
  const pick = (key: string) => { setText(null); if (onPick) onPick(key); else void fetchBoards(key); (document.activeElement as HTMLElement | null)?.blur(); };
  return <div class="lb-find">
    <FindInput type="text" class="new-game-find lb-pick" showClear={!!text} onClear={() => { setText(""); setCursor(0); }} aria-label={t("leaderboard.pick")} placeholder={t("newGame.findCity")} maxLength={60}
      value={text ?? current}
      onFocus={(e) => { setText(""); setCursor(0); (e.target as HTMLInputElement).select(); }}
      onBlur={() => setText(null)}
      onInput={(e) => { setText((e.target as HTMLInputElement).value); setCursor(0); }}
      onKeyDown={(e) => {
        if (composing(e)) return;
        if (e.key === "ArrowDown" && items.length) { e.preventDefault(); setCursor((cursor + 1) % items.length); }
        else if (e.key === "ArrowUp" && items.length) { e.preventDefault(); setCursor((cursor + items.length - 1) % items.length); }
        else if (e.key === "Enter" && items.length) { e.preventDefault(); pick(items[Math.min(cursor, items.length - 1)].key); }
        else if (e.key === "Escape" && text !== null) { e.preventDefault(); e.stopPropagation(); setText(null); (e.target as HTMLInputElement).blur(); }
      }} />
    {items.length > 0 && <ul class="new-game-hits lb-hits" role="listbox">
      {items.map((it, i) => (
        <li role="option" aria-selected={i === cursor} class={i === cursor ? "on" : ""} onMouseDown={(e) => { e.preventDefault(); pick(it.key); }}>
          <span>{it.label}{it.sub && <span class="muted small">{it.sub}</span>}</span>
        </li>
      ))}
    </ul>}
  </div>;
}

function Boards() {
  const st = boards.value;
  useEffect(() => { if (!st.at || Date.now() - st.at > 60_000) void fetchBoards(); }, [st.at]);
  // T-3879: Profit only on a server that has its board
  const profitOn = accountConfig.value?.trainworldProfit === true;
  const key = st.key, d = st.data && st.data.board === key ? st.data : null;
  const profit = isProfit(key), place = placeOf(key);
  // the places with rows on either kind of board, as points keys
  const listed = Object.keys(st.list).map(placeOf);
  // T-4332: region and continent boards only on a server that supports them (config flag or listed keys)
  const regionBoardsOn = accountConfig.value?.trainworldRegionBoards === true || listed.some((k) => k.startsWith(REGION) || k.startsWith(CONTINENT));
  // this game's cities, its most points first; then every other city with a board
  const mine = [...pointsScore.value].filter(([id, v]) => id && v > 0).sort((a, b) => b[1] - a[1]).map(([id]) => id);
  const others = [...new Set(listed.filter((k) => k.startsWith(WORLD + "_")).map((k) => k.slice(WORLD.length + 1)))]
    .filter((id) => !mine.includes(id)).sort((a, b) => collate(cityName(a), cityName(b)));
  const myLands = [...new Set(mine.map((id) => zoneCountry(id)?.toLowerCase() ?? "").filter(Boolean))];
  const listedLands = [...new Set(listed.filter((k) => k.startsWith(COUNTRY)).map((k) => k.slice(COUNTRY.length)))];
  const myRegions = [...new Set(mine.map(regionOf).filter((r): r is string => !!r))];
  const listedRegions = [...new Set(listed.filter((k) => k.startsWith(REGION)).map((k) => k.slice(REGION.length)))].filter(isRegionRealm);
  const myContinents = [...new Set(mine.map(continentOfZone).filter((c): c is ContinentId => !!c))];
  const listedContinents = [...new Set(listed.filter((k) => k.startsWith(CONTINENT)).map((k) => k.slice(CONTINENT.length)))];
  const more: MorePlaces = {
    findCountries: [...ALL_COUNTRIES, ...listedLands],
    ...(regionBoardsOn ? {
      continents: myContinents.length ? myContinents : listedContinents,
      regions: myRegions.length ? myRegions : listedRegions,
      findContinents: [...CONTINENT_IDS],
      findRegions: [...REGION_REALMS],
      regionName: realmName,
    } : {}),
  };
  const meIn = d?.me && d.rows.some((r) => r.rank === d.me!.rank && r.name === d.me!.name);
  return <>
    <Join top />
    {profitOn && <div class="lb-kind">
      <Segmented<boolean> options={[[false, t("leaderboard.boardPoints")], [true, t("leaderboard.boardProfit")]]} value={profit}
        onChange={(v) => void fetchBoards(v ? profitOf(place) : place)} />
    </div>}
    <CityPick boardKey={place} mine={mine} all={new Set([...mine, ...others])} countries={myLands.length ? myLands : listedLands} more={more} onPick={profit ? (k) => void fetchBoards(profitOf(k)) : undefined} />
    {!d ? <p class="small muted">{st.error || t("leaderboard.loading")}</p>
      : <ol class="lb-rows">
        {d.rows.length === 0 && <li class="muted">{t("leaderboard.nobody")}</li>}
        {d.rows.map((r) => <Row r={r} board={key} mine={!!meIn && r.rank === d.me!.rank && r.name === d.me!.name} />)}
        {d.me && !meIn && <><li class="lb-gap" /><Row r={d.me} board={key} mine /></>}
      </ol>}
    {st.error && d && <p class="acct-msg">{st.error}</p>}
    <Join />
  </>;
}

export function Leaderboard() {
  const open = boardsOpen.value;
  return <Modal open={open} onClose={() => (boardsOpen.value = false)} title={t("leaderboard.title")} cls="acct-panel lb-panel" head={<CommunityButton />}>
    {open && <Boards key={accountId.value} />}
  </Modal>;
}

/** The trophy beside the achievements; nothing until accounts are on. */
export function LeaderboardButton() {
  if (accountState.value !== "on") return null;
  return <button class="btn icon lb-open" data-tip={t("leaderboard.title")} aria-label={t("leaderboard.title")}
    onClick={(e) => { e.stopPropagation(); boardsOpen.value = true; }}><Icon.trophy /></button>;
}
