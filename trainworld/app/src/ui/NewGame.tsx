// T-728: the new game sheet, shared by the start menu and the saves panel. Normal or sandbox, then
// where to start: one of five suggested cities or the player's location (T-1132), any registry city
// or zone found by name, or the world map. In a sandbox, the player can start from real networks (T-731).

import { FindInput } from "./FindInput";
import { Icon } from "../map/icons";
import type { ComponentChildren, RefObject } from "preact";
import { signal } from "@preact/signals";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { CITIES, cityById, isCity, zonesTouching, ZONE_REACH_M, type City, type CityId } from "../game/cities";
import { zoneHolding } from "../game/realms";
import { cityMatch, matchScore, normalise } from "../game/search";
import type { GameMode, NewGameSpec, RealNames, RealPart } from "../workers/saveFile";
import { letterOf } from "../game/lineLetter";
import { dataUrl } from "../game/dataBase";
import { display } from "../game/ui";
import { startTier } from "../game/startDifficulty";
import { newGameEnd, setStartAt } from "./locate";
import { language, t, tCountry } from "../i18n";
import { tPlace } from "../i18n/places";
import { REAL_STARTS, countryAlone, partsOf, pickNames, type RealPick } from "../game/realStarts";
import { RealNetworks } from "./RealNetworks";
import { patientFetch } from "../workers/patientFetch";
import { FetchLine } from "../workers/fetchLine";
import { startRightHand } from "../game/runningSide";
import { homeCountry } from "../game/flags";
import { readMod, modEntries, type ModSettings } from "../game/modSettings";
import { composing } from "../game/keys";

/** The suggested starts (T-728), easy starts (T-2690); Guangzhou for Toronto, for a start outside the West with
 * many cities near it (Anita, 2026-11-06). */
const START_CITIES = ["nyc", "lon", "par", "gua", "tyo"];
const MAX_HITS = 8;

function countryOf(c: City): string {
  const code = c.country;
  return code ? tCountry(code) : "";
}

/** A city's name in the current language (T-2681); zones keep theirs. */
const shown = (c: City) => tPlace(c.id, c.name);

/** Registry cities and zones with a word of their name or of an alias starting with the text,
 * ignoring case and accents ("hague" finds Rotterdam through The Hague, T-825): best match first
 * (search.ts cityMatch): an exact match first, then by name before by alias, then biggest. */
export function findStart(text: string, within?: ReadonlySet<string>): { city: City; matched?: string }[] {
  const q = normalise(text);
  if (!q) return [];
  return CITIES.filter((c) => !within || within.has(c.id)).flatMap((city) => {
    const own = shown(city);
    // a name in Japanese or Chinese is found as the Latin name is
    const loc = own !== city.name ? matchScore(normalise(own), q) : -1;
    const latin = cityMatch(city, q);
    const m = loc >= 0 && (!latin || loc <= latin.score) ? { score: loc, matched: undefined } : latin;
    // an exact name first; any other word start ranks by size, so "hague" finds Rotterdam before Haguenau's Bas-Rhin
    return m && m.score <= 2 ? [{ city, matched: m.matched, score: m.score ? 1 : 0 }] : [];
  })
    .sort((a, b) => a.score - b.score || Number(!!a.matched) - Number(!!b.matched) || (b.city.localTrips ?? 0) - (a.city.localTrips ?? 0))
    .slice(0, MAX_HITS);
}

/** T-2690: a search result's start tier, in light text after its name. */
function TierWord({ id }: { id: string }) {
  const tier = startTier(id);
  return <span class="new-game-tier muted small" style={{ marginLeft: "0.6em" }} data-tier={tier}>{t("newGame.tier", { tier })}</span>;
}

/** The world map centred on a location no zone is near: the continent round it in view. */
const LOCATED_WORLD_ZOOM = 4;
/** How long the location button waits for the browser before it says the location is unavailable. */
const LOCATE_WAIT_MS = 15_000;
/** Only where the browser can give a location (it asks the player itself). */
const CAN_LOCATE = typeof navigator !== "undefined" && "geolocation" in navigator && window.isSecureContext;

/** T-1132: the zone a start from (lon, lat) goes to: the one whose coarse outline holds it, else the
 * nearest by centre of those whose box comes within `ZONE_REACH_M` (the view's own reach, T-318);
 * null farther out, which starts on the map centred there. */
export function zoneForLocation(lon: number, lat: number): string | null {
  const held = zoneHolding(lon, lat);
  if (held) return held;
  const k = Math.cos((lat * Math.PI) / 180);
  let best: City | null = null, bd = Infinity;
  for (const c of zonesTouching(lon, lat, lon, lat, ZONE_REACH_M)) {
    const d = ((c.center[0] - lon) * k) ** 2 + (c.center[1] - lat) ** 2;
    if (d < bd) { bd = d; best = c; }
  }
  return best?.id ?? null;
}

/** CSS px kept below the sheet for the search's list: MAX_HITS rows and its border. */
const LIST_ROOM = MAX_HITS * 24 + 8;
/** the least gap kept between the pinned box and the window's top and bottom, CSS px */
const PIN_MARGIN = 16;

/** The saves dialog needs room to grow downward as search results arrive. The start menu
 * already has a fixed top below the logo. */
function usePinnedTop(sheet: RefObject<HTMLElement | null>) {
  useLayoutEffect(() => {
    const box = sheet.current?.closest("dialog");
    if (!box) return;
    const unpin = () => { box.style.marginTop = ""; box.style.marginBottom = ""; };
    const pin = () => {
      unpin();
      // CSS zoom scales the box and its margin as they draw.
      const zoom = (box as HTMLElement & { currentCSSZoom?: number }).currentCSSZoom ?? 1;
      const { top, height } = box.getBoundingClientRect();
      const pinned = Math.max(PIN_MARGIN, Math.min(top, innerHeight - PIN_MARGIN - LIST_ROOM * zoom - height));
      box.style.marginTop = `${pinned / zoom}px`;
      box.style.marginBottom = "auto";
    };
    pin();
    addEventListener("resize", pin);
    return () => { removeEventListener("resize", pin); unpin(); };
  }, []);
}

/** Files of the picked real networks downloading at once */
const REAL_FILES = 8;

const arrived = (r: Response) => {
  if (!r.ok) throw new Error(`${r.status}`);
  return r;
};

/** The picked networks' files. The first that can't be had stops them all, and its network's name is the error. */
async function realNetworks(picks: RealPick[], lang: string, signal: AbortSignal): Promise<RealPart[]> {
  const line = new FetchLine(REAL_FILES);
  // read to its end within its place in the line, so the wait for a place never counts as silence
  const get = <T,>(file: string, read: (r: Response) => Promise<T>) =>
    line.run(() => 2, async () => read(await patientFetch(dataUrl(`real/${file}`), { signal })));
  return Promise.all(picks.map(async ({ row: { id }, drop, name }) => {
    try {
      const [save, names, stations] = await Promise.all([
        get(`${id}.save`, (r) => arrived(r).arrayBuffer()),
        get(`${id}.names.json`, (r) => realNames(r, lang)),
        // without its places the whole country would open, so a missing or unreadable one is a failed download
        drop.length ? get(`${id}.regions.json`, (r): Promise<Record<CityId, [number, number][]>> => arrived(r).json()) : undefined,
      ]);
      return { id, save, names, drop: drop.length ? drop.flatMap((region) => stations![region].flat()) : undefined };
    } catch (cause) {
      throw new Error(name, { cause });
    }
  }));
}

async function realNames(r: Response, lang: string): Promise<RealNames | undefined> {
  if (r.status === 404) return;
  type Translations = Record<string, string>;
  const data: { stations: [string, number, number, Translations][]; lines: [number, string, Translations][] } = await arrived(r).json();
  const names: RealNames = { stations: [], lines: [] };
  for (const [old, x, y, row] of data.stations) {
    if (row[lang]) names.stations.push([old, x, y, row[lang]]);
  }
  for (const [id, old, row] of data.lines) {
    if (row[lang]) names.lines.push([id, old, row[lang], letterOf(old)]);
  }
  return names.stations.length || names.lines.length ? names : undefined;
}

// Back discards the draft, including any file read or download still in flight.
export function newGameDraft() {
  return { mod: signal<ModSettings>(), busy: signal(false), error: signal<string | null>(null) };
}
type Draft = ReturnType<typeof newGameDraft>;

// T-8635: Anita wants no player to meet mods until they can do more; games already modded still open and stay unranked
const MODS_SHOWN = false;

export function ModButton({ draft, onFile }: { draft: Draft; onFile?: () => void }) {
  const picker = useRef<HTMLInputElement>(null);
  if (!MODS_SHOWN) return null;
  const loadMod = async (input: HTMLInputElement) => {
    const file = input.files?.[0];
    if (!file || draft.busy.peek()) return;
    input.value = "";
    onFile?.();
    draft.busy.value = true;
    const result = await readMod(file);
    draft.busy.value = false;
    if (typeof result === "string") draft.error.value = result;
    else { draft.mod.value = result; draft.error.value = null; }
  };
  const label = t("newGame.loadMod");
  return <>
    <input hidden type="file" accept=".json,application/json" ref={picker} onChange={e => void loadMod(e.currentTarget)} />
    <button class="btn icon" aria-label={label} data-tip={label} disabled={draft.busy.value} onClick={() => picker.current?.click()}><Icon.puzzle /></button>
  </>;
}

/** The sheet. `onStart` gets the new game, with its real networks downloaded when chosen. */
export function NewGameSheet({ onStart, onBack, heading = true, draft, children }: {
  onStart: (spec: NewGameSpec) => void; onBack: () => void; heading?: boolean;
  draft: Draft; children?: ComponentChildren;
}) {
  const mod = draft.mod.value, busy = draft.busy.value, error = draft.error.value;
  const [mode, setMode] = useState<GameMode>("normal");
  // T-2123: New York is lit to begin with (the first suggestion); Choose on map is the world start
  const [start, setStart] = useState<string | null>(START_CITIES[0]);
  const [text, setText] = useState("");
  const [cursor, setCursor] = useState(0);
  const [regions, setRegions] = useState<CityId[]>([]);
  const [showNetworks, setShowNetworks] = useState(false);
  // T-3367: the player's own country (browser time zone), for the running side of a start with no country of its own
  const [home, setHome] = useState("");
  useEffect(() => { void homeCountry().then(setHome); }, []);
  // T-1132: the start from the player's location, the browser asking for it; a refusal or no answer only marks the button
  const [here, setHere] = useState<"idle" | "asking" | "failed">("idle");
  const [located, setLocated] = useState<{ zone: string | null; at: [number, number] } | null>(null);
  const asked = useRef(0);
  const download = useRef<AbortController>(null);
  const first = useRef<HTMLButtonElement>(null);
  const root = useRef<HTMLDivElement>(null);
  usePinnedTop(root);
  useEffect(() => first.current?.focus(), []);
  useEffect(() => () => { asked.current++; download.current?.abort(); }, []);
  const hits = useMemo(() => (start && isCity(start) && text === shown(cityById(start)) ? [] : findStart(text)), [text, start, language.value]);
  const startId = located ? located.zone : start;
  const city = startId ? cityById(startId) : null;
  const country = mode === "sandbox" ? countryAlone(regions) : undefined;
  const names = pickNames(regions);
  const selectedCity = country ? null : start;
  const name = country ? country.name : city && shown(city);
  const setPlace = (id: CityId | null, next: CityId[]) => {
    asked.current++;
    setHere("idle");
    setRegions(next);
    setStart(id);
    setLocated(null);
    setText(id && !countryAlone(next) && !START_CITIES.includes(id) ? shown(cityById(id)) : "");
    setCursor(0);
    draft.error.value = null;
  };
  const pick = (id: CityId | null) => setPlace(id, []);
  const pickRegions = (next: CityId[]) => setPlace(next[0] ?? start, next);
  const locate = () => {
    if (located) return pick(null);
    const n = ++asked.current;
    setHere("asking");
    // an answer after the wait still counts, unless the player asked again or left the sheet
    const fail = () => { if (asked.current === n) setHere("failed"); };
    const timer = window.setTimeout(fail, LOCATE_WAIT_MS);
    navigator.geolocation.getCurrentPosition((p) => {
      window.clearTimeout(timer);
      if (asked.current !== n) return;
      const at: [number, number] = [p.coords.longitude, p.coords.latitude];
      pick(null);
      setLocated({ zone: zoneForLocation(at[0], at[1]), at });
      setHere("idle");
    }, () => { window.clearTimeout(timer); fail(); }, { timeout: LOCATE_WAIT_MS });
  };
  const go = async () => {
    if (draft.busy.peek()) return;
    draft.busy.value = true;
    draft.error.value = null;
    // a location still on its way would change the start under the download
    asked.current++;
    setHere("idle");
    const spec: NewGameSpec = { mode, mod, start: startId ?? undefined };
    if (mode === "sandbox" && regions.length) {
      const picks = partsOf(regions), { signal } = download.current = new AbortController();
      spec.realId = picks[0].row.id;
      if (country) spec.realName = country.name;
      try {
        spec.real = await realNetworks(picks, language.peek(), signal);
      } catch (err) {
        if (signal.aborted) return;
        download.current.abort();
        draft.busy.value = false;
        draft.error.value = t("newGame.downloadFailed", { city: (err as Error).message });
        return;
      }
      if (signal.aborted) return;
    } else {
      spec.rightHand = startRightHand(startId, home);
    }
    setStartAt(located ? { center: located.at, zoom: city ? city.zoom : LOCATED_WORLD_ZOOM } : null);
    // T-1441: a new game opens with the Destinations bubbles on; T-2685: Homes for the tutorial's
    display.value = { ...display.peek(), commuters: true, commuterEnd: newGameEnd(!spec.real) };
    onStart(spec);
  };
  const modeBtn = (m: GameMode, label: string, tip: string | undefined, ref?: typeof first) => (
    <button ref={ref} class={"btn" + (mode === m ? " on" : "")} aria-pressed={mode === m} data-mode={m} data-tip={tip} onClick={() => {
      if (m === "normal" && country) pick(start);
      setMode(m);
    }}>{label}</button>
  );
  return (
    <div class="new-game" ref={root}>
      {heading && <h2 class="new-game-title">{t("newGame.title")}</h2>}
      <div class="new-game-choices" inert={busy}>
        <div class="group new-game-mode">
          {modeBtn("normal", t("newGame.normal"), undefined, first)}
          {modeBtn("sandbox", t("newGame.sandbox"), t("newGame.sandboxTip"))}
        </div>
        <div class="new-game-where">
          <span class="start-head">{t("newGame.startIn")}</span>
          <div class="new-game-cities">
            {START_CITIES.map((id) => (
              <button class={"btn text" + (selectedCity === id ? " on" : "")} aria-pressed={selectedCity === id} data-city={id} onClick={() => pick(id)}>{shown(cityById(id))}</button>
            ))}
            {CAN_LOCATE && <button class={"btn text new-game-here" + (located ? " on" : "") + (here === "failed" ? " muted" : "")} aria-pressed={!!located} data-state={located ? "located" : here} disabled={here === "asking"} onClick={locate}>
              {here === "asking" ? t("newGame.locating") : here === "failed" ? t("newGame.locationUnavailable") : t("newGame.currentLocation")}
            </button>}
          </div>
          <span class="new-game-or muted small">{t("newGame.or")}</span>
          <FindInput type="text" class="new-game-find" onClear={() => pick(null)} aria-label={t("newGame.findCity")} placeholder={t("newGame.findCity")} value={text} maxLength={60}
            onInput={(e) => { setText((e.target as HTMLInputElement).value); setCursor(0); setRegions([]); if (start && !START_CITIES.includes(start)) setStart(null); setLocated(null); }}
            onKeyDown={(e) => {
              if (composing(e)) return;
              if (e.key === "ArrowDown" && hits.length) { e.preventDefault(); setCursor((cursor + 1) % hits.length); }
              else if (e.key === "ArrowUp" && hits.length) { e.preventDefault(); setCursor((cursor + hits.length - 1) % hits.length); }
              else if (e.key === "Enter" && hits.length) { e.preventDefault(); pick(hits[cursor].city.id); }
              else if (e.key === "Escape" && text) { e.preventDefault(); e.stopPropagation(); pick(null); }
            }} />
          {hits.length > 0 && <ul class="new-game-hits" role="listbox">
            {hits.map(({ city: c, matched }, i) => (
              <li role="option" aria-selected={i === cursor} class={i === cursor ? "on" : ""} data-city={c.id} onMouseDown={(e) => { e.preventDefault(); pick(c.id); }}>
                <span>{shown(c)}{matched && <span class="muted small">{t("newGame.matched", { alias: matched })}</span>}<TierWord id={c.id} /></span><span class="muted small">{countryOf(c)}</span>
              </li>
            ))}
          </ul>}
          <span class="new-game-or muted small">{t("newGame.or")}</span>
          <button class={"btn text new-game-map" + (!startId && !located ? " on" : "")} aria-pressed={!startId && !located} onClick={() => pick(null)}>{t("newGame.chooseOnMap")}</button>
        </div>
        {mode === "sandbox" && REAL_STARTS.length > 0 && <button class={"btn text new-game-real" + (regions.length ? " on" : "")}
          aria-haspopup="dialog" onClick={() => setShowNetworks(true)}
          data-tip={names.length === 1 ? t("newGame.realTip", { city: names[0].name }) : undefined}>
          {names.length > 1 ? t("newGame.realPickedMany", { count: regions.length })
            : names.length ? t("newGame.realPicked", { name: names[0].name }) : t("newGame.realNetwork")}
        </button>}
        {mod && <div style={{ overflowWrap: "anywhere" }}>
          <button class="btn text" onClick={() => { draft.mod.value = undefined; draft.error.value = null; }}>{t("newGame.removeMod")}</button>
          <div class="callout">
            <strong>{mod.name}</strong>
            <div class="small" dir="ltr" style={{ maxHeight: "16vh", overflowY: "auto" }}>
              {modEntries(mod).map(entry => <div>{entry}</div>)}
            </div>
            {t("newGame.modWarning")}
          </div>
        </div>}
      </div>
      {showNetworks && <RealNetworks regions={regions} start={startId} onPick={pickRegions} onClose={() => setShowNetworks(false)} />}
      {error && <p class="callout bad">{error}</p>}
      <div class="pane-foot new-game-foot">
        <button class="btn text start-new new-game-start" disabled={busy} onClick={() => void go()}>{name ? t("newGame.startInCity", { city: name }) : t("newGame.start")}</button>
        <button class="btn text new-game-back" onClick={onBack}>{t("newGame.back")}</button>
        {children}
      </div>
    </div>
  );
}
