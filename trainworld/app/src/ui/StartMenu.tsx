// T-677: the start menu. Every page load opens on it, unless a URL switch already says which game
// (`choiceFromUrl`): New game (the new game sheet, T-728), then the saved games in this browser, the
// most recent first, each a card as in the saves panel. Nothing heavy has started under it: main.ts
// starts the clock and demand workers with the pick. It covers the page and takes every key until then.
// With no saved game it opens on the new game sheet (T-1441).

import { h, render, type ComponentChildren } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { HOME_CITY, isCity } from "../game/cities";
import { choosing, diedSlot } from "../game/loading";
import { display, dropMarket } from "../game/ui";
import { FeedbackOpen } from "./FeedbackPanel";
import { CoarseDemandCheck, CoresRow, IntercityCheck, UiScaleStepper } from "./SettingsTab";
import { deleteClipsOf, failLists, listOtherDbCloudIds, listOtherDbSlots, listSlots, newGameName, readOtherDbSlot, slotName, StorageReadError, writeClonedSlot, type SaveSlot } from "../workers/saveFile";
import type { AccountGame } from "../workers/cloud";
import { BETA_BUILD, OTHER_SAVE_DB, otherChannelHref } from "../game/trackBuild";
import { session } from "../game/account";
import { backupChoice, CHOICE_PARAMS, exportSlot, fileChoice, type GameChoice } from "../workers/clockClient";
import { groupHeads, groupVersions, type GameGroup, type Version } from "../workers/versions";
import { saveRefusal } from "../game/memoryCheck";
import { overBudget } from "../game/memoryEstimate";
import { MemoryWarn } from "./MemoryWarn";
import { blockKeysOutside } from "../game/keys";
import { NewGameSheet } from "./NewGame";
import { newGameEnd, setStartAt } from "./locate";
import { StartLogo } from "./StartLogo";
import { AboutLink } from "./Credits";
import { AccountButton, startAccountUi } from "./AccountPanel";
import { LanguageSelect } from "./LanguageSelect";
import { DeleteAsk, pickSaveFile, SlotFacts, SlotThumb, SlotTitle, useBackups, VersionsLine, type VersionActions } from "./SavesPanel";
import { Icon } from "./widgets";
import { Changelog } from "./Changelog";
import { CommunityButton } from "./Community";
import { checkBetaActive, dismissBetaBanner, dismissUpdate, updateToShow } from "./updates";
import { accountBackupFile, accountList, accountOnly, accountOtherOnly, cardOf, damagedAccount, deleteOwed, deleteVersions, downloadAccountGame, downloadFailure, exportAccountGame, fetchAccountGame, pinnedFile, settleOnStart, slotsChanged, stopStartSettle } from "../game/accountGames";
import { t } from "../i18n";
import { takeOpenFailNotice } from "../game/openFailures";
import { VERSION } from "../game/buildInfo";

/** The game the URL chooses, or null for the menu: `?new=1` a new game that owns no slot (T-320),
 * normal in New York unless `&mode=sandbox` or `&city=<zone id>` say otherwise (T-728), `&side=left|right` its
 * running side (T-3297);
 * `?paused=1` and `?continue=1` the game opened last; `?slot=<key>` and
 * `?load=file|restore|new` the game the saves panel picked (T-1196); `?next=new` the menu, which starts the
 * saves panel's new game (T-3478). Each choice keeps the address it came from (T-6180: a Try again opens it again). */
export function choiceFromUrl(): GameChoice | null {
  const url = location.href;
  const q = new URLSearchParams(location.search);
  const on = (k: string) => q.get(k) === "1";
  if (on("new")) {
    const city = q.get("city");
    const side = q.get("side");
    return { url, fresh: true, newGame: true, game: { mode: q.get("mode") === "sandbox" ? "sandbox" : "normal", start: isCity(city) ? city! : HOME_CITY, ...(side === "left" || side === "right" ? { rightHand: side === "right" } : {}) } };
  }
  // T-1196: a page reloaded into the game picked in the saves panel; the switch leaves the address
  // bar, so a reload from there goes to the menu (or, `?paused=1`, the game opened last)
  const slot = q.get("slot"), load = q.get("load"), next = q.get("next");
  if (slot || load || next) {
    const u = new URL(location.href);
    for (const k of CHOICE_PARAMS) u.searchParams.delete(k);
    // T-4002: a viewed network's pause is for its opening only (main.ts read it already)
    if (load) u.searchParams.delete("paused");
    history.replaceState(history.state, "", u.href);
  }
  if (slot) return { url, slot };
  // T-6180: the pending's id; an address without one (written before ids) still opens a pending game, found missing
  const pending = q.get("p") || "missing";
  if (load === "new") {
    const city = q.get("city");
    return { url, pending, newGame: !on("real"), game: { mode: q.get("mode") === "sandbox" ? "sandbox" : "normal", ...(isCity(city) ? { start: city! } : {}) } };
  }
  // `?nodemand=1` (T-5478, checks only): the same light load as `?trips=off`, kept in the address across the load's reload
  if (load) return { url, pending, ...(q.get("trips") === "off" || on("nodemand") ? { noTrips: true } : {}) };
  if (next === "new") {
    const city = q.get("city");
    const at = (q.get("at") ?? "").split(",").map(Number);
    nextNew = { choice: { url, pending, newGame: !on("real"), game: { mode: q.get("mode") === "sandbox" ? "sandbox" : "normal", ...(isCity(city) ? { start: city! } : {}) } }, at: at.length === 3 && at.every(Number.isFinite) ? { center: [at[0], at[1]], zoom: at[2] } : null };
    return null;
  }
  if (on("paused") || on("continue")) return { url };
  return null;
}

/** T-927: the view behind the menu, centred around 10° E, 20° N: one zoom closer (T-1593, Anita:
 * "twice as zoomed in") than the zoom at which the band of the world from 60° S to 75° N covers the
 * page. Mercator y of 75° N is 2.028, of 60° S -1.317, so the band is 3.345 / 2π of the world's
 * 512 px tile height at zoom 0. */
export function worldCover(el: HTMLElement): { center: [number, number]; zoom: number } {
  const w = Math.max(1, el.clientWidth), h = Math.max(1, el.clientHeight);
  return { center: [10, 20], zoom: 1 + Math.max(0, Math.log2(w / 512), Math.log2(h / (512 * 3.345 / (2 * Math.PI)))) };
}

/** T-1567: the logo over the menu, in place of the welcome heading; `?logo=0` leaves it out (the
 * menu as before, heading and all). */
const LOGO = new URLSearchParams(location.search).get("logo") !== "0";
/** the logo is shown: main.ts hides the basemap's names behind it */
export const START_LOGO = LOGO;

/** T-988: the start menu waits this long at most for the account before opening a game anyway. */
const SETTLE_WAIT_MS = 10_000;

/** Whether a game was played in this browser before (the remembered slot, clockClient.ts). */
function playedBefore(): boolean {
  try { return !!localStorage.getItem("anitabuilder-save-slot"); } catch { return false; }
}

/** T-2810: the newest update, with its changelog and a way to hide it (ui/updates.ts). */
function UpdateRow({ onChangelog }: { onChangelog: () => void }) {
  const [update, setUpdate] = useState(updateToShow);
  if (!update) return null;
  const hide = () => { dismissUpdate(update.version); setUpdate(null); };
  return <div class="start-update">
    <span class="start-update-line">{t(update.line)}</span>
    <button class="btn" onClick={onChangelog}>{t("startMenu.changelog")}</button>
    <button class="btn icon mini" aria-label={t("startMenu.hideUpdate")} data-tip={t("startMenu.hideUpdate")} onClick={hide}><Icon.cross /></button>
  </div>;
}

/** T-5217: opt-in banner for the 0.5 beta on live 0.4, gated by beta/beta.json. */
function BetaOptInRow() {
  const [show, setShow] = useState(false);
  useEffect(() => {
    const ctl = new AbortController();
    void checkBetaActive(ctl.signal).then((active) => { if (!ctl.signal.aborted && active) setShow(true); });
    return () => ctl.abort();
  }, []);
  if (!show) return null;
  const hide = () => { dismissBetaBanner(); setShow(false); };
  return <div class="start-update start-beta-optin">
    <span class="start-update-line">{t("beta.optInLine")}</span>
    <a class="btn" href={otherChannelHref()}>{t("beta.optInButton")}</a>
    <button class="btn icon mini" aria-label={t("startMenu.hideUpdate")} data-tip={t("startMenu.hideUpdate")} onClick={hide}><Icon.cross /></button>
  </div>;
}

/** T-3630: the settings that matter before a game loads, in a small panel over the foot's gear. */
function StartSettings() {
  return <div class="start-settings" role="group" aria-label={t("dock.settings")}>
    <div class="checks">
      <IntercityCheck />
      <CoarseDemandCheck />
    </div>
    <CoresRow />
    <div class="slider start-scale"><span>{t("settingsTab.uiScale")}</span><UiScaleStepper /></div>
  </div>;
}

/** T-3630: the menu's foot, on the menu and the new game sheet alike: the build, About, Submit feedback (one click,
 * in words), the language and a gear for the settings that matter before a game loads. Under the update row, in
 * one column with it, so neither covers the other on a phone. */
function StartFoot({ update }: { update: ComponentChildren }) {
  const [open, setOpen] = useState(false);
  const foot = useRef<HTMLDivElement>(null);
  const bottom = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => { if (!foot.current?.contains(e.target as Node)) setOpen(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("pointerdown", away, true);
    document.addEventListener("keydown", esc, true);
    return () => { document.removeEventListener("pointerdown", away, true); document.removeEventListener("keydown", esc, true); };
  }, [open]);
  // the menu keeps the foot's height free at its bottom, so a tall card or sheet never runs under it
  useEffect(() => {
    const el = bottom.current, menu = el?.closest<HTMLElement>(".start-menu");
    if (!el || !menu) return;
    const ro = new ResizeObserver(() => menu.style.setProperty("--foot-h", `${el.offsetHeight}px`));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return <div class="start-bottom" ref={bottom}>
    {update}
    <div class="start-foot" ref={foot}>
      {open && <StartSettings />}
      <div class="start-foot-line">
        <span class="start-version">{BETA_BUILD ? t("beta.version") : t("startMenu.build", { version: VERSION })}</span>
        <AboutLink class="start-link" />
        <FeedbackOpen class="start-link" />
        <LanguageSelect class="start-lang" />
        <button class={"btn icon start-gear" + (open ? " on" : "")} data-tip={t("dock.settings")} aria-label={t("dock.settings")} aria-expanded={open}
          onClick={() => setOpen(!open)}><Icon.gear /></button>
      </div>
    </div>
  </div>;
}

/** T-5215: discreet beta channel badge and link back to live 0.4. */
function BetaBar() {
  if (!BETA_BUILD) return null;
  return <div class="beta-bar">
    <span class="beta-badge" data-tip={t("beta.topTip")}>{t("beta.badge")}</span>
    <a class="start-link beta-back" href={otherChannelHref()}>{t("beta.returnTo04")}</a>
  </div>;
}

function Menu({ slots: first0, unread: unread0, pick: pickGame, settling }: { slots: SaveSlot[]; unread: boolean; pick: (c: GameChoice) => void; settling: Promise<void> }) {
  // T-3630: a game opened here has intercity trips as the foot's setting says; the warning's lite button unticks it
  const pick = (c: GameChoice, lite = false) => { if (lite) dropMarket(); pickGame(c); };
  const first = useRef<HTMLButtonElement>(null);
  // T-2810: out in the menu's own element, away from the card's zoom
  const [changelog, setChangelog] = useState(false);
  // T-1612: Load from file is for someone who has played here: a saved game, or a game played before
  // (the slot opened last is remembered even once its save is deleted); T-5215: or saves from the other channel
  const [hadAny] = useState(() => first0.length + accountOnly(first0).length > 0 || playedBefore() || unread0);
  // T-1441: a first visit, with no saved game to pick, opens on the new game sheet
  const [sheet, setSheet] = useState(!hadAny);
  const manualSheet = useRef(false);
  useEffect(() => { if (!sheet) first.current?.focus(); }, [sheet]);
  // T-988: the slots again once the account has settled them (downloads, deletions, forks)
  const [slots, setSlotsOnly] = useState(first0);
  // T-2705: the saved games could not be read (storage kept failing), as against there being none
  const [unread, setUnread] = useState(unread0);
  const setSlots = (s: SaveSlot[]) => { setSlotsOnly(s); setUnread(false); };
  const changed = slotsChanged.value;
  useEffect(() => { if (changed) void listSlots().then(setSlots, () => {}); }, [changed]);
  // T-5215: load the other channel's slots after render so the menu never blocks on reading the other DB, and refresh on
  // slotsChanged so sign-out-and-remove clears deleted cards immediately; in live, gate accountOnly on sync: ids first
  const [otherSlots, setOtherSlots] = useState<SaveSlot[]>([]);
  const [otherIds, setOtherIds] = useState<ReadonlySet<string> | null>(() => OTHER_SAVE_DB && !BETA_BUILD ? null : new Set());
  useEffect(() => {
    if (!OTHER_SAVE_DB) return;
    let live = true;
    if (!BETA_BUILD) {
      void listOtherDbCloudIds(OTHER_SAVE_DB).then((ids) => {
        if (!live) return;
        setOtherIds(ids);
        if ((accountOnly(slots, ids).length > 0 || accountOtherOnly([], ids).length > 0) && !manualSheet.current) setSheet(false);
      }, () => { if (live) setOtherIds(new Set()); });
    }
    void listOtherDbSlots(OTHER_SAVE_DB, true).then((s) => {
      if (!live) return;
      setOtherSlots(s);
      if (s.length > 0 && !manualSheet.current) setSheet(false);
    }, () => {});
    return () => { live = false; };
  }, [changed]);
  const returning = hadAny || otherSlots.length > 0 || accountOtherOnly(otherSlots, otherIds).length > 0 || (!BETA_BUILD && accountOnly(slots, otherIds).length > 0);
  // T-1197: a saved game too big for this device is refused with the reason
  // T-3773: or why the game the page went to did not open (it came back here)
  const [refused, setRefused] = useState<string | null>(takeOpenFailNotice);
  // T-3061: the device check is a guess (browsers round a device's memory down), so it warns and offers to load anyway
  // T-3073: `go(true)` loads it without inter-city trips; any other pick here has them again
  const [warned, setWarned] = useState<{ text: string; go: (lite?: boolean) => void } | null>(null);
  // T-3329: a game bigger than the device can give asks before it opens
  const [memWarn, setMemWarn] = useState<{ key: string; stations: number } | null>(null);
  // T-3940: the saved game whose load last died here asks before it opens, whatever its size
  const [died] = useState(diedSlot);
  const open = async (key: string) => {
    if (cloningRef.current) return;
    await Promise.race([settling, new Promise((r) => setTimeout(r, SETTLE_WAIT_MS))]);
    // T-988: an account game is downloaded into a new slot first
    const g = key.startsWith("account:") ? accountList.peek()?.games.find((x) => "account:" + x.id === key) : null;
    if (g) {
      const k = await downloadAccountGame(g);
      if (!k) { setRefused(downloadFailure(g.id, t("startMenu.downloadFailed"))); return; }
      key = k;
    }
    const why = await saveRefusal({ key }, true);
    setRefused(why && !why.soft ? why.text : null);
    setWarned(why?.soft ? { text: why.text, go: (lite) => pick({ slot: key }, lite) } : null);
    if (!why) pick({ slot: key });
  };
  // T-5215: clone a save from the other channel's DB (or a 0.4 account game) on demand after checking memory
  const [cloning, setCloning] = useState<string | null>(null);
  const cloningRef = useRef<string | null>(null);
  const cloneAfterCheck = async (cloneKey: string, name: string, stored: { bytes: Uint8Array; cities?: string[] } & import("../workers/saveFile").StoredSave) => {
    const why = await saveRefusal({ bytes: stored.bytes, cities: stored.cities }, true);
    const go = async (lite?: boolean) => {
      if (cloningRef.current && cloningRef.current !== cloneKey) return;
      const owned = !cloningRef.current;
      if (owned) { cloningRef.current = cloneKey; setCloning(cloneKey); }
      try {
        const key = await writeClonedSlot(name, stored, session.peek()?.account.id);
        pick({ slot: key }, lite);
      } finally {
        if (owned) { cloningRef.current = null; setCloning(null); }
      }
    };
    setRefused(why && !why.soft ? why.text : null);
    setWarned(why?.soft ? { text: why.text, go: (lite) => { void go(lite); } } : null);
    if (!why) await go();
  };
  const openOther = async (sourceKey: string) => {
    if (!OTHER_SAVE_DB || cloningRef.current) return;
    cloningRef.current = sourceKey;
    setCloning(sourceKey);
    try {
      await Promise.race([settling, new Promise((r) => setTimeout(r, SETTLE_WAIT_MS))]);
      const stored = await readOtherDbSlot(OTHER_SAVE_DB, sourceKey);
      if (!stored) { setRefused(t("savesPanel.readFailed")); return; }
      await cloneAfterCheck(sourceKey, slotName(sourceKey, stored), stored);
    } finally { cloningRef.current = null; setCloning(null); }
  };
  const openOtherAccount = async (g: AccountGame) => {
    const cloneKey = "account:" + g.id;
    if (cloningRef.current) return;
    cloningRef.current = cloneKey;
    setCloning(cloneKey);
    try {
      await Promise.race([settling, new Promise((r) => setTimeout(r, SETTLE_WAIT_MS))]);
      const got = await fetchAccountGame(g);
      if (!got) { setRefused(downloadFailure(g.id, t("startMenu.downloadFailed"))); return; }
      await cloneAfterCheck(cloneKey, g.name, got.stored);
    } finally { cloningRef.current = null; setCloning(null); }
  };
  // T-1612: the card whose delete is being asked about
  const [removing, setRemoving] = useState<string | null>(null);
  // T-2738: a card's every version, or one, here and on the account (`deleteVersions`)
  const remove = async (versions: Version[]) => {
    setRemoving(null);
    await Promise.race([settling, new Promise((r) => setTimeout(r, SETTLE_WAIT_MS))]);
    setRefused(await deleteVersions(versions) || null);
    await listSlots().then(setSlots, (err) => { if (err instanceof StorageReadError) setUnread(true); else setSlots([]); });
  };
  // T-1612: a save file picked here opens as it does from the saves panel (its game waits in storage)
  const load = () => pickSaveFile(async (file) => {
    await Promise.race([settling, new Promise((r) => setTimeout(r, SETTLE_WAIT_MS))]);
    const c = await fileChoice(file, undefined, true);
    setWarned(null);
    if (typeof c === "string") setRefused(c);
    else if ("warn" in c) setWarned({ text: c.warn, go: async (lite) => { const d = await fileChoice(file); if (typeof d === "string") setRefused(d); else if (!("warn" in d)) pick(d, lite); } });
    else pick(c);
  });
  const now = Date.now();
  // T-2037: one card per game, its version with the latest player change on top
  const backups = useBackups(slots.map((s) => s.key), slots.length);
  const groups = groupVersions(slots, accountOnly(slots, otherIds), backups, "", accountList.value?.games ?? [], damagedAccount.value);
  const otherAccount = accountOtherOnly(otherSlots, otherIds);
  const wait = () => Promise.race([settling, new Promise((r) => setTimeout(r, SETTLE_WAIT_MS))]);
  const chose = (c: GameChoice | string | { warn: string }) => { if (typeof c === "string") return c; if ("warn" in c) return c.warn; pick(c); return ""; };
  const actions = (g: GameGroup): VersionActions => ({
    open: async (v) => {
      if (v.kind === "slot") { await open(v.slot.key); return ""; }
      if (v.kind === "account") { await open("account:" + v.game.id); return ""; }
      await wait();
      if (v.kind === "backup") return chose(await backupChoice(v.backup.key, v.slot.key));
      const name = g.top.kind === "slot" ? g.top.slot.name : g.top.game.name;
      if (v.kind === "pinned") {
        const pinned = await pinnedFile(v.game.id, name);
        return pinned ? chose(await fileChoice(pinned, { origin: g.origin, edit: v.game.pinned!.savedAt * 1000 })) : t("startMenu.backupDownloadFailed");
      }
      const file = await accountBackupFile(v.game.id, name, v.backup);
      return file ? chose(await fileChoice(file, { origin: g.origin, edit: v.backup.savedAt * 1000 })) : t("startMenu.backupDownloadFailed");
    },
    remove: async (v) => { await remove([v]); return ""; },
  });
  // T-728: the new game sheet; its game gets a slot of its own named after its start, so no saved game is replaced
  // T-1567: the logo stays mounted over both, so its trains run on when the sheet opens
  // with the logo the welcome heading goes (Anita), the logo naming the menu
  return <div class={LOGO ? "start-menu with-logo" : "start-menu"} role="dialog" aria-modal="true" aria-labelledby={LOGO && !sheet ? undefined : "start-title"} aria-label={LOGO && !sheet ? "trainsworld" : undefined}>
    {LOGO && <StartLogo />}
    {/* T-2753, T-3630: the language is in the foot, the same place on the menu and the sheet */}
    {sheet ? <div class="start-box new-game-box">
      <BetaBar />
      <div class="start-titlebar"><h1 id="start-title" class="big">{t("startMenu.newGame")}</h1><div class="start-top"><AccountButton kind="start" /></div></div>
      <NewGameSheet heading={false} onBack={() => setSheet(false)} onStart={(game) => pick({ newGame: true, newSlot: newGameName(slots, game), game })} />
    </div> : <div class="start-box">
      <BetaBar />
      {!LOGO && <h1 id="start-title" class="big">{t("startMenu.welcome")}</h1>}
      <div class="save-files">
        <button ref={first} class="btn start-new" onClick={() => { manualSheet.current = true; setSheet(true); }}>{t("startMenu.newGame")}</button>
        {returning && <button class="btn start-file" onClick={load}>{t("startMenu.loadFile")}</button>}
        <div class="start-top"><AccountButton kind="start" /><CommunityButton start /></div>
      </div>
      {(refused || deleteOwed.value) && <p class="muted small start-refused" role="alert">{refused || t("cloud.deleteOwed")}</p>}
      {warned && !refused && <p class="muted small start-refused" role="alert">{warned.text} <button class="btn" onClick={() => { setWarned(null); warned.go(); }}>{t("startMenu.loadAnyway")}</button>{display.value.intercityTrips && <> <button class="btn" onClick={() => { setWarned(null); warned.go(true); }}>{t("startMenu.loadWithoutIntercity")}</button></>}</p>}
      {unread && <p class="muted small start-refused start-unread" role="alert">{t("startMenu.savesUnreadable")}</p>}
      {groups.length > 0 && <>
        <h2 class="start-head">{t("startMenu.savedGames")}</h2>
        <ul class="start-saves">
          {groups.map((g) => {
            const s = g.top.kind === "slot" ? g.top.slot : cardOf(g.top.game);
            return <li key={g.origin} data-origin={g.origin} class={g.others.length ? "has-versions" : undefined}>
              <div class="start-slot">
                <button class="start-save" data-slot={s.key} onClick={() => { if (overBudget(s.stations) || s.key === died) setMemWarn({ key: s.key, stations: s.stations ?? 0 }); else void open(s.key); }}>
                  <SlotThumb slot={s} />
                  <span class="save-info"><SlotTitle slot={s} /><SlotFacts slot={s} now={now} /></span>
                </button>
                {/* T-4126: a game that does not open (damaged, or from a newer version) too, to send in */}
                <button class="btn icon start-download" data-tip={t("savesPanel.download")} aria-label={t("savesPanel.download")} onClick={async () => {
                  setRefused(null);
                  if (!(g.top.kind === "slot" ? await exportSlot(g.top.slot) : await exportAccountGame(g.top.game))) setRefused(t(g.top.kind === "slot" ? "savesPanel.readFailed" : "savesPanel.downloadFailed"));
                }}><Icon.download /></button>
                <button class="btn icon start-delete" data-tip={t("startMenu.delete")} aria-label={t("startMenu.deleteGame", { name: s.name })} onClick={() => setRemoving(g.origin)}><Icon.bin /></button>
              </div>
              {memWarn?.key === s.key && <MemoryWarn stations={memWarn.stations} died={s.key === died} onGo={() => { setMemWarn(null); void open(s.key); }} onCancel={() => setMemWarn(null)} />}
              <VersionsLine group={g} now={now} act={actions(g)} />
              {removing === g.origin && <div class="callout bad">
                <DeleteAsk group={g} yesLabel={t("startMenu.deleteSave")} keepLabel={t("startMenu.keepIt")} yesClass="start-delete-yes" onYes={() => { void remove(groupHeads(g)).then(() => deleteClipsOf(g.origin)); }} onKeep={() => setRemoving(null)} />
              </div>}
            </li>;
          })}
        </ul>
      </>}
      {(otherSlots.length > 0 || otherAccount.length > 0) && <>
        <h2 class="start-head">{t(BETA_BUILD ? "beta.copyFrom04" : "beta.copyFromBeta")}</h2>
        <ul class="start-saves start-other-saves">
          {otherSlots.map((s) => {
            const memKey = "other:" + s.key;
            return <li key={memKey} data-other-slot={s.key}>
              <div class="start-slot">
                <button class="start-save" disabled={cloning !== null} data-tip={t(BETA_BUILD ? "beta.copyFrom04Tip" : "beta.copyFromBetaTip")}
                  onClick={() => { if (overBudget(s.stations)) setMemWarn({ key: memKey, stations: s.stations ?? 0 }); else void openOther(s.key); }}>
                  <SlotThumb slot={s} />
                  <span class="save-info"><SlotTitle slot={s} /><SlotFacts slot={s} now={now} /></span>
                </button>
              </div>
              {memWarn?.key === memKey && <MemoryWarn stations={memWarn.stations} died={false} onGo={() => { setMemWarn(null); void openOther(s.key); }} onCancel={() => setMemWarn(null)} />}
            </li>;
          })}
          {otherAccount.map((g) => {
            const s = cardOf(g), memKey = "other-acct:" + g.id;
            return <li key={memKey} data-other-account={g.id}>
              <div class="start-slot">
                <button class="start-save" disabled={cloning !== null} data-tip={t(BETA_BUILD ? "beta.copyFrom04Tip" : "beta.copyFromBetaTip")}
                  onClick={() => { if (overBudget(s.stations)) setMemWarn({ key: memKey, stations: s.stations ?? 0 }); else void openOtherAccount(g); }}>
                  <SlotThumb slot={s} />
                  <span class="save-info"><SlotTitle slot={s} /><SlotFacts slot={s} now={now} /></span>
                </button>
              </div>
              {memWarn?.key === memKey && <MemoryWarn stations={memWarn.stations} died={false} onGo={() => { setMemWarn(null); void openOtherAccount(g); }} onCancel={() => setMemWarn(null)} />}
            </li>;
          })}
        </ul>
      </>}
    </div>}
    {/* T-6310: the update row on the new game sheet too, where a first visit lands (a beta player new to this browser) */}
    <StartFoot update={<>{!sheet && <BetaOptInRow />}<UpdateRow onChangelog={() => setChangelog(true)} /></>} />
    <Changelog open={changelog} onClose={() => setChangelog(false)} />
  </div>;
}

/** Put up the menu; `onPick` gets the player's choice once, after the menu has gone. */
/** T-3478: the new game the saves panel picked, which the menu starts as soon as it is up (`?next=new`) */
let nextNew: { choice: GameChoice; at: { center: [number, number]; zoom: number } | null } | null = null;

export function showStartMenu(onPick: (c: GameChoice) => void) {
  choosing.value = true;
  document.documentElement.classList.add("choosing");
  startAccountUi();
  const root = document.createElement("div");
  document.body.appendChild(root);
  // the account panel (T-972) and Community (a share link, T-3115) open over the menu and take the keys while open
  const unblock = blockKeysOutside(root, () => !document.querySelector("dialog.acct-panel[open], dialog.community-panel[open]"));
  let done = false;
  const pick = (c: GameChoice) => {
    if (done) return;
    done = true;
    stopStartSettle();
    unblock();
    render(null, root);
    root.remove();
    document.documentElement.classList.remove("choosing");
    choosing.value = false;
    onPick(c);
  };
  // T-3478: as the new game sheet's Start does (NewGame.tsx), on this side of the reload
  if (nextNew) {
    const { choice, at } = nextNew;
    nextNew = null;
    setStartAt(at);
    display.value = { ...display.peek(), commuters: true, commuterEnd: newGameEnd(choice.game?.mode) };
    return pick(choice);
  }
  // T-988: the slots settled against the account (signed in) while the menu is up
  const settling = settleOnStart().catch(() => {});
  // storage blocked (a private window): no saved games, New game alone; storage that kept failing to
  // read says so (T-2705)
  const q = new URLSearchParams(location.search);
  if (q.get("debug") === "1") failLists(Number(q.get("listFails")) || 0);
  void listSlots().then((slots) => ({ slots, unread: false }), (err) => ({ slots: [] as SaveSlot[], unread: err instanceof StorageReadError }))
    .then(({ slots, unread }) => { if (!done) render(h(Menu, { slots, unread, pick, settling }), root); });
}
