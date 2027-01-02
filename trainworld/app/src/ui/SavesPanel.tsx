// The saved games panel (T-251; the cards from T-241; laid out by T-1395): a centred modal over the
// page. The head's icon says where the games are kept; New game and Open a file are above the list
// (each gets a new slot, T-743). One card per browser slot: a picture of its network, name, when it
// was saved, day, cities, lines, stations and cash. The game being played is marked and has Save, a
// copy, a download and its earlier versions (T-744, T-988); every other card has Open ("Save and Open" while a game is played).

import { signal } from "@preact/signals";
import type { ComponentChildren } from "preact";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { cityById, isCity } from "../game/cities";
import { money } from "../game/format";
import { SHADES } from "../game/shades";
import { shade } from "../game/ui";
import { useThumbIn } from "./thumbShade";
import { lastSaved, moneyState } from "../game/money";
import { storageKept } from "../game/saveSafety";
import { choosing } from "../game/loading";
import { exportGame, leaveToMenu, newGame, manageSaveSlot, savedByHand, saveSlotsState } from "../workers/clockClient";
import { deleteClipsOf, listAllBackups, listOtherSlots, WHOLE_PANEL, type OtherSlot, type SaveSlot, type SlotBackup } from "../workers/saveFile";
import { BETA_BUILD, otherChannelHref } from "../game/trackBuild";
import { copying, copyPickTo } from "../game/clips";
import { describeIssues } from "../game/issues";
import { accountConfig, accountOpen, accountState, cloudContext, session } from "../game/account";
import { releaseOf } from "../game/release";
import { ReleaseTag } from "./ReleaseTag";
import { accountHeld, accountList, accountOnly, accountOtherOnly, addToAccount, cardOf, damagedAccount, deleteVersions, elsewhereAt, refreshAccountGames } from "../game/accountGames";
import { download, endSaveRun, loadingSave, prepareOpen, runSave, saveAndReturn, SaveSays, type Source } from "./saveRun";
import { estimateGB, gbText, overBudget } from "../game/memoryEstimate";
import { tiedTo, whySentence, whyText, WHY_DAMAGED, WHY_NEWER, WHY_TOO_BIG, type AccountGame, type CloudContext } from "../workers/cloud";
import { groupHeads, groupVersions, tieOf, type Copy, type GameGroup, type Version } from "../workers/versions";
import { Icon } from "./widgets";
import { startAtPicked } from "./locate";
import { Modal } from "./Modal";
import { CommunityButton, ShareButton } from "./Community";
import { SharedWithMe, ShareWithButton, ShareWithWindow, sharingIds } from "./WithFriends";
import { gameIds, sharedAs } from "../game/withFriends";
import { refreshMyShares } from "../game/community";
import { slotCopyTip } from "../game/lineageTip";
import { Money } from "./MoneyText";
import { gameSeconds, playedText } from "../game/gameTime";
import { ModButton, newGameDraft, NewGameSheet } from "./NewGame";
import { t, tDate, tList } from "../i18n";
import { tipKeys } from "./tip";
import { openFailText } from "../game/openFailures";
import { tPlace } from "../i18n/places";
import { composing } from "../game/keys";
import { loginText } from "./AccountPanel";

/** The saves panel is open. */
export const savesOpen = signal(false);

/** "Saved just now", "Saved 4 min ago", "Saved today at 14:05", "Saved Oct 12 at 14:05"; "Autosaved" for the game being played. */
function savedWhen(at: number, now: number, auto = false): string {
  const min = Math.floor((now - at) / 60000);
  if (min < 1) return t("savesPanel.savedNow", { auto });
  if (min < 60) return t("savesPanel.savedMinutes", { auto, count: min });
  const d = new Date(at), time = tDate(d, { hour: "2-digit", minute: "2-digit" });
  if (d.toDateString() === new Date(now).toDateString()) return t("savesPanel.savedToday", { auto, time });
  return t("savesPanel.savedOn", { auto, date: tDate(d, { month: "short", day: "numeric" }), time });
}

/** "New York", "New York and Newark", "New York, Philadelphia and 2 more". */
export function cityList(ids: string[]): string {
  const names = ids.filter(isCity).map((id) => tPlace(id, cityById(id).name));
  if (names.length <= 3) return tList(names);
  return t("savesPanel.citiesMore", { first: names[0], second: names[1], count: names.length - 2 });
}

const stationsText = (n: number) => t("savesPanel.stations", { count: n });
const fullDate = (at: number) => tDate(at, { weekday: "short", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
const clockTime = (at: number) => tDate(at, { hour: "numeric", minute: "2-digit" });
const sameDay = (a: number, b: number) => new Date(a).toDateString() === new Date(b).toDateString();
/** "3:31 PM" today, "Oct 24 at 3:31 PM" before. */
const atTime = (at: number, now: number) => sameDay(at, now) ? clockTime(at) : t("savesPanel.dateAt", { date: tDate(at, { month: "short", day: "numeric" }), time: clockTime(at) });

/** A saved game's picture of its network (T-241): one panel per city it has built in, the most
 * stations first, each named, with its stations when there is more than one (T-894); built in more
 * than 3 cities, the last panel is the whole network (T-2394). The names are text over the picture,
 * in the colours of the theme it was drawn in. */
export function SlotThumb({ slot }: { slot: SaveSlot }) {
  // T-1852: drawn in the theme now set, whichever it was saved in
  const now = shade.value;
  const src = useThumbIn(slot.thumb ?? "", slot.shade ?? "light", now);
  if (!slot.thumb) return <div class="save-thumb empty muted small">{slot.loading ? t("savesPanel.loading") : slot.lines !== undefined ? t("savesPanel.nothingBuilt") : t("savesPanel.noPicture")}</div>;
  const panels = (slot.panels ?? []).filter((p) => p.city === WHOLE_PANEL || isCity(p.city));
  const sh = SHADES[now];
  return <div class="save-thumb" style={{ "--thumb-ink": sh.mapInk, "--thumb-land": sh.land }}>
    {src && <img src={src} alt="" />}
    {panels.map((p) => {
      const name = p.city === WHOLE_PANEL ? t("savesPanel.wholeNetwork") : tPlace(p.city, cityById(p.city).name), stations = stationsText(p.stations);
      return <div class="thumb-label" style={{ left: `${p.x * 100}%`, top: `${p.y * 100}%`, width: `${p.w * 100}%` }} data-tip={t("savesPanel.panelTip", { name, stations })}>
        <div class="thumb-city">{name}</div>
        {panels.length > 1 && <div class="thumb-figure num">{stations}</div>}
      </div>;
    })}
  </div>;
}

/** When a saved game was saved (with `mark` after it), its day and cities, its lines, stations and
 * cash; also the start menu's (T-677). */
export function SlotFacts({ slot, now, autosaved, mark, unsaved }: { slot: SaveSlot; now: number; autosaved?: boolean; mark?: ComponentChildren; /** T-3257: a viewed network, never saved */ unsaved?: boolean }) {
  const when = savedWhen(slot.at, now, !!autosaved);
  const cities = cityList(slot.cities ?? []), played = slot.key ? gameSeconds(slot.key) : undefined;
  const failed = slot.key ? openFailText(slot.key) : null;
  // T-3610: a record the browser could not read has no time or day, only the damaged line below
  if (slot.unreadable) return <div class="small bad save-damaged">{t("clockWorker.saveDamaged")}</div>;
  return <>
    <div class="small muted save-when">{unsaved ? <span>{t("savesPanel.notSaved")}</span> : <><span data-tip={t("savesPanel.lastSaved", { date: fullDate(slot.at) })}>{when}</span><ReleaseTag release={releaseOf(slot.release, slot.at)} /></>}{mark}</div>
    <div class="small muted num">
      <span data-tip={t("savesPanel.gameDay", { day: slot.day })}>{t("savesPanel.day", { day: slot.day })}</span>
      {cities ? <> · {cities}</> : null}
      {played !== undefined && <> · <span style={{ whiteSpace: "nowrap" }}>{t("playtime.played", { time: playedText(played) })}</span></>}
    </div>
    {slot.lines !== undefined && <div class="small muted num">
      <span data-tip={t("savesPanel.lines", { count: slot.lines })}>{t("savesPanel.lines", { count: slot.lines })}</span>
      {" · "}
      <span data-tip={stationsText(slot.stations!)}>{stationsText(slot.stations!)}</span>
      {slot.mode !== "sandbox" && <>
        {" · "}
        <span data-tip={t("savesPanel.cash", { amount: money(slot.cash! * 1e6) })}><Money dollars={slot.cash! * 1e6} /></span>
      </>}
    </div>}
    {!!slot.stations && <div class={"small num " + (overBudget(slot.stations) ? "memory-bad" : "muted")} data-tip={t("savesPanel.memoryTip", { gb: gbText(estimateGB(slot.stations)) })}>{t("savesPanel.memory", { gb: gbText(estimateGB(slot.stations)) })}</div>}
    {slot.cloud?.error === WHY_DAMAGED || slot.cloud?.error === WHY_NEWER || slot.cloud?.error === WHY_TOO_BIG || (slot.cloud?.shared && slot.cloud.error) ? <div class="small bad save-damaged">{whyText(slot.cloud.error)}</div>
      : slot.damaged ? <div class="small bad save-damaged">{t("clockWorker.saveDamaged")}</div>
      : failed ? <div class="small bad save-damaged save-open-failed">{failed}</div> : null}
  </>;
}

/** A saved game's name, with a mark when it is a sandbox (T-728) or a copy of a shared network (T-3115); also the
 * start menu's. While the account keeps games (T-988), a cloud marks a game only on the account and a crossed cloud
 * one only in this browser. `panel`: the saves panel's, where that crossed cloud adds the game to the account. */
export function SlotTitle({ slot, panel }: { slot: SaveSlot; panel?: boolean }) {
  return <strong>{slot.name}{slot.mode === "sandbox" && <span class="save-sandbox small" data-tip={t("savesPanel.sandboxTip")}>{t("savesPanel.sandbox")}</span>}
    {slot.copy && <span class="save-sandbox small" data-tip={slotCopyTip(slot)}>{t("savesPanel.copyMark")}</span>}<CloudMark slot={slot} panel={panel} /></strong>;
}

/** T-988: the account's games are in use here (signed in, a server that keeps them); read as signals. */
function useGamesOn(): CloudContext | null {
  void session.value; void accountState.value; void accountConfig.value;
  const ctx = cloudContext();
  return ctx?.on ? ctx : null;
}

function CloudMark({ slot, panel }: { slot: SaveSlot; panel?: boolean }) {
  const ctx = useGamesOn();
  if (!ctx) return null;
  if (slot.key.startsWith("account:")) return <span class="save-cloud" data-tip={panel ? t("savesPanel.onlineOnly") : t("savesPanel.onAccount")}><Icon.cloud /></span>;
  const noAccount = !slot.cloud?.acct;
  if (tiedTo(slot.cloud, ctx)) return null;
  if (panel && noAccount) return <button class="save-cloud save-add" data-tip={t("savesPanel.addTip")} aria-label={t("savesPanel.addLabel", { name: slot.name })}
    onClick={(e) => { e.stopPropagation(); void addToAccount([slot]); }}><Icon.cloudOff /></button>;
  return <span class="save-cloud" data-tip={t("savesPanel.browserOnly")}><Icon.cloudOff /></span>;
}

/** T-988: after the playing game's "Autosaved", whether its last save reached the account. */
function AccountMark({ slot, now }: { slot: SaveSlot; now: number }) {
  const ctx = useGamesOn(), c = slot.cloud;
  if (!ctx || !tiedTo(c, ctx) || c.gaveWay) return null;
  const tip = c.error === WHY_DAMAGED || c.error === WHY_NEWER ? whyText(c.error) : c.error ? t("savesPanel.notSyncedWhy", { why: whySentence(c.error) }) : t("savesPanel.notSynced");
  if (c.error || !c.okAt) return <span class="save-cloud save-account warn" data-tip={tip}><Icon.cloudOff /></span>;
  return <span class="save-cloud save-account" data-tip={t("savesPanel.syncedAt", { time: atTime(c.okAt, now) })}><Icon.cloud /></span>;
}

/** T-988: another device opened or saved this game in the last ten minutes. */
function Elsewhere({ slot }: { slot: SaveSlot }) {
  const ctx = useGamesOn();
  void accountList.value;
  const at = ctx ? elsewhereAt(slot) : 0;
  return at ? <div class="small muted save-elsewhere" data-tip={t("savesPanel.elsewhereTip", { date: fullDate(at) })}>{t("savesPanel.elsewhere")}</div> : null;
}

/** T-1247: a save's name typed over in place; Enter or leaving the box renames, Escape cancels. */
function NameField({ slot, onDone }: { slot: SaveSlot; onDone: () => void }) {
  const field = useRef<HTMLInputElement>(null);
  const done = useRef(false);
  // the name is put in once, not as `value`, so a render while typing keeps what is typed
  useLayoutEffect(() => {
    const f = field.current;
    if (!f) return;
    f.value = slot.name;
    f.focus();
    f.select();
  }, []);
  const finish = (keep: boolean) => {
    if (done.current) return;
    done.current = true;
    const name = field.current?.value.trim() ?? "";
    if (keep && name && name !== slot.name) manageSaveSlot("rename", slot.key, name);
    onDone();
  };
  return <input ref={field} type="text" class="save-name-field" aria-label={t("savesPanel.nameLabel")} maxLength={80}
    onKeyDown={(e) => {
      if (composing(e)) return;
      if (e.key === "Enter") { e.preventDefault(); finish(true); }
      else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); finish(false); }
    }}
    onBlur={() => finish(true)} />;
}

function panelOpen(id: string, source: Source, stations?: number) {
  return runSave(id, () => prepareOpen(source, { close: () => { savesOpen.value = false; } }), { stations });
}

/** A button that opens another saved game says it saves too, where the click does: a game is being played (not the
 * start menu) and this page can write its slot. */
const openLabel = () => t(!choosing.value && saveSlotsState.value.writable ? "savesPanel.saveAndOpen" : "savesPanel.open");

/** A saved game's buttons, the foot of its card at the right (in line with its other versions). */
function SlotActions({ group, slot, playing, copying, onCopy, onDelete }: { group: GameGroup; slot: SaveSlot; playing: boolean; copying: boolean; onCopy: () => void; onDelete: () => void }) {
  const { block, reason } = saveSlotsState.value;
  const saveTip = block === "watching" && reason ? reason
    : t(block === "otherDevice" ? "savesPanel.saveOtherDevice" : block === "otherTab" || block === "noLease" ? "savesPanel.saveOtherTab" : "savesPanel.saveTip");
  return (
    <div class="save-actions">
      {playing ? <>
        <ShareButton />
        <ShareWithButton group={group} />
        <button class="btn icon save-copy" data-tip={t("savesPanel.copyTip")} aria-label={t("savesPanel.copy")} disabled={copying} onClick={onCopy}><Icon.copy /></button>
        <button class="btn icon save-download" data-tip={t("savesPanel.download")} aria-label={t("savesPanel.download")} onClick={exportGame}><Icon.download /></button>
        <button class="btn icon save-delete" data-tip={t("savesPanel.delete")} aria-label={t("savesPanel.delete")} onClick={onDelete}><Icon.bin /></button>
        <button class="btn text save-now" data-tip={tipKeys(saveTip)} onClick={() => manageSaveSlot("save")}>{t("savesPanel.save")}</button>
      </> : <>
        <ShareWithButton group={group} />
        <button class="btn icon save-download" data-tip={t("savesPanel.download")} aria-label={t("savesPanel.download")}
          disabled={loadingSave(slot.key)} onClick={() => void download(slot.key, slot)}><Icon.download /></button>
        <button class="btn icon save-delete" data-tip={t("savesPanel.delete")} aria-label={t("savesPanel.delete")} onClick={onDelete}><Icon.bin /></button>
        <button class="btn text save-open" disabled={loadingSave(slot.key)} onClick={() => void panelOpen(slot.key, { slot }, slot.stations)}>{openLabel()}</button>
      </>}
    </div>
  );
}

/** One saved game in this browser. */
function SlotCard({ slot, playing, now, writable, renaming, onRename, onRenamed }: { slot: SaveSlot; playing: boolean; now: number; writable: boolean; renaming: boolean; onRename?: () => void; onRenamed: () => void }) {
  const byHand = savedByHand.value;
  const autosaved = playing && writable && !(byHand && Math.abs(byHand - slot.at) < 2000);
  return (
    <div class="save-card">
      <SlotThumb slot={slot} />
      <div class="save-info">
        <div class="save-slot-title">
          {renaming
            ? <NameField slot={slot} onDone={onRenamed} />
            : <span class="save-name" onDblClick={onRename}><SlotTitle slot={slot} panel />{onRename && <button class="save-pen" data-tip={t("savesPanel.rename")} aria-label={t("savesPanel.rename")} onClick={onRename}><Icon.pencil /></button>}</span>}
          {playing && <span class="save-playing small">{t("savesPanel.playing")}</span>}
        </div>
        <SlotFacts slot={slot} now={now} autosaved={autosaved} mark={playing ? <AccountMark slot={slot} now={now} /> : null} />
        {!playing && <Elsewhere slot={slot} />}
      </div>
    </div>
  );
}

/** T-3257: the network being viewed from Community, in no slot: its picture and facts, Download and Save (Save makes
 * it a saved game of the player's, the Playing card from then on). */
function ViewCard({ slot, now }: { slot: SaveSlot; now: number }) {
  return (
    <li class="on save-view" data-slot="">
      <div class="save-card">
        <SlotThumb slot={slot} />
        <div class="save-info">
          <div class="save-slot-title">
            <span class="save-name"><SlotTitle slot={slot} /></span>
            <span class="save-playing small">{t("savesPanel.viewingMark")}</span>
          </div>
          <SlotFacts slot={slot} now={now} unsaved />
        </div>
      </div>
      <div class="save-versions"><div class="save-foot">
        <div class="save-actions">
          <button class="btn icon save-download" data-tip={t("savesPanel.download")} aria-label={t("savesPanel.download")} onClick={exportGame}><Icon.download /></button>
          <button class="btn text save-now" data-tip={tipKeys(t("savesPanel.viewSaveTip"))} onClick={() => manageSaveSlot("save")}>{t("savesPanel.save")}</button>
        </div>
      </div></div>
    </li>
  );
}

// ---------------------------------------------------------------- T-2037: a game's other versions

/** The cards whose other versions are listed, by origin (kept for the visit, in the menu and panel). */
const versionsShown = signal<ReadonlySet<string>>(new Set());

/** Each slot's backups, from storage; null until they are read, or if they can't be. Read again for each new list, so
 * `slots` must be the list as published, not one made in a render. */
export function useBackups(slots: SaveSlot[] | undefined): Record<string, SlotBackup[]> | null {
  const [got, setGot] = useState<Record<string, SlotBackup[]> | null>(null);
  useEffect(() => {
    if (!slots) return;
    let live = true;
    void listAllBackups(slots.map((s) => s.key)).catch(() => null).then((l) => { if (live) setGot(l); });
    return () => { live = false; };
  }, [slots]);
  return got;
}

/** What a version's row says and its place in storage. */
function versionFacts(v: Version): { day?: number; stations?: number; release?: string; tip?: string; cloud?: string } {
  switch (v.kind) {
    case "slot": return { day: v.slot.day, stations: v.slot.stations, release: v.slot.release };
    case "account": return { day: v.game.facts?.day, stations: v.game.facts?.stations, release: v.game.facts?.release, cloud: t("savesPanel.accountCopy") };
    case "backup": return { day: v.backup.day, stations: v.backup.stations, release: v.backup.original ? releaseOf(v.backup.release, v.at) ?? "v0.4" : v.backup.release, tip: v.backup.pull ? t("savesPanel.backupPulled") : t("savesPanel.backupHere") };
    case "accountBackup": return { tip: t("savesPanel.backupAccount"), cloud: t("savesPanel.backupAccount") };
    case "pinned": return { cloud: t("savesPanel.backupAccount") };
  }
}
const versionId = (v: Version) => v.kind === "slot" ? v.slot.key : v.kind === "account" ? "account:" + v.game.id : v.kind === "backup" ? v.backup.key : v.kind === "pinned" ? `account-pinned:${v.game.id}` : `account-backup:${v.game.id}:${v.backup.rev}`; // i18n-ignore (id)

/** "1 other version", "11 other versions". */
const otherVersions = (n: number) => t("savesPanel.otherVersions", { count: n });
/** How many backups go with `copies`, and whether that is all of them. */
const backupsOn = (copies: Copy[]) => ({ count: copies.reduce((n, c) => n + c.backups.length, 0), known: copies.every((c) => c.counted) });

export interface VersionActions { open: (id: string, v: Version) => void; remove: (v: Copy) => Promise<string> }

/** The line at the bottom of a game's card, "2 other versions and 14 backups", and under it, opened, each other copy with
 * its backups indented under it, the backups of the card's own copy first: when it was saved, its day and stations, Open,
 * and for a copy a delete. */
export function VersionsLine({ group, now, act, children }: { group: GameGroup; now: number; act: VersionActions; children?: ComponentChildren }) {
  const [asking, setAsking] = useState<string | null>(null);
  const [msg, setMsg] = useState("");
  const n = group.others.length, count = backupsOn(groupHeads(group)).count;
  const backups = t("savesPanel.backups", { count });
  if (!n && !count && !children && !group.noneLeft) return null;
  const open = versionsShown.value.has(group.origin) !== group.listOpen;
  const toggle = () => {
    const s = new Set(versionsShown.peek());
    if (!s.delete(group.origin)) s.add(group.origin);
    versionsShown.value = s;
  };
  const run = async (p: Promise<string>) => { setMsg(""); const why = await p; if (why) setMsg(why); };
  return <div class="save-versions">
    <div class="save-foot">
      {n + count > 0 && <button class={"save-versions-line small" + (open ? " open" : "")} aria-expanded={open} onClick={toggle}><Icon.chevron />
        {n && count ? t("savesPanel.versionsAndBackups", { versions: otherVersions(n), backups }) : n ? otherVersions(n) : backups}</button>}
      {children}
    </div>
    {group.noneLeft && <div class="small muted save-none-left">{t("savesPanel.noneLeft")}</div>}
    {open && <ul class="save-version-list">
      {[...group.top.backups, ...group.others.flatMap((c): Version[] => [c, ...c.backups])].map((v) => {
        // T-6420: a save the browser cannot read has no Open, and no delete, which would take its backups too
        if (v.kind === "slot" && v.slot.unreadable) return <li key={v.slot.key} data-version={v.slot.key} data-kind="slot">
          <div class="save-version"><span class="small bad">{t("clockWorker.saveDamaged")}</span></div>
        </li>;
        const id = versionId(v), f = versionFacts(v), copy = v.kind === "slot" || v.kind === "account" ? v : null, lastGood = "lastGood" in v;
        return <li key={id} data-version={id} data-kind={v.kind} class={copy ? undefined : "save-backup"}>
          <div class="save-version">
            <span class="small muted num" data-tip={f.tip}>
              {!copy && (lastGood ? t("savesPanel.lastGood") : t("savesPanel.backup")) + " · "}
              {savedWhen(v.at, now)}{f.day !== undefined && <> · {t("savesPanel.day", { day: f.day })}</>}{f.stations !== undefined && <> · {stationsText(f.stations)}</>}<ReleaseTag release={releaseOf(f.release, v.at)} />
              {f.cloud && <span class="save-cloud" data-tip={f.cloud}><Icon.cloud /></span>}
            </span>
            {copy && <button class="btn icon save-delete" data-tip={t("savesPanel.delete")} aria-label={t("savesPanel.deleteVersionLabel")} onClick={() => setAsking(id)}><Icon.bin /></button>}
            <button class="btn text save-version-open" disabled={loadingSave(id)} onClick={() => act.open(id, v)}>{lastGood ? t("savesPanel.openCopy") : openLabel()}</button>
          </div>
          <SaveSays id={id} />
          {copy && asking === id && <VersionDeleteAsk copy={copy} onYes={() => { setAsking(null); void run(act.remove(copy)); }} onKeep={() => setAsking(null)} />}
        </li>;
      })}
    </ul>}
    {msg && <div class="small bad">{msg}</div>}
  </div>;
}

/** T-2784: from this many stations up, deleting a game asks for the count to be typed. */
const TYPE_TO_DELETE = 100;

/** A version's station count where it is known (a slot, an account game, a slot backup). */
const stationsOf = (v: Version): number | undefined => v.kind === "slot" ? v.slot.stations : v.kind === "account" ? v.game.facts?.stations : v.kind === "backup" ? v.backup.stations : undefined;

/** The count a typed confirm asks for: the most stations on any version the delete removes. */
function biggestStations(group: GameGroup): number | undefined {
  const all = groupHeads(group).flatMap((c): Version[] => [c, ...c.backups]).map(stationsOf).filter((n): n is number => n !== undefined);
  return all.length ? Math.max(...all) : undefined;
}

/** The delete question with its two buttons (T-2784: a big game also asks for its station count; T-3787: the biggest version's). Shared by this panel and the start menu. */
export function DeleteAsk({ group, playing = false, yesLabel, keepLabel, yesClass = "", onYes, onKeep }: { group: GameGroup; playing?: boolean; yesLabel: string; keepLabel: string; yesClass?: string; onYes: () => void; onKeep: () => void }) {
  const stations = biggestStations(group);
  const [typed, setTyped] = useState("");
  const gate = stations !== undefined && stations >= TYPE_TO_DELETE;
  const ok = !gate || typed.trim() === String(stations);
  useAccountCounted();
  return <>
    <p>{deleteGroupQuestion(group, playing)}</p>
    <DeleteTooLine copies={groupHeads(group)} />
    {gate && <label class="delete-type"><span>{t(group.others.length || group.top.backups.length ? "savesPanel.typeToDeleteBiggest" : "savesPanel.typeToDelete", { count: stations })}</span>
      <input type="text" inputMode="numeric" value={typed} autocomplete="off" onInput={(e) => setTyped((e.target as HTMLInputElement).value)} /></label>}
    <div class="pane-foot"><button class={"btn text danger " + yesClass} disabled={!ok} onClick={onYes}>{yesLabel}</button><button class="btn text" onClick={onKeep}>{keepLabel}</button></div>
  </>;
}

/** Under a delete question, for a game shared with friends. */
const DeleteTooLine = ({ copies }: { copies: Copy[] }) => sharedAs(gameIds(copies)) ? <p>{t("withFriends.deleteToo")}</p> : null;

/** The account's games listed again as a delete is asked about, so the question counts the backups there now. */
const useAccountCounted = () => useEffect(() => void refreshAccountGames(), []);

/** Where `copies` are deleted from: a slot tied to an account takes that game along, signed in or not. */
function deletedFrom(copies: Copy[]): "browser" | "account" | "both" {
  const browser = copies.some((c) => c.kind === "slot"), account = copies.some((c) => c.kind === "account" || tieOf(c.slot.cloud));
  return !browser ? "account" : account ? "both" : "browser";
}

/** The question under one copy's row; a copy with TYPE_TO_DELETE stations or more asks for its count. */
function VersionDeleteAsk({ copy, onYes, onKeep }: { copy: Copy; onYes: () => void; onKeep: () => void }) {
  const stations = stationsOf(copy), { count, known } = backupsOn([copy]), where = deletedFrom([copy]);
  const [typed, setTyped] = useState("");
  const gate = stations !== undefined && stations >= TYPE_TO_DELETE;
  const ok = !gate || typed.trim() === String(stations);
  useAccountCounted();
  return <div class="callout bad">
    <p>{count || !known ? t("savesPanel.deleteVersionBackupsQuestion", { backups: t("savesPanel.itsBackups", { known, count }), where }) : t("savesPanel.deleteVersionQuestion", { where })}</p>
    <DeleteTooLine copies={[copy]} />
    {gate && <label class="delete-type"><span>{t("savesPanel.typeToDeleteVersion", { count: stations })}</span>
      <input type="text" inputMode="numeric" value={typed} autocomplete="off" onInput={(e) => setTyped((e.target as HTMLInputElement).value)} /></label>}
    <div class="pane-foot"><button class="btn text danger" disabled={!ok} onClick={onYes}>{t("savesPanel.deleteVersion")}</button><button class="btn text" onClick={onKeep}>{t("savesPanel.keepIt")}</button></div>
  </div>;
}

/** The question before a card's game is deleted with every version (T-2037). */
function deleteGroupQuestion(group: GameGroup, playing = false): string {
  const name = group.top.kind === "slot" ? group.top.slot.name : group.top.game.name;
  const heads = groupHeads(group), n = group.others.length, { count, known } = backupsOn(heads);
  const versions = otherVersions(n), backups = count || !known ? t(n ? "savesPanel.allBackups" : "savesPanel.itsBackups", { known, count }) : "";
  const what = n && backups ? t("savesPanel.deleteWhatAll", { name, versions, backups }) : backups ? t("savesPanel.deleteWhatBackups", { name, backups })
    : n ? t("savesPanel.deleteWhatMore", { name, versions }) : t("savesPanel.deleteWhat", { name });
  return t("savesPanel.deleteGameQuestion", { playing, what, where: deletedFrom(heads) });
}

/** The head's icon: signed out a crossed cloud that opens Sign in, signed in a cloud that opens the
 * account; where there are no accounts, a crossed cloud only while the browser may drop the saves. */
function HeadMark() {
  const s = session.value;
  if (accountState.value === "on") {
    const a = s?.account;
    const tip = a ? loginText() : t("savesPanel.signedOutTip");
    return <button class="btn icon save-head-mark" data-tip={tip} aria-label={a ? t("savesPanel.account") : t("savesPanel.signIn")} onClick={() => (accountOpen.value = true)}>{a ? <Icon.cloud /> : <Icon.cloudOff />}</button>;
  }
  if (storageKept.value === false) return <span class="save-head-mark" data-tip={t("savesPanel.mayBeLost")}><Icon.cloudOff /></span>;
  return null;
}

/** The browser's file picker for a .save file; also the start menu's (T-1612). */
export function pickSaveFile(onFile: (file: File) => void) {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".save";
  input.onchange = () => { if (input.files?.[0]) onFile(input.files[0]); };
  input.click();
}

/** "New York copy" for the game being played; "" when it has no slot (a test page). */
const copyName = (name: string | undefined) => (name ? t("savesPanel.copyName", { name }).slice(0, 80) : "");

function ActiveMods() {
  const money = moneyState.value;
  if (!money?.modded || money.game !== saveSlotsState.value.game) return null;
  return <div class="small" style={{ overflowWrap: "anywhere" }}>
    {t("savesPanel.modded", { name: money.modded.join(", ") })}
  </div>;
}

function NewGame({ onBack }: { onBack: () => void }) {
  const [draft] = useState(newGameDraft);
  return <NewGameSheet heading={false} draft={draft} onBack={onBack}
    onStart={(game) => { endSaveRun(); newGame(game, "", startAtPicked()); savesOpen.value = false; }}>
    <ModButton draft={draft} />
  </NewGameSheet>;
}

function Saves({ onNewGame }: { onNewGame: () => void }) {
  const [rename, setRename] = useState<string | null>(null);
  const [removing, setRemoving] = useState<string | null>(null);
  // the slot a copy was made from, until the copy is the slot played (its name then opens for typing)
  const [copyFrom, setCopyFrom] = useState<string | null>(null);
  // "2 min ago" moves on while the panel is open
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 20_000);
    return () => clearInterval(t);
  }, []);
  const saves = saveSlotsState.value;
  useEffect(() => {
    if (copyFrom === null) return;
    if (saves.active !== copyFrom) { setRename(saves.active); setCopyFrom(null); }
    else if (saves.error) setCopyFrom(null);
  }, [saves]);
  const at = lastSaved.value ?? 0;
  const ctx = useGamesOn();
  void accountList.value;
  const pick = () => pickSaveFile((file) => void panelOpen("file", file));
  const copy = () => {
    setCopyFrom(saves.active);
    manageSaveSlot("create", undefined, copyName(saves.slots.find((s) => s.key === saves.active)?.name));
  };
  const shownNow = Math.max(now, at);
  // T-5215: the slots and account games the beta offers copies of
  const [otherSlots, setOtherSlots] = useState<OtherSlot[]>([]);
  useEffect(() => {
    let live = true;
    void listOtherSlots().then((s) => { if (live) setOtherSlots(s); });
    return () => { live = false; };
  }, []);
  // T-2037: one card per game
  const backups = useBackups(saves.slots);
  const groups = groupVersions(saves.slots, ctx ? accountOnly(saves.slots) : [], accountHeld(), backups, damagedAccount.value, saves.active);
  const actions = (group: GameGroup): VersionActions => ({
    open: (id, version) => panelOpen(id, { group, version }),
    remove: (v) => removeVersions([v]),
  });
  // T-2738: every slot and account game of the game, the one being played last (the page then leaves it)
  const [removed, setRemoved] = useState("");
  const removeVersions = async (versions: Copy[]) => {
    setRemoved("");
    const playing = versions.some((v) => v.kind === "slot" && v.slot.key === saves.active);
    if (playing) endSaveRun();
    const why = await deleteVersions(versions, saves.active);
    if (playing) manageSaveSlot("delete", saves.active);
    return why;
  };
  const removeGroup = async (g: GameGroup) => { setRemoved(await removeVersions(groupHeads(g))); void deleteClipsOf(g.origin); };
  const otherAccount = ctx ? accountOtherOnly(otherSlots) : [];
  return (
    <>
      {BETA_BUILD && <div class="beta-bar">
        <span class="beta-badge" data-tip={t("beta.topTip")}>{t("beta.badge")}</span>
        <a class="start-link beta-back" href={otherChannelHref()} onClick={(e) => {
          if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
          e.preventDefault();
          saveAndReturn();
        }}>{t("beta.saveAndReturnTo04")}</a>
      </div>}
      {!saves.writable && saves.reason && !saves.viewing && <p class="callout bad">{saves.reason}</p>}
      {saves.error && <p class="callout bad">{saves.error}</p>}
      {removed && <p class="callout bad save-delete-failed">{removed}</p>}
      <div class="save-files">
        <button class="btn text save-new" onClick={onNewGame}>{t("savesPanel.newGame")}</button>
        <button class="btn text" data-tip={t("savesPanel.openFileTip")} disabled={loadingSave("file")} onClick={pick}>{t("savesPanel.openFile")}</button>
        {/* a test page's game has no card to copy it from */}
        {!saves.viewing && !saves.slots.some((s) => s.key === saves.active) && <button class="btn icon save-copy" data-tip={t("savesPanel.copy")} aria-label={t("savesPanel.copy")} disabled={copyFrom !== null} onClick={copy}><Icon.copy /></button>}
        {/* T-3722: from the moment a game is picked, its load included (a big save's first trips take a minute or more) */}
        {!choosing.value && <MainMenuButton />}
      </div>
      <SaveSays id="file" />
      <ul class="save-slots">
        {saves.viewing && <ViewCard slot={saves.viewing} now={shownNow} />}
        {groups.map((g) => {
          const top = g.top, slot = top.kind === "slot" ? top.slot : cardOf(top.game), playing = slot.key === saves.active;
          return <li key={g.origin} data-origin={g.origin} {...(top.kind === "slot" ? { "data-slot": slot.key } : { "data-account": top.game.id })} class={playing ? "on" : ""}>
            {top.kind === "slot"
              ? <SlotCard slot={slot} playing={playing} now={shownNow} writable={saves.writable} renaming={rename === slot.key}
                onRename={slot.cloud?.shared && (slot.cloud.local || !playing || !saves.writable) ? undefined : () => setRename(slot.key)} onRenamed={() => setRename(null)} />
              : <AccountCard slot={slot} now={shownNow} />}
            {playing && <ActiveMods />}
            <VersionsLine group={g} now={shownNow} act={actions(g)}>
              {top.kind === "slot"
                ? <SlotActions group={g} slot={slot} playing={playing} copying={copyFrom !== null} onCopy={copy} onDelete={() => setRemoving(g.origin)} />
                : <AccountActions group={g} game={top.game} slot={slot} onDelete={() => setRemoving(g.origin)} />}
            </VersionsLine>
            <SaveSays id={slot.key} />
            {removing === g.origin && <div class="callout bad">
              <DeleteAsk group={g} playing={playing} yesLabel={t("savesPanel.deleteGame")} keepLabel={t("savesPanel.keepIt")} onYes={() => { void removeGroup(g); setRemoving(null); }} onKeep={() => setRemoving(null)} />
            </div>}
          </li>;
        })}
      </ul>
      <SharedWithMe open={panelOpen} label={openLabel()} />
      {(otherSlots.length > 0 || otherAccount.length > 0) && <>
        <h3 class="save-other-head">{t("beta.copyFrom04")}</h3>
        <ul class="save-slots save-other-slots">
          {otherSlots.map((slot) => <OtherItem key={slot.db + slot.key} id={`other:${slot.db}:${slot.key}`} slot={slot} source={{ other: slot }} now={shownNow} />)}
          {otherAccount.map((game) => <OtherItem key={game.id} id={`other-acct:${game.id}`} slot={cardOf(game)} source={{ game }} now={shownNow} />)}
        </ul>
      </>}
    </>
  );
}

function OtherItem({ id, slot, source, now }: { id: string; slot: SaveSlot; source: Source; now: number }) {
  const open = () => void panelOpen(id, source, slot.stations);
  return <li data-other={id}>
    <div class="save-card">
      <SlotThumb slot={slot} />
      <div class="save-info">
        <div class="save-slot-title"><span class="save-name"><SlotTitle slot={slot} /></span></div>
        <SlotFacts slot={slot} now={now} />
      </div>
    </div>
    <div class="save-versions"><div class="save-foot">
      <div class="save-actions">
        <button class="btn text save-open" disabled={loadingSave(id)} data-tip={t("beta.copyFrom04Tip")} onClick={open}>{t("beta.copyOpen")}</button>
      </div>
    </div></div>
    <SaveSays id={id} />
  </li>;
}

/** T-988: a game on the account and not in this browser; Open downloads it into a new slot. */
function AccountCard({ slot, now }: { slot: SaveSlot; now: number }) {
  return (
    <div class="save-card">
      <SlotThumb slot={slot} />
      <div class="save-info">
        <div class="save-slot-title"><span class="save-name"><SlotTitle slot={slot} panel /></span></div>
        <SlotFacts slot={slot} now={now} />
      </div>
    </div>
  );
}

function AccountActions({ group, slot, game, onDelete }: { group: GameGroup; slot: SaveSlot; game: AccountGame; onDelete: () => void }) {
  return (
    <div class="save-actions">
      <ShareWithButton group={group} />
      {/* T-4126: also a copy that does not open (damaged, or from a newer version), to send in */}
      <button class="btn icon save-download" data-tip={t("savesPanel.download")} aria-label={t("savesPanel.download")}
        disabled={loadingSave(slot.key)} onClick={() => void download(slot.key, slot, game)}><Icon.download /></button>
      <button class="btn icon save-delete" data-tip={t("savesPanel.delete")} aria-label={t("savesPanel.delete")} onClick={onDelete}><Icon.bin /></button>
      <button class="btn text save-open" disabled={loadingSave(slot.key)} onClick={() => void panelOpen(slot.key, { game }, slot.stations)}>{openLabel()}</button>
    </div>
  );
}

// ---------------------------------------------------------------- T-1447: copying a selection into another game

/** The copy mode: every game but the one being played, each with Copy here. */
function CopyTo() {
  const saves = saveSlotsState.value;
  const ctx = useGamesOn();
  void accountList.value;
  const now = Date.now();
  const groups = groupVersions(saves.slots, ctx ? accountOnly(saves.slots) : [], accountHeld(), null, damagedAccount.value, saves.active)
    .filter((g) => !(g.top.kind === "slot" && g.top.slot.key === saves.active));
  return (
    <>
      <p class="small muted save-copy-lead">{t("copyPanel.lead")}</p>
      {!groups.length && <p class="small muted">{t("copyPanel.none")}</p>}
      <ul class="save-slots">
        {groups.map((g) => {
          const top = g.top, slot = top.kind === "slot" ? top.slot : cardOf(top.game);
          return <li key={g.origin} data-origin={g.origin}>
            {top.kind === "slot"
              ? <SlotCard slot={slot} playing={false} now={now} writable={saves.writable} renaming={false} onRenamed={() => {}} />
              : <AccountCard slot={slot} now={now} />}
            <div class="save-versions"><div class="save-foot"><CopyActions group={g} slot={slot} /></div></div>
            <SaveSays id={slot.key} />
          </li>;
        })}
      </ul>
    </>
  );
}

/** Copy here, then what it did and Open. */
function CopyActions({ group, slot }: { group: GameGroup; slot: SaveSlot }) {
  const [state, setState] = useState<"" | "busy" | "done">("");
  const [msg, setMsg] = useState("");
  const copy = async () => {
    setState("busy");
    setMsg("");
    const r = await copyPickTo(group.origin);
    setState(r.ok ? "done" : "");
    // T-5458: what was left out says why
    const left = () => [t("copyPanel.copiedLeft", { count: r.left }), describeIssues(r.why)].filter(Boolean).join(" ");
    setMsg(!r.ok ? t("copyPanel.failed") : r.left ? left() : t("copyPanel.copied"));
  };
  const open = () => void panelOpen(slot.key, group.top, slot.stations);
  return (
    <div class="save-actions">
      {msg && <span class={"small" + (state === "done" ? " muted" : " bad")}>{msg}</span>}
      {state === "done"
        ? <button class="btn text save-open" disabled={loadingSave(slot.key)} onClick={open}>{openLabel()}</button>
        : <button class="btn text save-open" disabled={state === "busy"} onClick={() => void copy()}>{t("copyPanel.copyHere")}</button>}
    </div>
  );
}

/** T-2850: at the right of the New game row while a game is open: the game is saved and the page goes to the start menu. */
function MainMenuButton() {
  return <button class="btn icon save-main-menu" data-tip={t("savesPanel.mainMenu")} aria-label={t("savesPanel.mainMenu")}
    onClick={() => { endSaveRun(); savesOpen.value = false; leaveToMenu(() => {}); }}><Icon.leaveGroup /></button>;
}

/** The modal. */
export function SavesPanel() {
  const open = savesOpen.value;
  // T-728: New game shows the new game sheet in the panel's place
  const [sheet, setSheet] = useState(false);
  // T-1447: the Copy button opens the panel as the copy mode
  const copyMode = copying.value !== null;
  useEffect(() => { if (!open) { setSheet(false); copying.value = null; sharingIds.value = null; } }, [open]);
  useEffect(() => { if (open) { manageSaveSlot("refresh"); void refreshAccountGames(); void refreshMyShares(); } }, [open]);
  return (
    <>
      <Modal open={open} onClose={() => { endSaveRun(); savesOpen.value = false; }} title={copyMode ? t("copyPanel.title") : sheet ? t("savesPanel.newGame") : t("savesPanel.title")} head={sheet || copyMode ? null : <><CommunityButton /><HeadMark /></>}>
        {copyMode ? <CopyTo /> : sheet
          ? <NewGame onBack={() => setSheet(false)} />
          : <Saves onNewGame={() => { endSaveRun(); setSheet(true); }} />}
      </Modal>
      <ShareWithWindow />
    </>
  );
}
