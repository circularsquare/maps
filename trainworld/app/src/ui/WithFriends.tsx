// T-5138: sharing a game with friends: the button on a saved game's card, the window it opens, and the list of games
// friends share with the player (the saves panel and the start menu).

import { effect, signal } from "@preact/signals";
import { useEffect, useState } from "preact/hooks";
import { accountId } from "../game/account";
import { accountList, refreshAccountGames } from "../game/accountGames";
import { myShares } from "../game/community";
import { dailyOn } from "../game/dailyShare";
import { money } from "../game/format";
import { banned, friendsView, loadFriends } from "../game/friends";
import { gameIds, leaveShared, markSeen, nameList, newestShared, seenAt, sharedAs, sharedRows, sharingOn, shareWith, type SharedRow } from "../game/withFriends";
import { saveSlotsState } from "../workers/clockClient";
import { whySentence, WHY_DAMAGED, WHY_TOO_BIG } from "../workers/cloud";
import { groupHeads, type GameGroup } from "../workers/versions";
import { t } from "../i18n";
import { Named } from "./Flag";
import { Confirm, Friends, type Question } from "./Friends";
import { Modal } from "./Modal";
import { Money } from "./MoneyText";
import { cityList } from "./SavesPanel";
import { loadingSave, SaveSays, type Source } from "./saveRun";
import { Icon } from "./widgets";

const MAX_FRIENDS = 5;

/** The games the window is about (the card's copies); null closed. */
export const sharingIds = signal<string[] | null>(null);
effect(() => { void accountId.value; sharingIds.value = null; });

export function ShareWithButton({ group }: { group: GameGroup }) {
  if (!sharingOn()) return null;
  const ids = gameIds(groupHeads(group));
  if (!ids.length) return null;
  const shared = sharedAs(ids);
  const tip = !shared ? t("withFriends.title") : shared.people.length ? t("withFriends.with", { names: nameList(shared.people) }) : t("withFriends.nobody");
  return <button class={"btn icon save-friends" + (shared ? " on" : "")} data-tip={tip} aria-label={t("withFriends.title")}
    onClick={() => (sharingIds.value = ids)}><Icon.personPlus /></button>;
}

export function ShareWithWindow() {
  const ids = sharingIds.value;
  return <Modal open={!!ids} onClose={() => (sharingIds.value = null)} title={t("withFriends.title")}>
    {ids && <ShareWith ids={ids} />}
  </Modal>;
}

function ShareWith({ ids }: { ids: string[] }) {
  /** whether the games asked for as the window opened came; null while asking */
  const [listed, setListed] = useState<boolean | null>(null);
  /** only the ticks the player changed, so a newer list still moves the rest */
  const [ticked, setTicked] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [question, confirm] = useState<Question | null>(null);
  const view = friendsView.value;
  const friends = view?.on && !banned.value ? view.friends : [];
  const list = accountList.value;
  const shared = sharedAs(ids);
  /** which of the card's games the window is about, by the list as it is now */
  const gameNow = () => sharedAs(ids)?.game ?? ids.find((id) => accountList.peek()?.games.some((g) => g.id === id));
  const game = gameNow();

  const run = async (action: () => Promise<unknown>) => {
    setBusy(true);
    setError("");
    try { await action(); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  };
  const askList = async () => {
    const came = await refreshAccountGames().catch(() => false);
    setListed(came);
    return came;
  };
  useEffect(() => {
    void askList();
    // without ticks to show, `Friends` is mounted and loads them itself
    if (friends.length) void run(loadFriends);
  }, []);

  /** who has it and who would after Save, by the lists as they are now */
  const choice = () => {
    const kept = sharedAs(ids)?.people ?? [];
    const people = friends.filter((f) => ticked[f.id] ?? kept.some((p) => p.id === f.id)).map((f) => f.id);
    return { kept, people, removed: kept.filter((p) => !people.includes(p.id)) };
  };
  const send = async (to: string, people: string[]) => {
    await shareWith(to, people);
    setTicked({});
  };
  const save = () => run(async () => {
    // an old list would put back a friend who left
    if (!listed && !await askList()) return;
    // gone from the fresh list: the window now says why
    const to = gameNow();
    if (!to) return;
    const { people, removed } = choice();
    if (!removed.length) await send(to, people);
    else confirm({ title: t("withFriends.removeQuestion", { names: nameList(removed) }), yes: t("withFriends.remove"), no: t("community.reportCancel"), action: () => send(to, people) });
  });
  const stop = () => confirm({ title: t("withFriends.stopQuestion"), yes: t("community.stop"), no: t("community.reportCancel"), action: () => send(game!, []) });

  const down = listed === false && <p class="acct-msg bad" role="alert">{t("account.unreachable")}</p>;
  if (!list || !game) {
    if (listed === null) return <p class="small muted">{t("leaderboard.loading")}</p>;
    if (!list || !listed) return down || null;
    const why = saveSlotsState.value.slots.find((s) => s.cloud?.id && ids.includes(s.cloud.id))?.cloud?.error;
    return <p>{why === WHY_TOO_BIG || why === WHY_DAMAGED ? whySentence(why) : t("community.errNoGame")}</p>;
  }

  const { kept, people, removed } = choice();
  const changed = removed.length > 0 || people.length !== kept.length;
  const share = myShares.value.find((r) => r.game === game);
  const ticks = friends.length > 0;
  return <>
    <p>{t("withFriends.about")}</p>
    <p>{t("withFriends.aboutCopy")}</p>
    {share && dailyOn(game, share.id) && <p>{t("withFriends.daily")}</p>}
    {shared && !shared.people.length && <p class="muted">{t("withFriends.nobody")}</p>}
    {ticks ? <>
      <div class="share-ticks">
        {friends.map((f) => {
          const on = people.includes(f.id);
          return <label class="check" key={f.id}>
            <input type="checkbox" checked={on} disabled={busy || listed === null || (!on && people.length >= MAX_FRIENDS)}
              onChange={(e) => setTicked({ ...ticked, [f.id]: e.currentTarget.checked })} />
            <span><Named name={f.name} flag={f.flag} /></span>
          </label>;
        })}
      </div>
      <p class="small muted">{t("withFriends.limit")}</p>
    </> : <>
      {!!shared?.people.length && <p>{t("withFriends.with", { names: nameList(shared.people) })}</p>}
      <Friends />
    </>}
    {error ? <p class="acct-msg bad" role="alert">{error}</p> : ticks && down}
    {(ticks || shared) && <div class="pane-foot">
      {ticks && <button type="button" class="btn text share-save" disabled={busy || listed === null || !changed} onClick={() => void save()}>{shared ? t("savesPanel.save") : t("withFriends.share")}</button>}
      {shared && <button type="button" class="btn text share-stop" disabled={busy || listed === null} onClick={stop}>{t("community.stop")}</button>}
    </div>}
    {question && <Confirm question={question} cancel={() => confirm(null)} submit={() => { confirm(null); void run(question.action); }} />}
  </>;
}

type OpenRow = { open: (id: string, source: Source, stations?: number) => unknown; label: string };
/** The games friends share with the player; nothing at all when there are none. */
export function SharedWithMe(props: OpenRow & { start?: boolean }) {
  // keyed by account: what was new is taken as the list is first shown, and stays marked while it is open
  return <SharedList key={accountId.value} {...props} />;
}

function SharedList({ start, open, label }: OpenRow & { start?: boolean }) {
  const rows = sharedRows(), newest = newestShared();
  const [before] = useState(seenAt);
  const [question, confirm] = useState<Question | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => markSeen(newest), [newest]);
  const leave = (r: SharedRow) => confirm({
    title: t("withFriends.leaveQuestion", { game: r.name }), yes: t("withFriends.leave"), no: t("community.reportCancel"),
    action: () => leaveShared(r.map),
  });
  const submit = async (q: Question) => {
    confirm(null);
    setError("");
    setBusy(true);
    try { await q.action(); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  };
  if (!rows.length) return null;
  const Head = start ? "h2" : "h3";
  return <div class="shared-with-me">
    <Head class={start ? "start-head" : "save-other-head"}>{t("withFriends.heading")}</Head>
    {error && <p class="acct-msg bad" role="alert">{error}</p>}
    <ul class="shared-list">
      {rows.map((r) => {
        const cities = cityList(r.cities), id = `shared:${r.map}`;
        return <li key={r.map} data-shared={r.map}>
          <div class="save-info">
            <div><strong>{r.name}</strong>{r.at > before && <span class="fb-dot inline" role="img" aria-label={t("withFriends.dot")} data-tip={t("withFriends.dot")} />}</div>
            <div class="small muted">{t("withFriends.from", { name: r.from || t("community.anon") })}</div>
            <div class="small muted num">{r.day !== undefined && t("savesPanel.day", { day: r.day })}{r.day !== undefined && cities && " · "}{cities}</div>
            <div class="small muted num">{r.lines !== undefined && t("savesPanel.lines", { count: r.lines })}{r.lines !== undefined && r.cash !== undefined && " · "}{r.cash !== undefined && <span data-tip={t("savesPanel.cash", { amount: money(r.cash * 1e6) })}><Money dollars={r.cash * 1e6} /></span>}</div>
          </div>
          <button type="button" class="btn text shared-leave" disabled={busy} onClick={() => leave(r)}>{t("withFriends.leave")}</button>
          <button type="button" class="btn text save-open" disabled={busy || loadingSave(id)} onClick={() => void open(id, { shared: r }, r.stations)}>{label}</button>
          <SaveSays id={id} />
        </li>;
      })}
    </ul>
    {question && <Confirm question={question} cancel={() => confirm(null)} submit={() => void submit(question)} />}
  </div>;
}
