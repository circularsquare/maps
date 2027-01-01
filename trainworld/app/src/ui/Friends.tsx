import type { ComponentChildren } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { accountOpen, boardSetting, friendsState, session, setDisplayName } from "../game/account";
import { ask, banned, block, drop, findPeople, friendsOn, friendsView, loadFriends, report, turnOff, turnOn, unblock, type Person, type Reason } from "../game/friends";
import { composing } from "../game/keys";
import { t } from "../i18n";
import { ReportAsk } from "./Community";
import { FindInput } from "./FindInput";
import { Named } from "./Flag";
import { useModalDialog } from "./Modal";
import { useDismiss } from "./useDismiss";
import { Icon } from "./widgets";

type Action = () => Promise<void>;
export type Question = { title: string; yes: string; no: string; action: Action };

export function Confirm({ question, cancel, submit }: { question: Question; cancel: () => void; submit: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useModalDialog(dialog, true);
  return <dialog class="confirmation" ref={dialog} aria-labelledby="friend-title"
    onCancel={(e) => { e.preventDefault(); cancel(); }} onKeyDown={(e) => e.stopPropagation()}>
    <h2 id="friend-title">{question.title}</h2>
    <div class="confirmation-actions">
      <button type="button" class="btn text" onClick={cancel}>{question.no}</button>
      <button type="button" class="btn text danger" onClick={submit}>{question.yes}</button>
    </div>
  </dialog>;
}

/** Settings' Turn off friends, there only while they are on, so nobody presses it in passing; it asks first. */
export function TurnOffFriends() {
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  if (!friendsOn() || !friendsState.value?.on) return null;
  const submit = () => {
    setAsking(false);
    setBusy(true);
    setError("");
    turnOff().catch((e) => setError(e.message)).finally(() => setBusy(false));
  };
  return <>
    <div class="game-mode"><button type="button" class="btn text" disabled={busy} onClick={() => setAsking(true)}>{t("friends.off")}</button></div>
    {error && <p class="acct-msg bad" role="alert">{error}</p>}
    {asking && <Confirm question={{ title: t("friends.offQuestion"), yes: t("friends.turnOff"), no: t("friends.keep"), action: turnOff }} cancel={() => setAsking(false)} submit={submit} />}
  </>;
}

/** The way into an account from Friends: once signed in the account window closes, back onto what asked. */
function SignIn() {
  useEffect(() => () => { if (session.peek()) accountOpen.value = false; }, []);
  return <><p>{t("friends.signIn")}</p><button type="button" class="btn text" onClick={() => { accountOpen.value = true; }}>{t("accountPanel.signIn")}</button></>;
}

/** A person's gray dots and what is behind them; an item with nothing to click is only said. */
function More({ name, items, disabled }: { name: string; items: { label: string; click?: () => void }[]; disabled: boolean }) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLSpanElement>(null), dots = useRef<HTMLButtonElement>(null), menu = useRef<HTMLDivElement>(null);
  useDismiss(box, open, () => { setOpen(false); dots.current?.focus(); });
  useEffect(() => { if (open) menu.current?.scrollIntoView({ block: "nearest" }); }, [open]);
  const label = [name, ...items.filter((i) => i.click).map((i) => i.label)].join(", ");
  return <span class="cm-more" ref={box}>
    <button type="button" class="btn icon" ref={dots} aria-label={label} aria-expanded={open} disabled={disabled} onClick={() => setOpen(!open)}><Icon.dots /></button>
    {open && <div class="cm-more-menu" ref={menu} role="group" aria-label={label}>
      {items.map(({ label, click }) => click
        // the dots take the focus first, so the question hands it back to something still there
        ? <button type="button" class="btn text" onClick={() => { setOpen(false); dots.current?.focus(); click(); }}>{label}</button>
        : <span class="muted">{label}</span>)}
    </div>}
  </span>;
}

/** The box and, once a search has answered, what it found in place of `children`, so nobody is on the tab twice. */
function Search({ row, message, children }: { row: (p: Person) => preact.JSX.Element; message: ComponentChildren; children: ComponentChildren }) {
  const [typed, setTyped] = useState("");
  const [people, setPeople] = useState<Person[]>();
  const [error, setError] = useState("");
  const view = friendsView.value;
  const query = typed.trim();
  const [submitted, setSubmitted] = useState("");
  useEffect(() => {
    setPeople(undefined);
    setError("");
    if (!query) return;
    let live = true;
    const search = () => findPeople(query).then((list) => { if (live) setPeople(list); }, (e) => { if (live) setError(e.message); });
    const timer = window.setTimeout(search, submitted === query ? 0 : 600);
    return () => { live = false; clearTimeout(timer); };
  }, [query, submitted]);
  const visible = view?.on ? people?.filter((p) => !view.blocked.some((b) => b.id === p.id)) : undefined;
  const change = (s: string) => { setTyped(s); setSubmitted(""); };
  return <>
    <FindInput type="search" class="new-game-find" wrap="cm-find-person" maxLength={40} placeholder={t("friends.find")}
      aria-label={t("friends.find")} data-tip={t("friends.whole")} value={typed} onClear={() => change("")}
      onInput={(e) => change(e.currentTarget.value)} onKeyDown={(e) => {
        if (composing(e)) return;
        if (e.key === "Enter") { e.preventDefault(); setSubmitted(query); }
        if (e.key === "Escape" && typed) { e.preventDefault(); e.stopPropagation(); change(""); }
      }} />
    {error && <p class="acct-msg bad">{error}</p>}
    {message}
    {!visible ? children : visible.length ? visible.map(row) : <p class="muted">{t("friends.nobody")}</p>}
  </>;
}

export function Friends() {
  const owner = session.value;
  const view = friendsView.value, setting = boardSetting.value;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [name, setName] = useState("");
  const [needName, setNeedName] = useState(false);
  const [question, confirm] = useState<Question | null>(null);
  const [reporting, setReporting] = useState<Person | null>(null);
  const run = async (action: Action) => {
    setBusy(true);
    setError("");
    try { await action(); }
    catch (e) {
      const err = e as Error & { code?: string };
      if (err.code === "need-name" || err.code === "bad-name") setNeedName(true);
      if (err.code !== "need-name") setError(err.message);
    } finally { setBusy(false); }
  };
  useEffect(() => {
    if (owner) void run(loadFriends);
  }, [owner]);
  const button = (label: string, click: () => void) => <button type="button" class="btn text" disabled={busy} onClick={click}>{label}</button>;
  if (!owner) return <SignIn />;
  if (banned.value) return <p class="acct-msg bad">{t("community.errBanned")}</p>;
  const message = error && <p class="acct-msg bad" role="alert">{error}</p>;
  if (!view) return message || <p class="small muted">{t("leaderboard.loading")}</p>;
  if (!view.on) {
    const rename = needName || (setting !== null && (!setting.name || setting.nameHidden));
    const enable = async () => {
      if (rename) {
        await setDisplayName(name.trim());
        setNeedName(false);
      }
      if (session.peek() === owner) await turnOn();
    };
    return <>
      <p>{t("friends.intro")}</p>
      {setting?.nameHidden && <p class="acct-msg bad">{t("accountPanel.nameHidden")}</p>}
      <div class="cm-person">
        {rename && <input maxLength={24} class="new-game-find" placeholder={t("leaderboard.name")} aria-label={t("leaderboard.name")}
          value={name} disabled={busy} onInput={(e) => setName(e.currentTarget.value)} />}
        <button type="button" class="btn text save-open" disabled={busy || (rename && !name.trim())} onClick={() => void run(enable)}>{t("friends.on")}</button>
      </div>
      {message}
    </>;
  }
  const cancel = t("community.reportCancel");
  /** One row for a person wherever they show, by where they stand with the player. */
  const row = (found: Person) => {
    const at = <G extends string>(group: G, list: Person[]) => { const p = list.find((o) => o.id === found.id); return p && { group, p }; };
    const { group, p } = at("friend", view.friends) ?? at("asked", view.asked) ?? at("request", view.requests) ?? { group: "new" as const, p: found };
    const { id, name } = p;
    return <div class="cm-person" key={id}>
      <strong><Named name={name} flag={p.flag} /></strong>
      {p.shares > 0 && <span class="small muted">{t("friends.count", { count: p.shares })}</span>}
      {group === "asked" && <span class="muted">{t("friends.asked")}</span>}
      {(group === "new" || group === "request") && button(group === "new" ? t("friends.add") : t("friends.accept"), () => run(() => ask(id)))}
      {group === "request" && button(t("friends.decline"), () => run(() => drop(id)))}
      {(group === "request" || group === "friend") && <More name={name} disabled={busy} items={[
        ...(group === "friend" ? [{ label: t("friends.remove"), click: () => confirm({ title: t("friends.removeQuestion", { name }), yes: t("friends.remove"), no: cancel, action: () => drop(id) }) }] : []),
        { label: t("friends.block"), click: () => confirm({ title: t("friends.blockQuestion", { name }), yes: t("friends.block"), no: cancel, action: () => block(id) }) },
        p.reported ? { label: t("community.reported") } : { label: t("community.report"), click: () => setReporting(p) },
      ]} />}
    </div>;
  };
  return <>
    <Search row={row} message={message}>
      {(view.requests.length > 0 || view.asked.length > 0) && <>
        <h3>{t("friends.requests")}</h3>
        {view.requests.map(row)}
        {view.asked.map(row)}
      </>}
      <h3>{t("friends.friends")}</h3>
      {view.friends.length ? view.friends.map(row) : <p class="muted">{t("friends.empty")}</p>}
    </Search>
    {view.blocked.length > 0 && <>
      <h3>{t("friends.blocked")}</h3>
      {view.blocked.map(({ id, name }) => <div class="cm-person" key={id}><Named name={name} />{button(t("friends.unblock"), () => run(() => unblock(id)))}</div>)}
    </>}
    {question && <Confirm question={question} cancel={() => confirm(null)} submit={() => { confirm(null); void run(question.action); }} />}
    {reporting && <ReportAsk<Reason> title={t("friends.report", { name: reporting.name })} busy={busy}
      reasons={[["offensive", t("friends.offensive")], ["bothering", t("friends.bothering")], ["other", t("community.somethingElse")]]}
      onCancel={() => setReporting(null)} onSubmit={(r) => { setReporting(null); void run(() => report(reporting.id, r)); }} />}
  </>;
}
