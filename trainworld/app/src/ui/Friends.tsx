import { useEffect, useRef, useState } from "preact/hooks";
import { accountOpen, boardSetting, session, setDisplayName } from "../game/account";
import { ask, banned, block, drop, findPeople, friendsView, loadFriends, report, turnOff, turnOn, unblock, type Person, type Reason } from "../game/friends";
import { composing } from "../game/keys";
import { t } from "../i18n";
import { ReportAsk } from "./Community";
import { FindInput } from "./FindInput";
import { Named } from "./Flag";
import { useModalDialog } from "./Modal";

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

function Search({ row }: { row: (p: Person) => preact.JSX.Element }) {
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
    {visible && (visible.length ? visible.map(row) : <p class="muted">{t("friends.nobody")}</p>)}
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
  if (!owner) return <><p>{t("friends.signIn")}</p>{button(t("accountPanel.signIn"), () => { accountOpen.value = true; })}</>;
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
  const row = (p: Person, group: "found" | "friend" | "asked" | "request") => {
    const { id, name } = p;
    const has = (list: Person[]) => list.some((other) => other.id === id);
    const relation = group !== "found" ? group : has(view.friends) ? "friend" : has(view.asked) ? "asked" : has(view.requests) ? "request" : "new";
    return <div class="cm-person" key={id}>
      <strong><Named name={name} flag={p.flag} /></strong>
      {p.shares > 0 && <span class="small muted">{t("friends.count", { count: p.shares })}</span>}
      {relation === "asked" && <span class="muted">{t("friends.asked")}</span>}
      {(relation === "new" || relation === "request") && button(relation === "new" ? t("friends.add") : t("friends.accept"), () => run(() => ask(id)))}
      {group === "request" && button(t("friends.decline"), () => run(() => drop(id)))}
      {group === "friend" && button(t("friends.remove"), () => confirm({ title: t("friends.removeQuestion", { name }), yes: t("friends.remove"), no: cancel, action: () => drop(id) }))}
      {(group === "request" || group === "friend") && <>
        {button(t("friends.block"), () => confirm({ title: t("friends.blockQuestion", { name }), yes: t("friends.block"), no: cancel, action: () => block(id) }))}
        {p.reported ? <span class="muted">{t("community.reported")}</span> : button(t("community.report"), () => setReporting(p))}
      </>}
    </div>;
  };
  return <>
    <Search row={(p) => row(p, "found")} />
    {message}
    {(view.requests.length > 0 || view.asked.length > 0) && <>
      <h3>{t("friends.requests")}</h3>
      {view.requests.map((p) => row(p, "request"))}
      {view.asked.map((p) => row(p, "asked"))}
    </>}
    <h3>{t("friends.friends")}</h3>
    {view.friends.length ? view.friends.map((p) => row(p, "friend")) : <p class="muted">{t("friends.empty")}</p>}
    {view.blocked.length > 0 && <>
      <h3>{t("friends.blocked")}</h3>
      {view.blocked.map(({ id, name }) => <div class="cm-person" key={id}><Named name={name} />{button(t("friends.unblock"), () => run(() => unblock(id)))}</div>)}
    </>}
    {button(t("friends.off"), () => confirm({ title: t("friends.offQuestion"), yes: t("friends.turnOff"), no: t("friends.keep"), action: turnOff }))}
    {question && <Confirm question={question} cancel={() => confirm(null)} submit={() => { confirm(null); void run(question.action); }} />}
    {reporting && <ReportAsk<Reason> title={t("friends.report", { name: reporting.name })} busy={busy}
      reasons={[["offensive", t("friends.offensive")], ["bothering", t("friends.bothering")], ["other", t("community.somethingElse")]]}
      onCancel={() => setReporting(null)} onSubmit={(r) => { setReporting(null); void run(() => report(reporting.id, r)); }} />}
  </>;
}
