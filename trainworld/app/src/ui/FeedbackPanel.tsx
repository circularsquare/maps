// T-1673: Settings' "Submit feedback" opens this modal: a name (optional) and a message,
// sent to the account server's /trainworld/feedback (game/account.ts sendFeedback), which stores it
// and mails it on. No address is in the page. What was typed stays until it is sent.
//
// T-2853: against a server that keeps feedback threads (`trainworldFeedbackThreads` in its config) the form
// also takes a tag, and below it are the player's earlier feedback with Anita's replies, opening in place,
// with a box to write back and a delete. A dot on the Submit feedback button and on the Settings tab says
// there is a reply (game/account.ts checks on load and every 30 minutes). Against any other server none
// of that shows and the form sends as before.

import { effect, signal } from "@preact/signals";
import { h, render } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import {
  accountId, ApiError, canListFeedback, deleteFeedback, feedbackImagesMax, feedbackThreadsOn, feedbackUnread, getFeedbackThread, listFeedback, markFeedbackRead,
  replyFeedback, sendFeedback, session, startAccount, type FeedbackRow, type FeedbackThread,
} from "../game/account";
import { acceptedType, dropImage, imageField, ImageTooBig, MAX_IMAGES, prepareImage, type FeedbackImage } from "../game/feedbackImages";
import { diedLoadReport, loadFailure } from "../game/loading";
import { stateReport } from "../game/diagnostics";
import { saveStateReport } from "../game/saveState";
import { BETA_BUILD } from "../game/trackBuild";
import { BUILD } from "../game/buildInfo";
import { saveSlotsState } from "../workers/clockClient";
import { shownCurrency } from "../game/ui";
import { diagramShown } from "../diagram/view";
import { graphicsReport, keepLossLine, lossLine } from "../map/graphicsInfo";
import { live } from "../map/live";
import { language, t, tDate } from "../i18n";
import { Modal } from "./Modal";
import { PassingNote, showPassingNote } from "./PassingNote";
import { Icon } from "./widgets";
import "./account.css";

export const feedbackOpen = signal(false);
const feedbackRaise = signal(0);
function openFeedback() {
  if (feedbackOpen.peek()) feedbackRaise.value++;
  else feedbackOpen.value = true;
}

/** T-2853: the tag buttons: the `kind` the server stores, and the label. */
const TAGS = [["language", "feedbackPanel.tagLanguage"], ["error", "feedbackPanel.tagError"], ["feature", "feedbackPanel.tagFeature"]] as const;

/** T-2826: the browser tokens of a user agent, by priority: Edge and Opera say Chrome too, an Android WebView
 * says Version/4.0 too (T-4725) */
const BROWSERS: [token: string, name: string][] = [["Edg(?:A|iOS)?", "Edge"], ["OPR", "Opera"], ["Firefox", "Firefox"], ["FxiOS", "Firefox"], ["CriOS", "Chrome"], ["Chrome", "Chrome"], ["Version", "Safari"]]; // i18n-ignore: browser names, sent in a report
/** T-4725: apps whose own browser (an Android WebView) names the app in its user agent, first match wins */
const IN_APP: [token: string, app: string][] = [["MicroMessenger", "WeChat"], ["MQQBrowser", "QQ Browser"], [" QQ/", "QQ"], ["UCBrowser", "UC"], ["Quark", "Quark"], ["baiduboxapp", "Baidu"], ["aweme", "Douyin"], ["HuaweiBrowser", "Huawei"], ["MiuiBrowser", "Xiaomi"]]; // i18n-ignore: app names, sent in a report

/** T-2826: the browser and version from the user agent ("Firefox 159", "Chrome 131"), the first of `BROWSERS` it
 * names (not the first in the text). Anything unknown is sent as the agent's own text. */
export function browserOf(ua: string): string {
  let m: RegExpExecArray | null = null, found = "";
  for (const [token, name] of BROWSERS) if ((m = new RegExp(`\\b${token}/(\\d+)`).exec(ua))) { found = name; break; }
  if (!m) return ua.slice(0, 120);
  // T-4725: an Android WebView (an app's own browser) has Chrome/ and Version/4.0: its engine is that Chrome
  if (found === "Chrome" && m[0].startsWith("Chrome") && /\bVersion\//.test(ua)) {
    const app = IN_APP.find(([token]) => ua.includes(token))?.[1];
    return `Chrome ${m[1]} WebView` + (app ? ` (${app})` : ""); // i18n-ignore: sent in a report
  }
  const name = found === "Safari" && !/Safari/.test(ua) ? "Browser" : found; // i18n-ignore: sent in a report
  const version = name === "Safari" ? /Version\/([\d.]+)/.exec(ua)?.[1] ?? m[1] : m[1];
  // Every iOS browser runs WebKit, so the iOS version is what places a WebKit bug (T-3612)
  const ios = /\b(?:iPhone )?OS (\d+(?:_\d+)*) like Mac OS X/.exec(ua)?.[1]?.replace(/_/g, ".");
  return name + " " + version + (ios ? " (iOS " + ios + ")" : ""); // i18n-ignore: sent in a report
}

/** T-2826: what a report carries beside the message: the game version, the browser, whether the device
 * reports its memory (Chrome and Edge do, Firefox and Safari do not) and how much, and why demand last
 * failed to load, if it did. T-2853: and the game's language, so Anita knows what to answer in. */
async function reportContext(): Promise<Record<string, string>> {
  const dm = typeof navigator === "undefined" ? undefined : (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  const ctx: Record<string, string> = {
    version: BUILD,
    browser: typeof navigator === "undefined" ? "unknown" : browserOf(navigator.userAgent),
    memory: typeof dm === "number" ? dm + " GB" : "not reported", // i18n-ignore: sent in a report
    language: language.peek(),
  };
  if (BETA_BUILD) ctx.channel = "beta";
  const failure = loadFailure.peek();
  if (failure) ctx.lastFailure = failure.slice(0, 1000);
  // T-3927: which game was loading when the last load in this tab died
  if (diedLoadReport) ctx.diedLoad = diedLoadReport;
  // T-3313: where the clock worker and the demand pool stood, and the currency shown in this game
  ctx.state = stateReport();
  ctx.graphics = graphicsReport();
  // T-7665
  const map = live.overlay?.report();
  if (map) ctx.map = (diagramShown.peek() ? "schematic open; " : "") + map; // i18n-ignore: sent in a report
  // T-7649: the last loss, which an earlier page may have had
  const loss = lossLine();
  if (loss) ctx.graphicsLoss = loss;
  ctx.currency = shownCurrency.peek();
  // T-3774
  ctx.saves = await saveStateReport(saveSlotsState.peek().active);
  return ctx;
}

function failText(e: unknown): string {
  if (e instanceof ApiError) {
    if (e.code === "too-many") return t("feedbackPanel.tooManyThreads");
    if (e.code === "long") return t("feedbackPanel.threadLong");
    if (e.code === "full") return t("feedbackPanel.full");
    if (e.code === "too-many-images") return t("feedbackPanel.tooManyImages");
    if (e.code === "bad-image") return t("feedbackPanel.badImage");
    if (e.code === "image-too-big" || e.status === 413) return t("feedbackPanel.imageTooBig");
    if (e.status === 0) return e.message.startsWith("This copy") ? e.message : t("feedbackPanel.unreachable");
    if (e.status === 429) return t("feedbackPanel.tooMany");
    return e.message;
  }
  return t("feedbackPanel.wrong");
}

/** The dot for a reply not yet read; nothing when there is none. Sits at the corner of its parent. */
export function NewReplyDot() {
  if (!feedbackUnread.value) return null;
  return <span class="fb-dot" role="img" aria-label={t("feedbackPanel.newReply")} />;
}

/** The hover line for what carries the dot; undefined when no reply is unread. */
export const replyTip = () => (feedbackUnread.value ? t("feedbackPanel.hasReply") : undefined);

/** T-3630: Submit feedback alone, in words, for the start menu's foot and the failure screen. */
export function FeedbackOpen({ class: cls }: { class: string }) {
  return <button class={cls + " fb-open" + (feedbackOpen.value ? " on" : "")} data-tip={replyTip()} onClick={openFeedback}>{t("feedbackPanel.open")}<NewReplyDot /></button>;
}

/** The game's Discord invite, linked from Settings and Community. */
export const DISCORD_URL = "https://discord.gg/RemhwVcZFw";

/** The Settings button. */
export function FeedbackButton() {
  return <div class="pane-foot">
    <button class={"btn text fb-open" + (feedbackOpen.value ? " on" : "")} data-tip={replyTip()} onClick={openFeedback}>{t("feedbackPanel.open")}<NewReplyDot /></button>
    <a class="btn icon discord-link" href={DISCORD_URL} target="_blank" rel="noopener noreferrer" data-tip={t("settingsTab.discord")} aria-label={t("settingsTab.discord")}>
      <Icon.discord />
    </a>
  </div>;
}

let mounted = false;
/** T-3630: the form in a root of its own from startup, so the start menu and the failure screen, which have no
 * Settings tab, open it too. Opening it starts the account (idempotent) so the server's config, which says what
 * the form takes, loads without the dock. */
export function startFeedbackUi() {
  if (mounted) return;
  mounted = true;
  effect(() => { if (feedbackOpen.value) startAccount(); });
  const root = document.createElement("div");
  root.id = "feedback-root";
  document.body.appendChild(root);
  render(h(() => <><FeedbackPanel /><PassingNote page /></>, null), root);
}

function FeedbackPanel() {
  const [name, setName] = useState("");
  const [message, setMessage] = useState("");
  const [kind, setKind] = useState("");
  const [state, setState] = useState<"" | "sending">("");
  const [msg, setMsg] = useState("");
  const [images, setImages] = useState<FeedbackImage[]>([]);
  const [over, setOver] = useState(false);
  const live = useRef<FeedbackImage[]>([]);
  live.current = images;
  useEffect(() => () => live.current.forEach(dropImage), []);
  const close = () => { feedbackOpen.value = false; };
  const threads = feedbackThreadsOn();
  const room = feedbackImagesMax();
  const picker = useRef<HTMLInputElement>(null);
  // T-3326: pasted, dropped or picked files all come here; what does not fit or is not an image is said once
  const addFiles = async (files: File[]) => {
    if (!room) return;
    const pics = files.filter((f) => acceptedType(f.type));
    const cap = Math.min(room, MAX_IMAGES);
    const take = pics.slice(0, Math.max(0, cap - live.current.length));
    let note = "";
    if (files.length && !pics.length) note = t("feedbackPanel.badImage");
    else if (pics.length > take.length || pics.length < files.length && !take.length) note = t("feedbackPanel.tooManyImages");
    const made: FeedbackImage[] = [];
    for (const f of take) {
      try { made.push(await prepareImage(f)); } catch (e) { note = e instanceof ImageTooBig ? t("feedbackPanel.imageTooBig") : t("feedbackPanel.badImage"); }
    }
    if (made.length) setImages((cur) => [...cur, ...made].slice(0, cap));
    setMsg(note);
  };
  const removeImage = (im: FeedbackImage) => { dropImage(im); setImages((cur) => cur.filter((x) => x !== im)); setMsg(""); };
  const onPaste = (e: ClipboardEvent) => {
    if (!room) return;
    const files = Array.from(e.clipboardData?.files ?? []).filter((f) => f.type.startsWith("image/"));
    if (!files.length) return;
    if (!e.clipboardData?.getData("text/plain")) e.preventDefault();
    void addFiles(files);
  };
  const send = async () => {
    if (!message.trim()) { setMsg(t("feedbackPanel.empty")); return; }
    setState("sending"); setMsg("");
    try {
      const pics = room ? await Promise.all(images.map(imageField)) : [];
      await sendFeedback({ name: name.trim(),message: message.trim(), context: await reportContext(), kind: kind || undefined, images: pics });
      if (lossLine()) keepLossLine("");
      images.forEach(dropImage); setImages([]);
      setMessage(""); setKind(""); setState("");
      close();
      showPassingNote(t("feedbackPanel.thanks"));
    } catch (e) {
      setState("");
      setMsg(t("feedbackPanel.failed", { reason: failText(e) }));
    }
  };
  return <Modal open={feedbackOpen.value} again={feedbackRaise.value} onClose={close} title={t("feedbackPanel.title")} cls="acct-panel fb-panel">
    <form class={"acct-form" + (over ? " fb-over" : "")} onSubmit={(e) => { e.preventDefault(); if (state !== "sending") void send(); }}
      onPaste={onPaste}
      onDragOver={room ? (e) => { if (e.dataTransfer?.types.includes("Files")) { e.preventDefault(); setOver(true); } } : undefined}
      onDragLeave={room ? () => setOver(false) : undefined}
      onDrop={room ? (e) => { setOver(false); const fs = Array.from(e.dataTransfer?.files ?? []); if (fs.length) { e.preventDefault(); void addFiles(fs); } } : undefined}>
      <input name="name" placeholder={t("feedbackPanel.namePlaceholder")} aria-label={t("feedbackPanel.nameLabel")} autocomplete="name" maxLength={100}
        value={name} onInput={(e) => setName((e.target as HTMLInputElement).value)} />
      <textarea name="message" placeholder={t("feedbackPanel.messageLabel")} aria-label={t("feedbackPanel.messageLabel")} rows={6} maxLength={4000}
        value={message} onInput={(e) => setMessage((e.target as HTMLTextAreaElement).value)} />
      {room > 0 && <div class="fb-shots">
        <div class="fb-shot-bar">
          <button type="button" class="btn text" disabled={images.length >= room} onClick={() => picker.current?.click()}>{t("feedbackPanel.attach")}</button>
          <span class="fb-shot-count">{t("feedbackPanel.imageCount", { n: images.length })}</span>
          <input ref={picker} type="file" class="fb-file" accept="image/png,image/jpeg,image/webp" multiple tabIndex={-1} aria-hidden="true"
            onChange={(e) => { const el = e.target as HTMLInputElement; const fs = Array.from(el.files ?? []); el.value = ""; void addFiles(fs); }} />
        </div>
        {images.length > 0 && <ul class="fb-thumbs">
          {images.map((im, i) => <li key={im.id}>
            <img src={im.url} alt={t("feedbackPanel.imageAlt", { n: i + 1 })} />
            <button type="button" class="fb-thumb-x" aria-label={t("feedbackPanel.imageRemove")} onClick={() => removeImage(im)}>×</button>
          </li>)}
        </ul>}
      </div>}
      {threads && <div class="fb-tags" role="group" aria-label={t("feedbackPanel.tagsLabel")}>
        {TAGS.map(([id, key]) => (
          <button type="button" class={"btn text" + (kind === id ? " on" : "")} aria-pressed={kind === id} onClick={() => setKind(kind === id ? "" : id)}>{t(key)}</button>
        ))}
      </div>}
      <div class="acct-btns">
        <button class="btn text acct-go" type="submit" disabled={state === "sending"}>{state === "sending" ? t("feedbackPanel.sending") : t("feedbackPanel.send")}</button>
      </div>
      {msg && <p class="acct-msg">{msg}</p>}
    </form>
    {feedbackOpen.value && <Earlier key={accountId.value} />}
  </Modal>;
}

/** "Your earlier feedback": this browser's or account's threads, newest first; nothing at all when the
 * server has the threads off (its routes answer 404), when there are none, or when the list cannot be read
 * and there is nothing to say about it. */
function Earlier() {
  const [rows, setRows] = useState<FeedbackRow[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [openId, setOpenId] = useState("");
  const [thread, setThread] = useState<FeedbackThread | null>(null);
  const [reply, setReply] = useState("");
  const [sending, setSending] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const [err, setErr] = useState("");
  const current = useRef("");
  const signedIn = !!session.value;

  useEffect(() => {
    if (!canListFeedback()) return;
    let live = true;
    listFeedback().then((r) => { if (live) setRows(r); }).catch((e) => { if (live && !(e instanceof ApiError && e.status === 404)) setFailed(true); });
    return () => { live = false; };
  }, []);

  const recount = (rs: FeedbackRow[]) => { feedbackUnread.value = rs.filter((x) => x.unread > 0).length; };
  const patch = (id: string, f: (r: FeedbackRow) => FeedbackRow) => setRows((rs) => {
    const next = (rs ?? []).map((r) => (r.id === id ? f(r) : r));
    recount(next);
    return next;
  });

  const toggle = async (row: FeedbackRow) => {
    if (openId === row.id) { current.current = ""; setOpenId(""); return; }
    current.current = row.id;
    setOpenId(row.id); setThread(null); setReply(""); setConfirm(false); setErr("");
    try {
      const th = await getFeedbackThread(row.id);
      if (current.current !== row.id) return;
      setThread(th);
      if (th.unread > 0) {
        await markFeedbackRead(row.id);
        patch(row.id, (r) => ({ ...r, unread: 0 }));
      }
    } catch (e) { if (current.current === row.id) setErr(failText(e)); }
  };
  const sendReply = async () => {
    if (!thread || !reply.trim() || sending) return;
    setSending(true); setErr("");
    try {
      const th = await replyFeedback(thread.id, reply.trim());
      setThread(th); setReply("");
      patch(th.id, (r) => ({ ...r, updated: th.updated, messages: th.messages.length }));
    } catch (e) { setErr(failText(e)); }
    setSending(false);
  };
  const remove = async () => {
    if (!thread) return;
    const id = thread.id;
    setErr("");
    try {
      await deleteFeedback(id);
      current.current = ""; setOpenId(""); setThread(null); setConfirm(false);
      setRows((rs) => { const next = (rs ?? []).filter((r) => r.id !== id); recount(next); return next; });
    } catch (e) { setErr(failText(e)); }
  };

  if (failed) return <p class="acct-msg">{t("feedbackPanel.loadFailed")}</p>;
  if (!rows || !rows.length) return null;
  const when = (at: number) => tDate(at * 1000, { day: "numeric", month: "short" });
  return <section class="fb-earlier">
    <div class="h">{t("feedbackPanel.earlier")}</div>
    {!signedIn && <p class="fb-note">{t("feedbackPanel.browserOnly")}</p>}
    <ul class="fb-rows">
      {rows.map((r) => {
        const open = openId === r.id;
        return <li key={r.id} class={open ? "open" : ""}>
          <button type="button" class="fb-row" aria-expanded={open} onClick={() => void toggle(r)}>
            <span class="fb-first">{r.first}</span>
            <span class="fb-date">{when(r.updated)}</span>
            {r.unread > 0 && <span class="fb-dot inline" role="img" aria-label={t("feedbackPanel.newReply")} />}
          </button>
          {open && thread && thread.id === r.id && <div class="fb-thread">
            {thread.messages.map((m) => (
              <div class={"fb-msg " + m.from}>
                <div class="fb-who"><span>{m.from === "anita" ? t("feedbackPanel.anita") : t("feedbackPanel.you")}</span><span>{when(m.at)}</span></div>
                <div class="fb-text">{m.text}</div>
              </div>
            ))}
            <textarea rows={3} maxLength={4000} placeholder={t("feedbackPanel.replyLabel")} aria-label={t("feedbackPanel.replyLabel")}
              value={reply} onInput={(e) => setReply((e.target as HTMLTextAreaElement).value)} />
            <div class="acct-btns">
              <button type="button" class="btn text acct-go" disabled={sending || !reply.trim()} onClick={() => void sendReply()}>{t("feedbackPanel.sendReply")}</button>
              {!confirm && <button type="button" class="btn text" onClick={() => setConfirm(true)}>{t("feedbackPanel.delete")}</button>}
            </div>
            {confirm && <div class="fb-confirm">
              <p>{t("feedbackPanel.deleteConfirm")}</p>
              <div class="acct-btns">
                <button type="button" class="btn text fb-del" onClick={() => void remove()}>{t("feedbackPanel.delete")}</button>
                <button type="button" class="btn text" onClick={() => setConfirm(false)}>{t("feedbackPanel.keep")}</button>
              </div>
            </div>}
            {err && <p class="acct-msg">{err}</p>}
          </div>}
          {open && !thread && err && <p class="acct-msg">{err}</p>}
        </li>;
      })}
    </ul>
  </section>;
}
