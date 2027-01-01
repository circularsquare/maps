// T-2887: Community's modal (notes/T-2887.md). Random, Biggest and Most liked in a place (T-3132), twelve networks a page
// painted small with the schematic's own painter, one opened to pan and zoom with like and report; and the Share button
// and its dialog. Nothing shows unless the server's `trainworldCommunity` is on (game/community.ts). Names reach the
// page only through Preact's text and the canvas's fillText, never as HTML.

import { shareRelease } from "../game/release";
import { ReleaseTag } from "./ReleaseTag";
import { FindInput } from "./FindInput";
import { composing } from "../game/keys";
import { useEffect, useRef, useState } from "preact/hooks";
import { CITIES, zoneCountry } from "../game/cities";
import { ALL_COUNTRIES, REGION_REALMS, realmName, regionOf } from "../game/realms";
import { Friends } from "./Friends";
import { friendError, friendsOn, friendsView } from "../game/friends";
import { accountId, accountOpen, friendsState,accountState, boardsOpen, boardSetting, loadBoardSetting, session, shareableSlot } from "../game/account";
import { endSaveRun, loadingSave, runSave, SaveSays } from "./saveRun";
import { bookmarks, setBookmarked, SEARCH_MAX, TITLE_MAX, communityOn, communityNewestOn, communityPagesOn, communitySearchOn, communityOpen, copyName, currentShare, fetchShare, fetchShares,linkedShare, takeLinkedShare, loadDrawing, releaseDrawing, myShares, newSeed, openSharedView, refreshMyShares, reportShare, setLiked, setViewTrips, shareAgain, shareAsk, shareTick, sharedWhen, viewedRow, viewedShare, sharesLeft, shareLink, shareJob, shareGame, stopSharing, viewTrips, type ReportReason, type ShareRow, type ShareView } from "../game/community";
import { dailyOn, setDaily } from "../game/dailyShare";
import { shareCopyTip } from "../game/lineageTip";
import { saveSlotsState } from "../workers/clockClient";
import { pointsScore, pointsShort } from "../game/points";
import { shade, theme as colourTheme } from "../game/ui";
import { diagramShareProgress, diagramTheme } from "../diagram/view";
import { paint, widened } from "../diagram/draw";
import { paintNames } from "../diagram/names";
import { fitView, type DecodedShare } from "../diagram/shared";
import { t } from "../i18n";
import { tPlace } from "../i18n/places";
import { CityPick, WORLD, type MorePlaces } from "./Leaderboard";
import { Named } from "./Flag";
import { LoadBar } from "../map/LoadBar";
import { Modal, useModalDialog } from "./Modal";
import { Icon } from "./widgets";
import "./community.css";

const PAGE = 12;
/** T-3224: ms of no typing before a search goes to the server */
const SEARCH_PAUSE_MS = 350;
const cityName = (id: string) => tPlace(id, CITIES.find((c) => c.id === id)?.name ?? id);

// T-3132: the place picker's countries and regions (shared with Leaderboard.tsx).
const MORE_PLACES: MorePlaces = { findCountries: [...ALL_COUNTRIES], findRegions: [...REGION_REALMS], regionName: realmName };
/** a picker key as the server's list takes it: "" for the world, a city id, country_<cc> or region_<id> */
const placeParam = (key: string) => key === WORLD ? "" : key.startsWith(WORLD + "_") ? key.slice(WORLD.length + 1) : key;

/** a drawing's lines never thinner than this many CSS px when zoomed out, so a card reads at its small size */
const MIN_LINE_PX = 1.5;

/** T-3115: Copy link, on an opened share and in the Share dialog. Where the clipboard is refused, the link shows in a
 * field to copy by hand. */
function CopyLink({ id, text }: { id: string; text?: boolean }) {
  const [state, setState] = useState<"" | "done" | "show">("");
  const url = shareLink(id);
  const copy = async () => {
    try { await navigator.clipboard.writeText(url); setState("done"); setTimeout(() => setState((s) => (s === "done" ? "" : s)), 2000); }
    catch { setState("show"); }
  };
  const label = state === "done" ? t("community.linkCopied") : t("community.copyLink");
  return <>
    {text
      ? <button type="button" class="btn text cm-copy-link" onClick={() => void copy()}><Icon.link />{label}</button>
      : <button type="button" class={"btn icon cm-copy-link" + (state === "done" ? " on" : "")} data-tip={label} aria-label={label} onClick={() => void copy()}><Icon.link /></button>}
    {state === "show" && <input class="cm-link-field" readOnly value={url} aria-label={t("community.copyLink")} ref={(el) => el?.select()} onFocus={(e) => (e.target as HTMLInputElement).select()} />}
  </>;
}

function paintShare(canvas: HTMLCanvasElement, s: DecodedShare, cx: number, cy: number, scale: number) {
  const dpr = devicePixelRatio || 1, w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) (canvas.width = w), (canvas.height = h);
  const ctx = canvas.getContext("2d");
  if (!ctx || !w || !h) return;
  const th = { ...diagramTheme(), border: undefined, water: undefined };
  const d = widened(s.d, Math.max(1, MIN_LINE_PX / (s.d.stroke * scale)));
  paint(ctx, d, w, h, cx, cy, scale * dpr, th);
  paintNames(ctx, s.names, s.d, w, h, cx, cy, scale * dpr, dpr, { ink: th.text, halo: th.bg, font: th.font });
}

/** A drawing for a row, null while it comes; `failed` when it could not be read. */
function useDrawing(row: ShareRow): { s: DecodedShare | null; failed: boolean } {
  const [state, setState] = useState<{ key: string; s: DecodedShare | null; failed: boolean }>({ key: "", s: null, failed: false });
  const key = `${row.id}/${row.rev}`;
  useEffect(() => {
    let live = true;
    loadDrawing(row).then((s) => { if (live) setState({ key, s, failed: false }); }, () => { if (live) setState({ key, s: null, failed: true }); });
    return () => { live = false; releaseDrawing(row); };
  }, [key]);
  return state.key === key ? state : { s: null, failed: false };
}

function PointsLine({ row }: { row: ShareRow }) {
  const city = row.city ? cityName(row.city) : "", points = row.points > 0 ? t("leaderboard.value", { points: pointsShort(row.points) }) : "";
  const tip = row.copied ? shareCopyTip(row.lineage) : undefined;
  return <div class="small muted num cm-facts">
    {city && <span>{city}</span>}
    {points && <span>{points}</span>}
    {row.sandbox && <span class="save-sandbox small" data-tip={tip}>{row.copied ? t("savesPanel.copyMark") : t("savesPanel.sandbox")}</span>}
  </div>;
}

function Counts({ row, plain }: { row: ShareRow; plain?: boolean }) {
  return <div class="small muted num">{t("savesPanel.lines", { count: row.lines })} · {t("savesPanel.stations", { count: row.stations })}<ReleaseTag release={shareRelease(row)} plain={plain} /></div>;
}

/** T-3685: under the day and night picture, a share's heart while its network, opened from Community, is the game in
 * hand: the same like as on its card. Nothing for a saved game opened again, or a share that is the player's own. */
export function ViewedLike() {
  const v = viewedShare.value, row = viewedRow.value, st = saveSlotsState.value;
  const [msg, setMsg] = useState("");
  if (!v || !row || row.id !== v.id || !(st.viewing || (v.slot && v.slot === st.active))) return null;
  const like = async () => {
    if (!session.peek()) { accountOpen.value = true; return; }
    setMsg("");
    try { const r = await setLiked(row.id, !row.liked); viewedRow.value = { ...row, liked: r.liked, likes: r.likes }; }
    catch (e) { setMsg((e as Error).message); }
  };
  return <div class="sky-like">
    <button type="button" class={"btn text cm-like" + (row.liked || row.mine ? " on" : "")} disabled={row.mine} aria-label={row.liked ? t("community.unlike") : t("community.like")} aria-pressed={!!row.liked}
      data-tip={row.mine ? t("community.errOwn") : t("community.likes", { count: row.likes })} onClick={like}><Icon.heart /><span class="num">{row.likes}</span></button>
    {msg && <p class="acct-msg bad">{msg}</p>}
  </div>;
}

/** T-4005: a share's bookmark, kept in this browser and, signed in, on the account */
function BookmarkButton({ id }: { id: string }) {
  const on = bookmarks.value.includes(id), label = on ? t("community.unbookmark") : t("community.bookmark");
  return <button type="button" class={"btn icon cm-bm" + (on ? " on" : "")} data-tip={label} aria-label={label} aria-pressed={on}
    onClick={(e) => { e.stopPropagation(); void setBookmarked(id, !on); }}><Icon.bookmark /></button>;
}

function Likes({ row }: { row: ShareRow }) {
  return <span class={"cm-likes small num" + (row.liked || row.mine ? " on" : "")} data-tip={t("community.likes", { count: row.likes })}><Icon.heart />{row.likes}</span>;
}

/** T-3144: the title in bold, then the sharer's name in grey; a share from before titles has the name alone */
function Heading({ row }: { row: ShareRow }) {
  if (!row.title) return <strong><Named name={row.name || t("community.anon")} flag={row.name ? row.flag : null} /></strong>;
  return <span class="cm-heading"><strong>{row.title}</strong>{row.name && <span class="cm-by"><Named name={row.name} flag={row.flag} small /></span>}</span>;
}

function Card({ row, onOpen }: { row: ShareRow; onOpen: () => void }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const { s, failed } = useDrawing(row);
  const sh = shade.value, th = colourTheme.value;
  useEffect(() => {
    const c = canvas.current;
    if (!c || !s) return;
    const draw = () => { const v = fitView(s.d, c.clientWidth, c.clientHeight); paintShare(c, s, v.cx, v.cy, v.scale); };
    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(c);
    return () => ro.disconnect();
  }, [s, sh, th]);
  return <li class="cm-card">
    <button type="button" class="cm-open" onClick={onOpen} aria-label={row.title || row.name || t("community.anon")}>
      <canvas ref={canvas} class="cm-thumb" />
      {!s && <span class="cm-note small muted">{failed ? t("community.errLoad") : t("leaderboard.loading")}</span>}
      <div class="cm-card-info">
        <div class="cm-card-name">
          {row.rank !== undefined && <span class="lb-rank num">{row.rank}</span>}
          <Heading row={row} />
          <Likes row={row} />
        </div>
        <PointsLine row={row} />
        <Counts row={row} plain />
      </div>
    </button>
  </li>;
}

const MIN_PITCH_PX = 0.2, MAX_PITCH_PX = 80;

/** One network, to pan and zoom. */
function Detail({ row, onBack, onChange }: { row: ShareRow; onBack: () => void; onChange: (r: ShareRow) => void }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const { s, failed } = useDrawing(row);
  const sh = shade.value, th = colourTheme.value;
  const view = useRef({ cx: 0, cy: 0, scale: 0 });
  const [msg, setMsg] = useState("");
  const [reporting, setReporting] = useState(false);
  const [reported, setReported] = useState(false);
  const [sending, setSending] = useState(false);
  useEffect(() => {
    const c = canvas.current;
    if (!c || !s) return;
    let frame = 0;
    const paintNow = () => { frame = 0; paintShare(c, s, view.current.cx, view.current.cy, view.current.scale); };
    const draw = () => { frame ||= requestAnimationFrame(paintNow); };
    const fit = () => { view.current = fitView(s.d, c.clientWidth, c.clientHeight, 24); };
    if (!view.current.scale) fit();
    const clamp = (sc: number) => Math.min(MAX_PITCH_PX / s.d.pitch, Math.max(MIN_PITCH_PX / s.d.pitch, sc));
    const zoomAt = (px: number, py: number, f: number) => {
      const v = view.current, next = clamp(v.scale * f), r = c.getBoundingClientRect(), ox = px - r.left - r.width / 2, oy = py - r.top - r.height / 2;
      v.cx += ox / v.scale - ox / next;
      v.cy -= oy / v.scale - oy / next;
      v.scale = next;
      draw();
    };
    const pointers = new Map<number, [number, number]>();
    let pinch = 0;
    const down = (e: PointerEvent) => { pointers.set(e.pointerId, [e.clientX, e.clientY]); c.setPointerCapture(e.pointerId); pinch = 0; };
    const move = (e: PointerEvent) => {
      const was = pointers.get(e.pointerId);
      if (!was) return;
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      if (pointers.size === 1) {
        view.current.cx -= (e.clientX - was[0]) / view.current.scale;
        view.current.cy += (e.clientY - was[1]) / view.current.scale;
        draw();
      } else if (pointers.size === 2) {
        const [[ax, ay], [bx, by]] = [...pointers.values()], d = Math.hypot(ax - bx, ay - by);
        if (pinch) zoomAt((ax + bx) / 2, (ay + by) / 2, d / pinch);
        pinch = d;
      }
    };
    const up = (e: PointerEvent) => { pointers.delete(e.pointerId); pinch = 0; };
    const wheel = (e: WheelEvent) => { e.preventDefault(); zoomAt(e.clientX, e.clientY, Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015))); };
    c.addEventListener("pointerdown", down);
    c.addEventListener("pointermove", move);
    c.addEventListener("pointerup", up);
    c.addEventListener("pointercancel", up);
    c.addEventListener("wheel", wheel, { passive: false });
    const ro = new ResizeObserver(draw);
    ro.observe(c);
    draw();
    return () => {
      if (frame) cancelAnimationFrame(frame);
      ro.disconnect();
      c.removeEventListener("pointerdown", down);
      c.removeEventListener("pointermove", move);
      c.removeEventListener("pointerup", up);
      c.removeEventListener("pointercancel", up);
      c.removeEventListener("wheel", wheel);
    };
  }, [s, sh, th]);
  /** signed out: the account panel, on top of this one */
  const needSignIn = () => { if (session.peek()) return false; accountOpen.value = true; return true; };
  const like = async () => {
    if (needSignIn()) return;
    setMsg("");
    try { const r = await setLiked(row.id, !row.liked); onChange({ ...row, liked: r.liked, likes: r.likes }); }
    catch (e) { setMsg((e as Error).message); }
  };
  const report = async (reason: ReportReason) => {
    setMsg("");
    setSending(true);
    try { await reportShare(row.id, reason); setReporting(false); setReported(true); }
    catch (e) { setReporting(false); setMsg((e as Error).message); }
    setSending(false);
  };
  const likeLabel = row.liked ? t("community.unlike") : t("community.like");
  const id = "share:" + row.id;
  const opening = loadingSave(id);
  const openView = () => {
    setMsg("");
    return runSave(id, () => openSharedView(row, copyName(row) || (row.city ? cityName(row.city) : "") || t("savesPanel.copyMark")));
  };
  return <div class="cm-detail">
    <div class="cm-detail-head">
      <button type="button" class="btn icon" data-tip={t("community.back")} aria-label={t("community.back")} onClick={onBack}><Icon.goBack /></button>
      <div class="cm-detail-who">
        <Heading row={row} />
        <PointsLine row={row} />
        <Counts row={row} />
      </div>
      <div class="cm-detail-acts">
        {row.mine && <button type="button" class="btn text cm-share-again" onClick={() => { endSaveRun(); setMsg(shareAgain(row)); }}><Icon.share />{t("community.again")}</button>}
        {/* T-3851: off, View loads the network alone (no demand), in seconds; remembered */}
        {row.copy && <label class="check cm-trips-tick">
          <input type="checkbox" checked={viewTrips.value} disabled={opening} onChange={(e) => setViewTrips((e.target as HTMLInputElement).checked)} />
          <span>{t("community.viewTrips")}</span>
        </label>}
        {row.copy && <button type="button" class="btn text cm-open-copy" disabled={opening} onClick={() => void openView()}><Icon.copy />{t("community.openCopy")}</button>}
        <CopyLink id={row.id} />
        <BookmarkButton id={row.id} />
        {!row.mine && (reported
          ? <span class="small muted">{t("community.reported")}</span>
          : <button type="button" class="btn icon cm-report" data-tip={t("community.report")} aria-label={t("community.report")} aria-haspopup="dialog" onClick={() => { if (!needSignIn()) setReporting(true); }}><Icon.flag /></button>)}
        <button type="button" class={"btn text cm-like" + (row.liked || row.mine ? " on" : "")} disabled={row.mine} aria-label={likeLabel} aria-pressed={!!row.liked} data-tip={row.mine ? t("community.errOwn") : undefined} onClick={like}><Icon.heart /><span class="num">{row.likes}</span></button>
      </div>
    </div>
    <SaveSays id={id} />
    {reporting && <ReportAsk<ReportReason> title={t("community.reportTitle")}
      reasons={[["offensive", t("community.offensive")], ["fake-score", t("community.fakeScore")], ["other", t("community.somethingElse")]]}
      busy={sending} onCancel={() => setReporting(false)} onSubmit={(r) => void report(r)} />}
    {msg && <p class="acct-msg bad">{msg}</p>}
    <div class="cm-canvas-box">
      <canvas ref={canvas} class="cm-canvas" style={{ touchAction: "none" }} />
      {!s && <span class="cm-note small muted">{failed ? t("community.errLoad") : t("leaderboard.loading")}</span>}
    </div>
  </div>;
}

function Browse() {
  const [view, setView] = useState<ShareView>("random");
  const [boardKey, setBoardKey] = useState(WORLD);
  const [seed, setSeed] = useState(newSeed);
  const [rows, setRows] = useState<ShareRow[] | null>(null);
  const [count, setCount] = useState(0);
  const [error, setError] = useState("");
  const [page, setPage] = useState(0);
  const [picked, setPicked] = useState<ShareRow | null>(null);
  // T-3115: a `?share=` link opens on its share; one that is not there says so above the Random page
  const [linkError, setLinkError] = useState("");
  const linked = linkedShare.value;
  const signedIn = session.value?.account.id ?? "";
  useEffect(() => takeLinkedShare(setPicked, setLinkError), [linked, signedIn]);
  // `liked` and `mine` are as the account that fetched the row saw it (as `viewedRow`'s): the open share loses them and is asked for again
  useEffect(() => {
    if (!picked) return;
    let live = true;
    setPicked({ ...picked, liked: undefined, mine: undefined });
    fetchShare(picked.id).then((r) => { if (live) setPicked((p) => p && p.id === r.id ? r : p); }, () => {});
    return () => { live = false; };
  }, [signedIn]);
  const friends = view === "friends", filtered = !friends && view !== "bookmarked";
  const people = friends ? friendsView.value : null;
  const ids = people?.on ? people.friends.map((p) => p.id).sort().join() : "";
  const showList = !friends || !!(signedIn && ids);
  const city = filtered ? placeParam(boardKey) : "";
  // T-3224: what is typed in the search box, and the search sent once typing pauses (at once when cleared)
  const [typed, setTyped] = useState("");
  const [search, setSearch] = useState("");
  const searchOn = communitySearchOn();
  useEffect(() => {
    const want = searchOn ? typed.trim() : "";
    if (!want) { setSearch(""); return; }
    const timer = setTimeout(() => setSearch(want), SEARCH_PAUSE_MS);
    return () => clearTimeout(timer);
  }, [typed, searchOn]);
  // the player's own shares, for Share again on an opened one
  useEffect(() => { void refreshMyShares(); }, [signedIn]);
  // T-3402: Random is fetched a page at a time (the server's order is the seed's); the others arrive whole
  const paged = friends || view === "bookmarked" || ((view === "random" || view === "newest") && communityPagesOn());
  const marked = view === "bookmarked" ? bookmarks.value.join() : "";
  useEffect(() => { setPage(0); }, [view, city, seed, search, signedIn, ids, shareTick.value]);
  useEffect(() => {
    let live = true;
    if (!(paged && page > 0)) setRows(null);
    setError("");
    if (!showList) return;
    fetchShares(view, city, seed, filtered ? search : "", paged ? page * PAGE : 0).then((l) => {
      if (live) { setRows(l.rows); setCount(l.count); }
    }).catch(async (e) => {
      if (!live) return;
      if (friends) {
        try { await friendError(e); return; }
        catch (err) { e = err; }
      }
      if (live) setError(e.message);
    });
    return () => { live = false; };
  }, [view, city, seed, search, signedIn, ids, shareTick.value, paged ? page : 0, marked]);
  const mine = [...pointsScore.value].filter(([id, v]) => id && v > 0).sort((a, b) => b[1] - a[1]).map(([id]) => id);
  const lands = [...new Set(mine.map((id) => zoneCountry(id)?.toLowerCase() ?? "").filter(Boolean))];
  const areas = [...new Set(mine.map(regionOf).filter((r): r is string => !!r))];
  const change = (r: ShareRow) => { setPicked(r); setRows((all) => all && all.map((x) => (x.id === r.id ? r : x))); };
  if (!picked && linked) return <p class="small muted">{t("leaderboard.loading")}</p>;
  const list = rows ?? [], total = paged ? count : list.length, pages = Math.max(1, Math.ceil(total / PAGE)), shown = paged ? list : list.slice(page * PAGE, (page + 1) * PAGE);
  const views: [ShareView, string][] = [["random", t("community.random")], ...(communityNewestOn() ? [["newest", t("community.newest")] as [ShareView, string]] : []), ["top", t("community.biggest")], ["liked", t("community.mostLiked")], ...(bookmarks.value.length || view === "bookmarked" ? [["bookmarked", t("community.bookmarked")] as [ShareView, string]] : [])];
  if (friendsOn()) views.push(["friends", t("friends.tab")]);
  return <>
    {!picked && <div class="cm-bar">
      <div class="cm-views" role="tablist">
        {views.map(([v, label]) => <button type="button" role="tab" aria-selected={view === v} class={"btn text" + (view === v ? " on" : "")} onClick={() => setView(v)}>{label}{v === "friends" && <RequestDot />}</button>)}
      </div>
      {filtered && <div class="cm-where">
        <span>{t("community.in")}</span>
        <CityPick boardKey={boardKey} mine={mine} all={ALL_CITIES} countries={lands} more={{ ...MORE_PLACES, regions: areas }} onPick={setBoardKey} />
      </div>}
      {view === "random" && <button type="button" class="btn text cm-shuffle" onClick={() => setSeed(newSeed())}>{t("community.shuffle")}</button>}
      {searchOn && filtered && <FindInput type="search" wrap="cm-search" class="new-game-find" onClear={() => setTyped("")} maxLength={SEARCH_MAX} placeholder={t("community.search")} aria-label={t("community.search")}
        value={typed} onInput={(e) => setTyped((e.target as HTMLInputElement).value)}
        onKeyDown={(e) => { if (e.key === "Escape" && !composing(e) && typed) { e.preventDefault(); e.stopPropagation(); setTyped(""); } }} />}
    </div>}
    {!picked && linkError && <p class="acct-msg bad">{linkError}</p>}
    {friends && <div hidden={!!picked}><Friends key={signedIn} /></div>}
    {picked ? <Detail key={picked.id} row={picked} onBack={() => { endSaveRun(); setPicked(null); }} onChange={change} /> : showList && <>
    {friends && <h3>{t("friends.shared")}</h3>}
    {error ? <p class="acct-msg bad">{error}</p>
      : !rows ? <p class="small muted">{t("leaderboard.loading")}</p>
      : !list.length ? <p class="muted">{friends ? t("friends.noShares") : view === "bookmarked" ? t("community.noBookmarks") : search ? t("community.noMatch") : t("community.empty")}</p>
      : <ul class="cm-cards">{shown.map((r) => <Card key={r.id + r.rev} row={r} onOpen={() => setPicked(r)} />)}</ul>}
    {view === "top" && !error && rows && <p class="small muted cm-note-foot">{t("community.sandboxNote")}</p>}
    {rows && list.length > 0 && <div class="cm-pager">
      <button type="button" class="btn icon" aria-label={t("community.prev")} data-tip={t("community.prev")} disabled={page === 0} onClick={() => setPage(page - 1)}><Icon.goBack /></button>
      <span class="small muted num">{page + 1} / {pages}</span>
      <button type="button" class="btn icon" aria-label={t("community.next")} data-tip={t("community.next")} disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}><Icon.goOut /></button>
    </div>}
    </>}
  </>;
}
const ALL_CITIES: ReadonlySet<string> = new Set(CITIES.map((c) => c.id));

export function Community() {
  const open = communityOpen.value && communityOn();
  useEffect(() => { if (open && friendsOn() && friendsState.peek()?.on) void loadBoardSetting(); }, [open]);
  return <Modal open={open} onClose={() => { endSaveRun(); communityOpen.value = false; }} title={t("community.heading")} cls="community-panel" head={<><ShareButton upload /><CommunityLinks /></>}>
    {open && <Browse />}
  </Modal>;
}

/** T-3990: the leaderboards, in Community's head beside Share (the leaderboards' head has Community's people). */
function CommunityLinks() {
  return <>
    {accountState.value === "on" && <button type="button" class="btn icon save-head-mark" data-tip={t("leaderboard.title")} aria-label={t("leaderboard.title")} onClick={() => (boardsOpen.value = true)}><Icon.trophy /></button>}
  </>;
}

export function ReportAsk<R extends string>({ title, reasons, onCancel, onSubmit, busy }: {
  title: string; reasons: [R, string][]; onCancel: () => void; onSubmit: (reason: R) => void; busy: boolean;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [reason, setReason] = useState<R>(reasons[0][0]);
  useModalDialog(dialog, true);
  return <dialog class="confirmation" ref={dialog} aria-labelledby="report-title" onCancel={(e) => { e.preventDefault(); onCancel(); }}
    onKeyDown={(e) => e.stopPropagation()}>
    <h2 id="report-title">{title}</h2>
    <div class="cm-reasons" role="radiogroup" aria-labelledby="report-title">
      {reasons.map(([r, label]) => <label class="check"><input type="radio" name="report-reason" checked={reason === r} onChange={() => setReason(r)} /><span>{label}</span></label>)}
    </div>
    <div class="confirmation-actions">
      <button type="button" class="btn text" disabled={busy} onClick={onCancel}>{t("community.reportCancel")}</button>
      <button type="button" class="btn text danger" disabled={busy} onClick={() => onSubmit(reason)}>{t("community.reportSubmit")}</button>
    </div>
  </dialog>;
}

const hasRequests = () => friendsOn() && !!friendsState.value?.requests;

function RequestDot() {
  return hasRequests() ? <span class="fb-dot" role="img" aria-label={t("friends.dot")} /> : null;
}

/** Opens Community: in the head of the saves panel and of the leaderboards, and in Settings beside Controls (T-3132). */
export function CommunityButton({ settings, start }: { settings?: boolean; start?: boolean }) {
  if (!communityOn()) return null;
  const cls = start ? "btn icon cm-start" : settings ? "btn icon" + (communityOpen.value ? " on" : "") : "btn icon save-head-mark cm-head"; // i18n-ignore: class names
  return <button type="button" class={cls + " cm-community"} data-tip={hasRequests() ? t("friends.dot") : t("community.title")} aria-label={t("community.title")} onClick={() => (communityOpen.value = true)}><Icon.people /><RequestDot /></button>;
}

/** Share on the game being played: on its card in the saves panel and beside Save picture on the schematic with
 * Community's people, and in Community's own head with the upload arrow (`upload`). */
export function ShareButton({ upload }: { upload?: boolean }) {
  if (!communityOn() || !shareableSlot()) return null;
  void myShares.value;
  const row = currentShare(), tip = row ? t("community.lastShared", { when: sharedWhen(row) }) : upload ? t("community.shareOpen") : t("community.share");
  return <button type="button" class={"btn icon cm-share" + (upload ? " save-head-mark" : "") + (row ? " on" : "")} data-tip={tip} aria-label={tip}
    onClick={() => { if (session.peek()) shareAsk.value = true; else accountOpen.value = true; }}>{upload ? <Icon.share /> : <Icon.people />}</button>;
}

function ShareAsk() {
  const job = shareJob.value, end = job?.end, busy = !!job && !end, typed = job?.typed;
  const [name, setName] = useState(typed?.name ?? "");
  const setting = boardSetting.value;
  const row = currentShare(), left = sharesLeft.value;
  // until the player's shares are in, whether this game is one of them is unknown: its tick and Share wait
  const [listed, setListed] = useState(false);
  const waiting = !row && !listed;
  useEffect(() => {
    void loadBoardSetting();
    void refreshMyShares().finally(() => setListed(true));
    return () => { if (shareJob.peek()?.end) shareJob.value = null; };
  }, []);
  const needName = end?.code === "need-name" || end?.code === "bad-name" || (setting !== null && !setting.name);
  const progress = diagramShareProgress.value;
  // T-3115: Let others open a copy, ticked unless the share went up without it
  const [copyPick, setCopy] = useState<boolean | null>(typed?.copy ?? null);
  const copy = copyPick ?? (row ? !!row.copy : true);
  // T-3144: the title starts as the game's name (or what the last share used) and may be changed
  const st = saveSlotsState.value, gameName = st.slots.find((s) => s.key === st.active)?.name ?? "";
  const [titlePick, setTitle] = useState<string | null>(typed?.title ?? null);
  const title = titlePick ?? row?.title ?? gameName;
  // T-8524: the daily update's tick: on for a new share; for a shared game it is this browser's, and a change is kept at once
  const [dailyPick, setDailyPick] = useState<boolean | null>(typed?.daily ?? null);
  const daily = row?.game ? dailyOn(row.game, row.id) : dailyPick ?? !waiting;
  const tickDaily = (on: boolean) => {
    // what was last sent is unknown, so it goes at the next chance
    if (row?.game) setDaily(row.game, on ? { share: row.id, edit: 0 } : null);
    setDailyPick(on);
  };
  return <>
    <p>{t("community.ask")}</p>
    {row && <p>{t("community.lastSharedOn", { when: sharedWhen(row) })}</p>}
    {left && <p>{left.left === left.perDay ? t("community.sharesToday", { count: left.left }) : t("community.sharesLeft", { count: left.left })}</p>}
    {row?.hidden ? <p class="small muted">{t("community.hidden")}</p> : null}
    <input maxLength={TITLE_MAX} placeholder={gameName || t("community.shareTitle")} aria-label={t("community.shareTitle")} value={title} disabled={busy} onInput={(e) => setTitle((e.target as HTMLInputElement).value)} />
    {needName && <input maxLength={24} placeholder={t("leaderboard.name")} aria-label={t("leaderboard.name")} value={name} disabled={busy} onInput={(e) => setName((e.target as HTMLInputElement).value)} />}
    <label class="check cm-copy-tick">
      <input type="checkbox" checked={copy} disabled={busy} onChange={(e) => setCopy((e.target as HTMLInputElement).checked)} />
      <span>{t("community.letCopy")}</span>
    </label>
    <label class="check cm-copy-tick">
      <input type="checkbox" checked={daily} disabled={busy || waiting} onChange={(e) => tickDaily((e.target as HTMLInputElement).checked)} />
      <span>{t("community.daily")}</span>
    </label>
    <div class="cm-ask-foot">
      <button type="button" class={"btn text" + (row ? "" : " save-open")} disabled={busy || waiting || (needName && !name.trim())} onClick={() => void shareGame({ name: needName ? name.trim() : "", copy, title, daily })}>{row ? t("community.again") : t("community.share")}</button>
      {row && <button type="button" class="btn text danger" disabled={busy} onClick={() => void stopSharing(row.id)}>{t("community.stop")}</button>}
      {row && !row.hidden && !busy && <CopyLink id={row.id} text />}
      {!busy && <button type="button" class="btn icon cm-ask-browse" data-tip={t("community.title")} aria-label={t("community.title")} onClick={() => { shareAsk.value = false; communityOpen.value = true; }}><Icon.people /></button>}
    </div>
    {job?.phase === "drawing" && <div class="cm-progress">
      <span class="small muted">{t("community.drawing")}</span>
      {progress !== null && <LoadBar fraction={progress} step={t("community.drawing")} thin tip={`${Math.floor(progress * 100)}%`} />}
    </div>}
    {job?.phase === "sending" && <p class="small muted cm-progress">{t("community.sending")}</p>}
    {end && <p class={"acct-msg" + (end.bad ? " bad" : "")}>{end.text}</p>}
  </>;
}

/** The Share dialog. */
export function ShareDialog() {
  const open = shareAsk.value && communityOn();
  return <Modal open={open} onClose={() => (shareAsk.value = false)} title={t("community.share")} cls="acct-panel cm-ask">
    {open && <ShareAsk key={accountId.value} />}
  </Modal>;
}
