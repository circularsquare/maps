// T-8720 (docs/architecture.md "Taking turns on a shared map"): the game in hand when its slot is a shared map's. `decide`
// (turn.ts) says what follows from each answer about the turn; here are the facts it reads and what it asks for, done: the turn
// asked for and given back, saves sent, the newest version loaded, and the changes nobody gets made an own copy. The page's main
// thread sends the checks (game/turnCheck.ts), as a long edit blocks this worker.

import type { MessageKey } from "../i18n"; // type only: this worker sends keys
import { newerKey, deleteClips, leaseSlot, readStored, readSync, slotName, SlotTakenError, type SlotLease, type StoredSave } from "./saveFile";
import { adoptShared, ownCopy, readShared, shareSlot, unshareSlot } from "./sharedSlot";
import { confirmShared, fetchShared, GAP_MS, newTurn, saveShared, writeShared, type SharedSave, type TurnNews } from "./cloud";
import { confirmed, copyOf, decide, owed, unsent, type Facts, type MapCopy, type Side, type TurnShown, type Wanting } from "./turn";
import { autosave, cloudAfterWrite, cloudKick, gameRecord, heldFrom, hold, publishSlots, saves, setTurn, slotHost, takeClips, tellTabs } from "./slots";
import { editOf } from "./versions";
import { panicState } from "./clockPanic";
import type { ToClock } from "./protocol";

/** wall ms between two checks, and while the turn is asked for or a request is made again */
const CHECK_MS = 20_000, SOON_MS = 5000;
/** between two saves that only the clock's progress is in */
const CLOCK_GAP_MS = 10 * 60_000;
/** the turn goes to whoever asked once the last change is this old */
const IDLE_MS = 10 * 60_000;
/** what the last save waits for the names of stations just built; they take 10 to 250 ms */
const NAMES_MS = 1000;
/** the player is told that the server can't be reached after this long, as the server gives a silent page's turn away then */
const UNSURE_MS = 3 * 60_000;
/** how long a leaving page waits for its last save */
const LEAVE_MS = 5000;

/** The facts about the map in hand. The turn id, what was sent and the version stand in the slot's record too. */
interface Hand {
  key: string;
  map: string;
  acct: string;
  /** it is a friend's map */
  lent: boolean;
  /** the map is closed to this account: nothing is asked any more */
  closed: boolean;
  /** the game in memory as the server knows it; its last change is `saves.editAt` (`memory`) */
  base: MapCopy;
  /** the slot's bytes as this page last read or wrote them: their write id, last change and save time */
  write: string;
  written: { edit: number; at: number };
  /** the slot holds another tab's bytes, or may: its record is read again before anything is decided. `slot`: those bytes as
   * last read, and their write id */
  strange: boolean;
  slot?: MapCopy & { write: string };
  turn?: string;
  /** the turn id that is over */
  over?: string;
  wanting: Wanting;
  /** the checks sent now ask for the turn */
  want: boolean;
  n: number;
  last?: Facts["last"];
  news?: TurnNews;
  shows?: TurnShown;
  /** `turnReason` as the page last had it, and whether the turn can go back without a save (`sayAlone`) */
  said: string;
  alone: boolean;
  /** Date.now() of the first check without an answer since the last one with (0: none), and whether the player was told */
  silentAt: number;
  silenceTold: boolean;
  busy?: "save" | "load";
  /** the save or load under way */
  job: Promise<unknown>;
  giving: Promise<void> | null;
  /** the last save couldn't be made or sent, and the map stays shut while it is tried until the turn is gone */
  stuck: boolean;
  /** the last save couldn't be sent for who asks now: nothing more is tried for them until they get the turn for certain */
  kept: boolean;
  copying: boolean;
  /** Date.now() when an own copy last couldn't be made (0: never) */
  uncopiedAt: number;
  /** Date.now() when the map could last be changed from */
  openedAt: number;
  /** Date.now() of the last save that went through, and of the last that didn't (0: none since) */
  upAt: number;
  failedAt: number;
  /** why the server wouldn't take that one: sent again at the usual gap, not as soon as one that was cut off */
  refused?: string;
  timer?: ReturnType<typeof setTimeout>;
  /** the line being edited on the page, whose temporary crossovers the last save finishes */
  line?: number;
}

let hand: Hand | null = null;
/** The shared map in hand; null for any other game. */
export const mapInHand = (): Hand | null => hand && hand.key === saves.activeSlot ? hand : null;
const locked = () => !!saves.activeLease;
const spent = (h: Hand) => !h.turn || h.over === h.turn;
/** The game in memory, whose changes the slot may not have yet. A stopped track model has nothing more than the slot. */
const memory = (h: Hand): MapCopy => ({ ...h.base, edit: panicState.modelDown ? saves.seenEdit : saves.editAt, at: saves.dirty ? Date.now() : h.written.at });

/** What the memory shares with the slot is for the tab that has the slot's lock to settle, or had it when it wrote the slot. */
const theirs = (h: Hand) => locked() && !h.slot ? undefined : h.written.edit;
const owes = (h: Hand) => owed(memory(h), theirs(h));
/** whoever waits gets the turn in 40 s whatever this page does */
const goesNow = (h: Hand) => !!h.news?.wanted?.now;
/** nothing more can be built here: the track model has stopped, another account has signed in, or it is a friend's map and a mod is
 * on, whose save is refused. (Signed out, the player builds on: it may be them who signs in again.) */
const cantBuild = (h: Hand) => panicState.modelDown || (!!saves.cloudCtx && saves.cloudCtx.acct !== h.acct) || (h.lent && slotHost().modded());
/** When a save that didn't go through (`failedAt`) is tried again. One the server refused waits the usual gap, and only someone
 * about to get the turn shortens that. */
const againAt = (h: Hand) => h.failedAt + (goesNow(h) ? SOON_MS : h.refused ? GAP_MS : CHECK_MS);

/** `key`, with the name its sentence needs if it is known: else `plain`, as `workerText` reads it. */
const named = (key: MessageKey, plain: MessageKey, name: string | undefined) => name ? `${key}|${name}` : plain;
/** Why the map can't be changed now. */
export function turnReason(): string {
  const h = mapInHand(), is = (key: MessageKey) => key;
  if (!h) return is("clockWorker.watching");
  if (h.closed) return is(h.lent ? "clockWorker.mapClosed" : "clockWorker.mapStopped");
  if (saves.turn === "handing") return is("clockWorker.turnHanding");
  const who = h.news?.who, state = h.last?.state, name = who && !who.me ? who.name : undefined;
  if (h.shows === "coming" && state === "coming") return named("clockWorker.turnComingName", "clockWorker.turnComing", name);
  if (!h.shows || h.shows === "coming") return is("clockWorker.turnLoading");
  if (!locked() && !name && (who?.me || state === "free" || state === "yours")) return is("clockWorker.turnOtherTab");
  if (state === "free" || state === "yours") return is("clockWorker.turnFree");
  return named("clockWorker.watchingName", "clockWorker.watching", name);
}
/** The page has the reason again if it changed. */
function sayWhy(h: Hand) {
  const why = turnReason();
  if (why === h.said) return;
  h.said = why;
  if (saves.turn) void publishSlots();
  slotHost().send({ kind: "turn", shows: h.shows, why });
}
/** Whether the server has all there is here, told to the page's main thread when it changes: it can still send one check once the page
 * closes, when this worker is gone. */
function sayAlone(h: Hand) {
  const alone = locked() && !spent(h) && !owes(h) && !h.slot && !slotOwes(h);
  if (alone === h.alone) return;
  h.alone = alone;
  slotHost().send({ kind: "turn", shows: h.shows, alone });
}
/** The player changed the game. */
export function mapEdited() {
  const h = mapInHand();
  if (h?.alone) sayAlone(h);
}

/** What the page sends next, and what it shows. It repeats the check by itself until told otherwise. */
function ask(h: Hand, inMs = CHECK_MS) {
  if (mapInHand() !== h || h.closed) return;
  sayWhy(h);
  sayAlone(h);
  slotHost().send({
    kind: "turn", shows: h.shows,
    ask: {
      map: h.map, acct: h.acct, n: h.n, inMs, everyMs: h.wanting === "asked" || h.want ? SOON_MS : CHECK_MS,
      // without the slot's lock another tab of this browser has the turn, and the server takes them for one
      turn: locked() ? h.turn ?? "" : "", want: locked() && h.want && !spent(h), done: locked() && !!h.turn && spent(h),
    },
  });
}

/** The map isn't in hand any more. `done`: its turn is given back. */
function letGo(h: Hand, done: boolean, shown: { shows?: TurnShown; tell?: string[] } = {}) {
  clearTimeout(h.timer);
  if (hand === h) hand = null;
  slotHost().send({
    kind: "turn", ask: null, alone: false, ...shown,
    last: done && h.turn && !h.closed ? { map: h.map, acct: h.acct, turn: h.turn } : undefined,
  });
}
/** After the page's slot may have changed: another game is in hand. What the map still owes stands in its record. */
export function mapLeft() {
  if (!hand || hand.key === saves.activeSlot) return;
  letGo(hand, false);
  setTurn(null);
}

// ---------------------------------------------------------------- taken in hand

function takeInHand(key: string, { stored, rec }: NonNullable<Awaited<ReturnType<typeof readShared>>>) {
  hand = {
    key, map: rec.shared.map, acct: rec.shared.acct, lent: !!rec.local, closed: false, base: copyOf(stored, rec),
    write: stored.write ?? "", written: { edit: editOf(stored), at: stored.at }, strange: false,
    turn: rec.shared.turn, wanting: locked() ? "free" : "no", want: false, n: 0, job: Promise.resolve(), giving: null,
    stuck: false, kept: false, copying: false, uncopiedAt: 0, openedAt: 0, said: "", alone: false, silentAt: 0, silenceTold: false, upAt: rec.upAt ?? 0, failedAt: 0,
  };
}

/** Slot `key`, which the page is opening, as stored if it is a shared map's: nothing changes in it until the first answer. The
 * checks begin before the game has loaded, so that a turn this page had isn't given to someone else meanwhile. */
export async function openMap(key: string): Promise<StoredSave | null> {
  if (!(await readSync(key))?.shared) return null;
  const at = locked() ? await adoptShared(key) : await readShared(key);
  if (!at) return null;
  takeInHand(key, at);
  setTurn("watching");
  ask(hand!, 0);
  return at.stored;
}
/** The game has loaded: the answers count from here. */
export function mapOpened() {
  const h = mapInHand();
  if (h) { h.n++; ask(h, 0); }
}

/** The account's game in slot `key`, which is in hand, is the shared map `map`. Called in the account's queue, so no upload of
 * it as an ordinary game is under way. */
export async function becomeShared(key: string, map: string) {
  const ctx = saves.cloudCtx, old = mapInHand();
  if (!ctx || key !== saves.activeSlot || !locked() || old?.map === map || saves.switching) return;
  // shared anew under another id: the old map's end comes first, and the game is taken as this one after it
  if (old) return ask(old, 0);
  while (saves.saveInFlight) await saves.saveInFlight;
  saves.switching = true; // no autosave between the record's new write id and `hand`
  try {
    if (!await shareSlot(key, map, ctx.acct)) return;
    const at = await readShared(key);
    if (!at || key !== saves.activeSlot) return;
    takeInHand(key, at);
  } finally { saves.switching = false; }
  saves.cloudTaken = "";
  saves.cloudRetryAt = 0;
  await publishSlots();
  ask(hand!, 0);
}

/** The page leaves the map: to the menu, closing, or as its slot is deleted. The turn goes back with the last save. What doesn't get
 * through in 5 s waits in the slot for the next page (cloud.ts `settleShared`). Called in the game's queue. */
export async function mapLeaving() {
  const h = mapInHand();
  if (!h || !locked() || spent(h) || h.last?.state !== "yours") return;
  await Promise.race([giveBack({ save: h.busy !== "load", leaving: true }), new Promise((go) => setTimeout(go, LEAVE_MS))]);
}
/** Who is signed in may have changed. Nothing of this map goes to another account. */
export function mapAccount() {
  step(() => {
    const h = mapInHand();
    if (!h || h.copying || h.closed || !saves.initDone || !cantBuild(h)) return;
    h.wanting = "no";
    h.want = false;
    h.n++;
    shut(h);
    ask(h);
  });
}

/** The slot's lock is this page's again after a leave: another tab may have had it. */
export function mapHeldAgain() {
  const h = mapInHand();
  if (!h) return;
  h.strange = true;
  h.n++;
  if (h.wanting === "no") h.wanting = "free";
  shut(h);
  ask(h, 0);
}
/** Another tab took the slot's lock: what only this page's memory has goes to an own copy, and this page watches. */
export function mapLockLost() {
  const h = mapInHand();
  if (!h || h.copying) return;
  h.wanting = "no";
  h.want = h.stuck = false;
  h.n++;
  if (owes(h)) return void copyOut(h, ["memory"], "tab");
  shut(h);
  ask(h, 0);
}

// ---------------------------------------------------------------- answers

let steps: Promise<unknown> = Promise.resolve();
const step = (f: () => Promise<void> | void) => { steps = steps.then(f).catch((err) => console.error("the turn on a shared map:", err)); }; // i18n-ignore

/** The page's messages about the turn, taken outside the game's queue: an edit's download must not hold them. */
export function turnMessage(msg: Extract<ToClock, { kind: "turnAnswer" | "turnAct" | "turnShared" }>) {
  step(() => msg.kind === "turnAnswer" ? take(msg) : msg.kind === "turnAct" ? act(msg) : sharedNow(msg));
}

/** The page's list of games says that the account's `game` is a shared map now. */
function sharedNow({ game, map }: Extract<ToClock, { kind: "turnShared" }>) {
  const key = saves.activeSlot;
  if (!saves.initDone || !key) return; // (the claim that follows the opening finds it)
  saves.cloudQueue = saves.cloudQueue.then(async () => { if ((await readSync(key))?.id === game) await becomeShared(key, map); })
    .catch((err) => console.error("the game in hand was not taken as shared:", err)); // i18n-ignore
}

async function act(msg: Extract<ToClock, { kind: "turnAct" }>) {
  const h = mapInHand();
  if (!h || h.copying || h.closed || !saves.initDone) return;
  const mine = h.last?.state === "yours" && !spent(h);
  if (msg.act === "give") {
    h.line = msg.line;
    if (mine) void giveBack();
    return;
  }
  if (msg.act === "ask") {
    if (!locked()) {
      const lease = await leaseSlot(h.key);
      if (!lease) return;
      if (mapInHand() !== h) return lease.release();
      hold(lease);
      h.strange = true;
      h.n++;
    }
    h.wanting = "asked";
    h.kept = false;
  }
  if (msg.act === "stop") {
    if (mine) return void giveBack();
    h.wanting = "no";
    h.want = false;
    h.over = h.turn;
    h.n++;
  }
  ask(h, 0);
}

async function take({ map, n, line, got }: Extract<ToClock, { kind: "turnAnswer" }>) {
  const h = mapInHand();
  // (before the game has loaded there is nothing to decide on, and the page goes on checking)
  if (!h || h.map !== map || h.copying || h.closed || !saves.initDone) return;
  h.line = line;
  if (h.strange && locked()) await readAgain(h);
  if (mapInHand() !== h || h.copying) return;
  if (got && "end" in got) return ended(h);
  // the other tab settles the slot, and nothing but an own copy can settle this
  if (!locked() && owes(h)) return copySoon(h, ["memory"], "tab");
  if (got?.news) {
    h.news = got.news;
    if (!h.news.wanted) h.kept = false;
  }
  if (cantBuild(h)) h.wanting = "no";
  else if (h.stuck) h.wanting = goesNow(h) ? "no" : "free";
  const before = memory(h);
  const facts: Facts = { n: h.n, wanting: h.wanting, spent: spent(h), memory: before, theirs: theirs(h), slot: h.slot, busy: h.busy, last: h.last };
  const answer = got && { ...got.answer, n };
  const d = decide(facts, answer);
  if (answer) { h.silentAt = 0; h.silenceTold = false; }
  if (answer && d.step.do !== "again" && answer.state !== "used") {
    h.last = { state: answer.state, rev: answer.rev, upload: answer.upload };
    if (answer.state !== "yours") h.stuck = false;
  }
  if (d.memory !== before || d.slot !== facts.slot) {
    h.base = { ...h.base, rev: d.memory.rev, savedEdit: d.memory.savedEdit, savedAt: d.memory.savedAt, sent: d.memory.sent };
    wentIn(h);
  }
  // (whatever the memory has already: the record can be behind it, when it couldn't be written)
  if (answer && d.step.do !== "again" && answer.state !== "used" && locked()) {
    await confirmShared(h.key, answer);
    if (mapInHand() !== h || h.copying) return;
  }
  h.wanting = d.wanting;
  if (d.shows && d.shows !== "own") h.shows = d.shows;
  if (d.build === true && d.step.do !== "copy" && !h.giving && saves.turn) { setTurn(null); h.openedAt = Date.now(); void publishSlots(); }
  if (d.build === false) shut(h);
  const s = d.step;
  switch (s.do) {
    // (bytes on no version were written by a tab of an older build)
    case "copy": return copySoon(h, s.sides, h.slot?.rev === 0 ? "tab" : "built");
    case "give": {
      const wait = s.save && h.failedAt ? againAt(h) - Date.now() : 0;
      if (!h.giving && wait <= 0) void giveBack({ save: s.save });
      return ask(h, wait > 0 ? Math.min(wait, CHECK_MS) : CHECK_MS);
    }
    case "load": h.stuck = false; h.busy = "load"; h.job = loadNewest(h, s.from, h.job); return ask(h);
    case "build": {
      h.want = false;
      if (s.send) sendWhenDue(h);
      if (goesNow(h) || (h.news?.wanted && !h.kept && Date.now() - Math.max(saves.changedAt, h.openedAt) >= IDLE_MS)) void giveBack();
      return ask(h);
    }
    case "want":
      if (s.fresh && !await pickTurn(h)) return ask(h, SOON_MS);
      h.want = true;
      return ask(h, s.soon ? SOON_MS : 0);
    case "again":
      if (s.fresh && !await pickTurn(h)) return ask(h, SOON_MS);
      return ask(h, 0);
    case "watch":
      h.want = false;
      if (s.done) { h.over = h.turn; h.n++; }
      return ask(h, s.done ? 0 : CHECK_MS);
    case "unsure":
      h.silentAt ||= Date.now();
      if (!h.silenceTold && !saves.turn && (!h.last || Date.now() - h.silentAt >= UNSURE_MS)) {
        h.silenceTold = true;
        slotHost().send({ kind: "turn", tell: ["clockWorker.turnSilent" satisfies MessageKey] });
      }
      return ask(h, h.wanting === "asked" ? SOON_MS : CHECK_MS);
    case "wait": return ask(h);
  }
}

/** A new turn id, in the record before it is asked with. */
async function pickTurn(h: Hand): Promise<boolean> {
  const turn = await newTurn(h.key);
  if (turn) h.turn = turn;
  return !!turn;
}

/** The facts from the slot's record, as the tab that had the lock left them. */
async function readAgain(h: Hand) {
  const at = await adoptShared(h.key);
  h.slot = undefined;
  if (!at) { h.strange = false; return; }
  h.turn = at.rec.shared.turn;
  const copy = copyOf(at.stored, at.rec);
  if (at.stored.write !== h.write) { h.slot = { ...copy, write: at.stored.write! }; return; }
  h.strange = false;
  h.base = copy;
}

/** No change to the map from here. What only the screen has is written to the slot first, as watching stops autosave. */
function shut(h: Hand) {
  if (h.giving || h.stuck || saves.turn === "watching") return;
  const late = saves.turn === null && saves.edited && locked() && !h.strange;
  setTurn(late ? "handing" : "watching");
  if (!late) return void publishSlots();
  void autosave().finally(() => {
    if (mapInHand() === h && saves.turn === "handing" && !h.giving && !h.stuck) { setTurn("watching"); void publishSlots(); sayWhy(h); }
  });
}

/** The map is closed to this account, and nothing is asked any more. The owner has an ordinary game again. Elsewhere, changes the
 * server doesn't have go to an own copy. */
function ended(h: Hand) {
  h.closed = true;
  h.wanting = "no";
  h.want = false;
  h.shows = "watching";
  clearTimeout(h.timer);
  h.stuck = false;
  if (!h.lent && locked() && !h.strange) return ownAgain(h);
  const sides: Side[] = [];
  if (owes(h)) sides.push("memory");
  if (h.slot && unsent(h.slot)) sides.push("slot");
  if (sides.length) return void copyOut(h, sides, "built");
  shut(h);
  sayWhy(h);
  slotHost().send({ kind: "turn", ask: null, tell: closedText(h, false) });
}

/** `becomeShared` undone: the player goes on in the game, and the account's rules settle what is unsent and who built last. */
function ownAgain(h: Hand) {
  saves.cloudQueue = saves.cloudQueue.then(async () => {
    while (saves.saveInFlight) await saves.saveInFlight;
    if (mapInHand() !== h || !locked()) return;
    const was = saves.switching;
    saves.switching = true; // no autosave between the record and `hand`
    try {
      if (!await unshareSlot(h.key, h.write)) { h.strange = true; return ended(h); }
      if (mapInHand() === h) letGo(h, false);
    } finally { saves.switching = was; }
    setTurn(null);
    saves.cloudClaimed = saves.cloudTaken = "";
    await publishSlots();
    void cloudKick();
  }).catch((err) => {
    console.error("a map no longer shared is not an ordinary game yet:", err); // i18n-ignore
    h.timer = setTimeout(() => { if (mapInHand() === h) ended(h); }, SOON_MS);
  });
}

// ---------------------------------------------------------------- saves

/** The server has a save of this page's, whose changes `base` has. */
function wentIn(h: Hand) {
  h.upAt = Date.now();
  h.failedAt = 0;
  h.refused = undefined;
  h.n++;
}
const sayRefused = (h: Hand) => { if (h.refused) slotHost().send({ kind: "turn", tell: [h.refused] }); };

/** The slot was written (or is to be sent for another reason): up now, or once its gap has passed. */
export function mapWritten(byHand = false) {
  const h = mapInHand();
  if (!h) return;
  sayAlone(h);
  sendWhenDue(h, byHand);
}
/** The player saved by hand, and the slot has it: if the server won't take it, they are told why. */
export function mapSavedByHand() {
  const h = mapInHand();
  void h?.job.then(() => { if (mapInHand() === h && !h.giving) sayRefused(h); });
}
/** The page hides, and may close: changes go up now, and the clock's progress if the last save is over two minutes old. */
export function mapFlush() {
  const h = mapInHand();
  if (h) sendWhenDue(h, h.written.edit !== h.base.savedEdit || Date.now() - h.upAt >= GAP_MS);
}

const slotOwes = (h: Hand) => h.written.edit !== h.base.savedEdit || h.written.at !== h.base.savedAt;
function sendWhenDue(h: Hand, atOnce = false) {
  clearTimeout(h.timer);
  if (mapInHand() !== h || h.busy || h.giving || h.copying || saves.turn || !locked() || h.last?.state !== "yours" || spent(h) || !slotOwes(h)) return;
  const gap = atOnce ? 0 : h.written.edit !== h.base.savedEdit ? GAP_MS : CLOCK_GAP_MS;
  const wait = (h.failedAt ? againAt(h) : h.upAt + gap) - Date.now();
  if (wait > 0) { h.timer = setTimeout(() => sendWhenDue(h), wait); return; }
  void send(h, false).then((r) => {
    if (mapInHand() !== h || h.copying) return;
    if ("end" in r) return ended(h);
    if (r.is === "marked") return void copyOut(h, ["memory"], r.why);
    if (r.is === "check") return ask(h, 0);
    sendWhenDue(h);
  });
}

/** The slot as stored sent. What follows a refusal is the caller's. */
function send(h: Hand, done: boolean): Promise<SharedSave> {
  const ctx = saves.cloudCtx;
  h.busy = "save";
  const sent = (ctx ? saveShared(ctx, h.key, (s) => { h.base = { ...h.base, sent: [...h.base.sent, s] }; }, done) : Promise.resolve({ is: "skip" } as const))
    .catch((err): SharedSave => { console.error("a shared map was not sent:", err); return { is: "failed" }; }) // i18n-ignore
    .then((r) => {
      h.busy = undefined;
      const was = h.refused;
      if ("is" in r && r.is === "ok") {
        h.base = confirmed(h.base, r);
        wentIn(h);
      } else {
        h.failedAt = Date.now();
        h.refused = "text" in r ? r.text : undefined;
      }
      if (mapInHand() === h) sayAlone(h);
      if (h.refused !== was) void publishSlots(); // the saves panel reads it in the record
      return r;
    });
  h.job = sent;
  return sent;
}

/** The turn given back: nothing more changes the map, and the last save takes the turn with it (`done`), or `done` goes alone
 * when the server has all there is. `save` false: this page isn't on the newest version, so there is nothing of it to send.
 * `leaving`: called in the game's queue, after all that came before, so nothing that waits in it can be waited for. */
export function giveBack({ save = true, leaving = false }: { save?: boolean; leaving?: boolean } = {}): Promise<void> {
  const h = mapInHand();
  if (!h || h.copying || !locked()) return Promise.resolve();
  return h.giving ??= give(h, save, leaving).catch((err) => { console.error("the turn was not given back:", err); ask(h, SOON_MS); }).finally(() => { h.giving = null; }); // i18n-ignore
}
async function give(h: Hand, save: boolean, leaving: boolean) {
  const host = slotHost(), again = h.stuck;
  h.wanting = "no";
  h.want = h.stuck = false;
  setTurn("handing"); // (an edit waiting for its download is let go, so the queue moves on)
  sayWhy(h);
  await h.job;
  const here = () => mapInHand() === h && !h.copying;
  if (save && here()) {
    if (!panicState.modelDown) {
      if (!leaving) {
        await host.inQueue(() => host.finishEdits(h.line));
        for (let t = 0; t < NAMES_MS && host.nameOwed(); t += 50) await new Promise((go) => setTimeout(go, 50));
      }
      const wrote = await autosave();
      if (!here()) return;
      if (!wrote && h.strange) return ask(h, 0);
      if (!wrote) { h.failedAt = Date.now(); h.refused = undefined; return notGiven(h, again); }
    }
    if (h.base.rev && slotOwes(h)) {
      const r = await send(h, true);
      if (!here()) return;
      if ("end" in r) return ended(h);
      if (r.is === "marked") return void copyOut(h, ["memory"], r.why);
      if (r.is === "check") return ask(h, 0);
      if (r.is !== "ok") return notGiven(h, again);
    }
  }
  if (!here()) return;
  if (owes(h)) return ask(h, 0);
  h.over = h.turn;
  h.shows = "watching";
  h.n++;
  setTurn("watching");
  await publishSlots();
  ask(h, 0);
}
/** The last save can't be made or sent: the page goes on with the turn, or tries until it is taken (`take` reads which). `again`:
 * it was being tried already, and the player has the reason. */
function notGiven(h: Hand, again: boolean) {
  h.kept = !!h.news?.wanted;
  h.n++;
  if (!again) sayRefused(h);
  if (cantBuild(h) || goesNow(h)) {
    h.stuck = true;
    return ask(h, Math.min(againAt(h) - Date.now(), CHECK_MS));
  }
  h.wanting = "free";
  setTurn(null);
  void publishSlots();
  ask(h, 0);
}

// ---------------------------------------------------------------- the newest version, and the own copy

/** The newest version in place of the one in hand, which has nothing unsent. The slot isn't touched before it has loaded whole. */
async function loadNewest(h: Hand, from: Side | "server", before: Promise<unknown>) {
  const host = slotHost();
  const giveUp = (why: MessageKey = "loadText.failed") => {
    h.wanting = "no"; // so the next answer gives the turn back
    host.send({ kind: "turn", tell: [why] });
  };
  await before;
  h.busy = "load"; // (a save that just ended cleared it)
  try {
    const ctx = saves.cloudCtx, rec = await readSync(h.key), name = slotName(h.key, await readStored(h.key));
    const got = from === "server" ? ctx ? await fetchShared(ctx, h.map, { name }) : { failed: "failed" as const } : null;
    if (got && "end" in got) return ended(h);
    if (got && "failed" in got) return giveUp(got.failed === "newer" ? newerKey() : got.failed === "damaged" ? "clockWorker.saveDamaged" : undefined);
    if (!rec) return giveUp();
    await host.inQueue(async () => {
      while (saves.saveInFlight) await saves.saveInFlight;
      if (mapInHand() !== h || h.copying || !locked() || owes(h)) return; // the rule settles it
      const at = got ? null : await adoptShared(h.key), stored = got?.stored ?? at?.stored;
      if (!stored) return giveUp();
      saves.switching = true;
      try {
        await host.loadGame(stored.bytes, "autosave");
        saves.edited = false;
        heldFrom({ ...stored, origin: stored.origin ?? saves.gameOrigin });
        h.base = at ? copyOf(at.stored, at.rec) : { rev: got!.rev, edit: editOf(stored), at: stored.at, savedEdit: editOf(stored), savedAt: stored.at, sent: [] };
        h.written = { edit: editOf(stored), at: stored.at };
        saves.dirty = saves.loadLowered;
        saves.savedAt = Date.now();
        if (at) h.write = at.stored.write!;
        else {
          // (the card's figures from the game itself, not as another player's page sent them)
          const whole = { ...got!, stored: { ...stored, ...await host.slotSummary(), day: Math.floor(host.gameNow() / 86400), origin: saves.gameOrigin } };
          try { h.write = await writeShared(h.key, whole, h.slot?.write ?? h.write, { id: rec.id, acct: rec.acct, local: rec.local }, { map: h.map, acct: h.acct, turn: h.turn }); } catch (err) {
            // what the slot holds is older than the game: never sent as built on the newest
            console.error("the newest version was not stored:", err); // i18n-ignore
            h.base.rev = 0;
            h.write = "";
            h.strange = true;
            if (!(err instanceof SlotTakenError)) giveUp();
            return;
          }
        }
        h.strange = false;
        h.slot = undefined;
        tellTabs(h.key);
      } catch (err) {
        letGo(h, true);
        setTurn(null);
        host.openFailed(err, name);
      } finally { saves.switching = false; }
    });
    await publishSlots();
  } finally {
    h.busy = undefined;
    h.n++;
    if (mapInHand() === h && !h.copying) ask(h, 0);
  }
}

/** Why changes can't go on the shared map: someone built first, another tab has the slot, or the server's reason for refusing a
 * friend's save (`marked`: its `why`). */
type Lost = "built" | "tab" | "modded" | "sandbox" | (string & {}) | undefined;
/** `copyOut`, not before 5 s after the last that failed. */
function copySoon(h: Hand, sides: Side[], lost: Lost) {
  const wait = h.uncopiedAt + SOON_MS - Date.now();
  if (wait > 0) return ask(h, wait);
  void copyOut(h, sides, lost);
}
/** Each of `sides` made a game of the player's own, the first of them played on. In the game's queue, so that no change falls
 * between the copy's bytes and the move to its slot. If storage refuses, the slot stays as it is and nothing more is changed. */
async function copyOut(h: Hand, sides: Side[], lost: Lost) {
  const host = slotHost();
  h.copying = true;
  clearTimeout(h.timer);
  let moved = false, why: unknown, copiedEdit = 0;
  // (a stopped track model has no changes but the slot's, which wait there for the next opening)
  if (!panicState.modelDown) await host.inQueue(async () => {
    await host.finishEdits();
    while (saves.saveInFlight) await saves.saveInFlight;
    if (mapInHand() !== h) { moved = true; return; }
    // (the map could still be changed until this came up in the queue)
    if (sides[0] !== "memory" && owes(h)) sides = ["memory", ...sides];
    const was = saves.activeLease, clips = takeClips(), wasSwitching = saves.switching;
    saves.switching = true; // no autosave until the page is in the copy
    let lease: SlotLease | null = null;
    try {
      const copied = async (side: Side) => {
        const to = "slot-" + crypto.randomUUID(), l = await leaseSlot(to);
        if (!l) throw new Error("no lock for the copy"); // i18n-ignore
        try {
          if (side === "slot") await ownCopy(h.key, to);
          else await host.roomFor(async () => {
            const save = await gameRecord();
            await ownCopy(h.key, to, { save, write: h.write, locked: !!was });
            copiedEdit = editOf(save);
          }, true);
        } catch (err) { l.release(); throw err; }
        return { to, l };
      };
      const first = await copied(sides[0]);
      lease = first.l;
      // the page is in the copy from here, whatever comes of the other side: that one's changes stand in the shared slot's record
      saves.activeSlot = first.to;
      hold(lease);
      was?.release();
      letGo(h, true, { shows: "own", tell: h.closed ? closedText(h, true) : [lostText(h, lost)] });
      if (sides[0] === "memory") {
        void deleteClips(clips.keys);
        saves.seenEdit = copiedEdit;
        saves.dirty = saves.edited = saves.editAt > copiedEdit;
        saves.savedAt = Date.now();
      } else {
        clips.putBack();
        const stored = (await readStored(first.to))!;
        try { await host.loadGame(stored.bytes, "autosave"); } catch (err) { moved = true; setTurn(null); return host.openFailed(err, slotName(first.to, stored)); }
        heldFrom(stored);
        saves.edited = false;
        saves.dirty = saves.loadLowered;
      }
      saves.saveFailure = undefined;
      moved = true;
      setTurn(null);
      void cloudAfterWrite(first.to, true, false);
      tellTabs(first.to);
      for (const side of sides.slice(1)) {
        try { const other = await copied(side); other.l.release(); void cloudAfterWrite(other.to, true, false); } catch (err) { console.error("the shared slot's own changes wait in it:", err); } // i18n-ignore
      }
    } catch (err) { why = err; if (!moved) clips.putBack(); } finally { saves.switching = wasSwitching && !moved; }
  });
  if (!moved) {
    console.error("no own copy of a shared map could be made:", why ?? "the track model has stopped"); // i18n-ignore
    h.copying = false;
    h.uncopiedAt = Date.now();
    if (mapInHand() === h) {
      setTurn("watching");
      if (h.closed) h.timer = setTimeout(() => { if (mapInHand() === h) ended(h); }, SOON_MS);
      else ask(h, SOON_MS);
    }
  }
  await publishSlots();
}
function lostText(h: Hand, lost: Lost): string {
  switch (lost) {
    case "built": return named("clockWorker.turnLostName", "clockWorker.turnLost", otherBuilder(h));
    case "tab": return "clockWorker.turnLostTab" satisfies MessageKey;
    case "modded": return "clockWorker.turnLostMod" satisfies MessageKey;
    case "sandbox": return "clockWorker.turnLostSandbox" satisfies MessageKey;
    default: return "clockWorker.turnLostRefused" satisfies MessageKey;
  }
}
/** What the player is told once the map is closed to them: their own game isn't "not shared with you". */
function closedText(h: Hand, copied: boolean): MessageKey[] {
  return [...(h.lent ? ["clockWorker.mapClosed" as const] : []), ...(copied ? ["clockWorker.mapClosedCopy" as const] : [])];
}
/** Who built here before this page's changes were sent, for the notice. */
function otherBuilder(h: Hand): string | undefined {
  const { by, who } = h.news ?? {};
  return [by, who].find((p) => p && !p.me && p.name)?.name;
}
