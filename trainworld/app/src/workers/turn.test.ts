// docs/architecture.md "Taking turns on a shared map": every edit ends in the newest version or in an own copy.
// Two players, one with a second device, with tabs, a slot each and clocks that disagree and are set back play against the
// server's rules (a port of shonei-server's trainworld_turn.go `turnStep` and its save, and a restart), with requests and answers
// lost, late, twice and out of order. What the pages do with
// each decision is the least a page has to do.
// Run with: npm run test:ts --prefix trainworld/app src/workers/turn.test.ts
import { confirmed, copyOf, decide, owed, unsent, type Facts, type MapCopy, type Sent, type TurnAnswer, type TurnState, type Wanting } from "./turn";
import type { SharedTie, SyncRecord } from "./saveFile";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// ---------------------------------------------------------------- every combination of facts and answer
{
  // 4: changed after the clock was set back; the orders below have the later times
  const copies: MapCopy[] = [];
  for (const rev of [0, 1, 2]) for (const edit of [5, 4]) for (const at of [5, 4]) for (const sent of [[], [{ id: "mine", edit: 4, at: 4 }], [{ id: "mine", edit: 5, at: 5 }]])
    copies.push({ rev, edit, at, savedEdit: 5, savedAt: 5, sent });
  const states: TurnState[] = ["free", "yours", "coming", "asked", "taken"];
  const news = states.flatMap((state) => ["mine", "theirs"].map((upload) => ({ state, rev: 2, upload })));
  let n = 0;
  for (const memory of copies) for (const slot of [undefined, ...copies]) for (const wanting of ["no", "free", "asked"] as const)
    for (const busy of [undefined, "save", "load"] as const) for (const spent of [false, true])
      for (const answer of [null, { n: 1, state: "used" as const }, ...news.map((a) => ({ n: 1, ...a })), { n: 0, ...news[0] }])
        for (const last of answer ? [undefined] : [undefined, ...news]) {
          const f: Facts = { n: 1, wanting, spent, memory, slot, busy, last }, d = decide(f, answer), { step } = d;
          const say = (why: string) => `${why}: ${JSON.stringify({ f, answer, d })}`;
          n++;
          assert(step?.do, say("no decision"));
          const now = answer && answer.state !== "used" ? answer : last, others = !!now && now.state !== "free" && now.state !== "yours";
          const sides = [d.memory, ...(d.slot ? [d.slot] : [])], same = (c: MapCopy) => c.rev > 0 && (!now || c.rev === now.rev);
          if (answer?.n === 0 || answer?.state === "used") { assert(step.do === "again", say("an answer that says nothing is asked for again")); continue; }
          if (!answer) {
            assert(step.do === "unsure" && d.wanting === wanting, say("no answer gives nothing up"));
            assert(!!d.build === (wanting !== "no" && !others && !slot && same(d.memory)), say("building without an answer"));
            continue;
          }
          if (sides.some((c) => unsent(c) && (others || !same(c)))) assert(step.do === "copy" && d.wanting === "no", say("a change that can't be sent becomes an own copy"));
          if (step.do === "copy") assert(step.sides.length > 0 && step.sides.includes("memory") === unsent(d.memory) && step.sides.includes("slot") === (!!d.slot && unsent(d.slot)), say("every unsent side is copied"));
          else assert(!!d.build === (answer.state === "yours" && wanting !== "no" && !slot && same(d.memory)), say("building is for the turn on the newest version"));
          if (step.do === "load") assert(!unsent(d.memory) && (step.from === "slot" ? same(d.slot!) : !d.slot || !unsent(d.slot)), say("a load replaces nothing unsent"));
          if (step.do === "give") assert(step.save ? same(d.slot ?? d.memory) : !sides.some(unsent), say("the turn goes back with what is unsent, on the newest version"));
          if (step.do === "want") assert(!others || wanting === "asked", say("only Ask asks for a turn someone has"));
          if (step.do === "watch") assert(!sides.some(unsent) && d.wanting === "no" && step.done === !spent, say("watching leaves nothing unsent, and no request waiting"));
          if (step.do === "wait") assert(!!busy, say("waiting for nothing"));
        }
  assert(n > 100_000, `only ${n} combinations`);
}
{
  const rec: SyncRecord = { id: "g", rev: 7, syncedAt: 50, edit: 40, shared: { map: "m", acct: "a", write: "w", sent: [] } };
  const mine = copyOf({ at: 60, edit: 45, write: "w" }, rec), old = copyOf({ at: 60, edit: 40 }, rec);
  assert(mine.rev === 7 && unsent(mine), "a change since the last save is unsent");
  assert(old.rev === 0 && unsent(old), "bytes without the record's write id are unsent, on no version");
  assert(!owed(mine, 45) && owed({ ...mine, edit: 46 }, 45), "without the lock the slot's changes are the other tab's, and only those");
}

// ---------------------------------------------------------------- the server
/** alice's game; phone: bob's other device */
type Who = "alice" | "bob" | "phone";
const account = (who?: Who) => who === "phone" ? "bob" : who;
type Said = { state: TurnState; rev: number; upload: string; now?: boolean } | { state: "used" };
interface Ask { turn: string; want?: boolean; done?: boolean }
interface Save { turn: string; upload: string; base: number; edits: Set<number>; hours: number; done: boolean }
const ids = { n: 0 };
const newId = () => "id" + ++ids.n;

class Server {
  t = 0; rev = 1; upload = ""; edits = new Set<number>(); hours = 0; savedAt = 0;
  turn: { id: string; who: Who } | null = null;
  seen = 0;
  want: { id: string; who: Who; rank: number; last: number; coming: number | null } | null = null;
  past: string[] = [];

  private give(id: string, who: Who) { this.turn = { id, who }; this.seen = this.t; this.want = null; }
  restart() { this.want = null; this.past = []; this.seen = this.t; }
  check(who: Who, ask: Ask): Said {
    const turn = this.turn, want = this.want, state = this.move(who, ask), over: string[] = [];
    if (turn && this.turn?.id !== turn.id) over.push(turn.id);
    if (ask.done && ask.turn) over.push(ask.turn);
    if (want && this.want && want.id !== this.want.id && want.who === this.want.who) over.push(want.id);
    this.past = [...new Set([...this.past, ...over])].slice(-20);
    if (state === "used") return { state };
    return { state, rev: this.rev, upload: this.upload, now: state === "yours" && this.want?.coming != null };
  }
  private move(who: Who, ask: Ask): TurnState | "used" {
    const { t } = this;
    if (this.want && t - this.want.last >= 60) this.want = null;
    if (this.turn?.who === who && this.turn.id === ask.turn) {
      this.seen = t;
      if (!ask.done) return "yours";
      if (this.want) { this.give(this.want.id, this.want.who); return "taken"; }
      this.turn = null;
      return "free";
    }
    const waits = this.want?.who === who, open = !this.turn || t - this.seen >= 180;
    if (ask.done && waits && ask.turn === this.want!.id) this.want = null;
    if (ask.done || !ask.want) return open && !this.want ? "free" : "taken";
    if (ask.turn === this.turn?.id || (this.want && !waits && ask.turn === this.want.id) || this.past.includes(ask.turn)) return "used";
    if (this.turn?.who === who) { const w = this.want; this.give(ask.turn, who); this.want = w; return "yours"; }
    const rank = who === "alice" ? 2 : account(this.turn?.who) === account(who) ? 1 : 0;
    let coming: number | null = null;
    if (this.want) {
      if (!waits && rank <= this.want.rank) return "taken";
      coming = this.want.coming;
    }
    if (open || (coming !== null && t - coming >= 40)) { this.give(ask.turn, who); return "yours"; }
    if (rank > 0) coming ??= t;
    this.want = { id: ask.turn, who, rank, last: t, coming };
    return coming === null ? "asked" : "coming";
  }
  save(who: Who, s: Save): { ok: true; rev: number; state: TurnState } | { ok: false; code: "elsewhere" | "moved"; rev: number; upload: string } {
    const { rev, upload } = this;
    if (this.turn?.who !== who || this.turn.id !== s.turn) return { ok: false, code: "elsewhere", rev, upload };
    if (s.base !== rev) return { ok: false, code: "moved", rev, upload };
    for (const e of this.edits) assert(s.edits.has(e), `${who} saved over edit ${e}, which that page never loaded`);
    Object.assign(this, { rev: this.rev + 1, upload: s.upload, edits: s.edits, hours: s.hours, savedAt: this.t });
    return { ok: true, rev: this.rev, state: (this.check(who, { turn: s.turn, done: s.done }) as { state: TurnState }).state };
  }
}

// ---------------------------------------------------------------- the players, their slots and tabs
interface Slot { edits: Set<number>; hours: number; edit: number; at: number; write?: string; rec: SyncRecord & { shared: SharedTie } }
/** `tab`: the page that waits for the answer; without one it is heard whatever is open */
interface Message { p: Player; tab?: Tab; kind: "check" | "save"; ask?: Ask; run: () => unknown; reply?: unknown; got: (reply: any) => void }

class Player {
  slot: Slot;
  tabs: Tab[] = [];
  lock: Tab | null = null;
  copies: Set<number>[] = [];
  online = true; asleep = false;
  /** a tab from before sharing, and the slot's last change as it read it */
  old: { edits: Set<number>; hours: number; seen: number } | null = null;
  /** the turn ids of pages that went on as an own copy, and when `done` was last sent with each: again until it is answered */
  ended = new Map<string, number>();
  private reads = 0;
  constructor(readonly w: World, readonly who: Who, public offset: number) {
    this.slot = { edits: new Set(), hours: 0, edit: 1, at: 1, write: "w0", rec: { id: who, rev: 1, syncedAt: 1, edit: 1, shared: { map: "m", acct: who, write: "w0", sent: [] } } };
  }
  /** never the same millisecond twice: no hand is that quick */
  get now() { return Math.round((this.w.server.t + 1e6) * 1000 + this.offset) + ++this.reads; }
  open(wanting: Wanting = "free") { const tab = new Tab(this, wanting); this.tabs.push(tab); return tab; }
  get live() { return this.tabs.filter((t) => t.open); }
  copied(e: number) { return this.copies.some((c) => c.has(e)); }
  sayEnded() {
    const { server, net } = this.w;
    for (const [turn, at] of this.ended) if (server.t - at >= 20) {
      const ask = { turn, done: true };
      this.ended.set(turn, server.t);
      net.push({ p: this, kind: "check", ask, run: () => server.check(this.who, ask), got: () => this.ended.delete(turn) });
    }
  }
  settle() {
    const write = newId();
    this.slot.write = write;
    this.slot.rec = { ...this.slot.rec, rev: 0, edit: this.slot.edit, syncedAt: this.slot.at, shared: { map: "m", acct: this.who, write, sent: [] } };
  }
  /** sharedSlot.ts `adoptShared` */
  adopt() {
    const { slot } = this;
    if (slot.write === slot.rec.shared.write) return;
    const write = slot.write = newId();
    slot.rec = { ...slot.rec, rev: 0, edit: 0, syncedAt: 0, shared: { ...slot.rec.shared, write, sent: [] } };
  }
  oldWrites() {
    const { old } = this;
    if (!old || this.slot.edit !== old.seen) return; // the older build asks "later than": with the clock set back it can write over a change
    this.old = null;
    const edits = new Set(old.edits).add(this.w.newEdit());
    this.slot = { ...this.slot, edits, hours: old.hours, edit: this.now, at: this.now, write: undefined };
    this.lock?.loseLock();
  }
}

class Tab {
  open = true; locked: boolean; gate = false;
  memory: MapCopy; edits: Set<number>; hours: number; write?: string;
  /** the slot's last change as this page last read or wrote it */
  read: number;
  wanting: Wanting; spent = ""; n = 0; last?: Facts["last"];
  check: { at: number } | null = null; save: { at: number } | null = null; load: { from: "slot" | "server"; seen?: string } | null = null;
  nextCheck = 0; askAt: number | null = null; shows = "";
  /** the turn id this page had when an answer left it watching, so it asks for nothing with it any more */
  idle = "";
  constructor(readonly p: Player, wanting: Wanting) {
    this.locked = !p.lock;
    if (this.locked) { p.lock = this; p.adopt(); }
    this.wanting = this.locked ? wanting : "no";
    this.memory = copyOf(p.slot, p.slot.rec); this.read = p.slot.edit;
    this.edits = new Set(p.slot.edits); this.hours = p.slot.hours; this.write = p.slot.write;
    this.ask();
  }
  get w() { return this.p.w; }
  get theirs() { return this.locked && !this.foreign ? undefined : this.read; }
  get owes() { return owed(this.memory, this.theirs); }
  get foreign() { return this.p.slot.write !== this.write; }
  private tie(f: (s: SharedTie) => Partial<SharedTie>) { const { rec } = this.p.slot; this.p.slot.rec = { ...rec, shared: { ...rec.shared, ...f(rec.shared) } }; }

  edit() {
    if (!this.open || !this.gate) return;
    this.edits.add(this.w.newEdit());
    this.memory = { ...this.memory, edit: this.p.now, at: this.p.now };
  }
  /** the 2 minutes since the last save are over */
  saveDue() { if (this.open && this.gate && unsent(this.memory) && this.autosave()) this.send(false); }
  run(hours: number) { if (this.open && this.gate) { this.hours += hours; this.memory = { ...this.memory, at: this.p.now }; } }
  autosave(): boolean {
    if (!this.locked || this.foreign) return false;
    const { slot } = this.p, write = newId();
    this.memory = { ...this.memory, at: this.p.now };
    Object.assign(slot, { edits: new Set(this.edits), hours: this.hours, edit: this.memory.edit, at: this.memory.at, write });
    this.tie(() => ({ write }));
    this.write = write; this.read = slot.edit;
    return true;
  }
  private get turn() { return this.locked ? this.p.slot.rec.shared.turn ?? "" : ""; }
  private get over() { return !this.turn || this.spent === this.turn; }
  ask(a: { want?: boolean; fresh?: boolean } = {}) {
    if (!this.open || this.check) return;
    if (this.locked && a.fresh) this.tie(() => ({ turn: newId() }));
    const { turn, n, idle } = this, { server } = this.w, check = { at: server.t }, ask: Ask = { turn, want: a.want, done: this.over };
    this.check = check;
    this.nextCheck = server.t + 20; this.askAt = null;
    this.w.net.push({ p: this.p, tab: this, kind: "check", ask, run: () => {
      const said = server.check(this.p.who, ask);
      assert(!turn || turn !== idle || server.want?.id !== turn, `${this.p.who}'s request waits on, and the page has been watching since before this check`);
      return said;
    }, got: (r: Said) => {
      if (this.check !== check) return;
      this.check = null;
      if (r.state === "used") return this.take({ n, state: r.state });
      if (r.now) this.wanting = "no";
      this.take({ n, state: r.state, rev: r.rev, upload: r.upload });
    } });
  }
  private endTurn() { this.spent = this.turn; this.n++; this.ask(); }
  take(answer: TurnAnswer | null) {
    const { slot } = this.p;
    const d = decide({ n: this.n, wanting: this.wanting, spent: this.over, memory: this.memory, theirs: this.theirs, slot: this.locked && this.foreign ? copyOf(slot, slot.rec) : undefined,
      busy: this.save ? "save" : this.load ? "load" : undefined, last: this.last }, answer);
    if (answer && answer.state !== "used" && answer.n === this.n) this.last = answer;
    // also without an answer: `decide` confirms by the last one then, as for a tab that got the lock since
    if (this.last && (!answer || answer === this.last)) this.confirm(this.last);
    this.memory = d.memory; this.wanting = d.wanting; this.gate = d.build ?? this.gate; this.shows = d.shows ?? this.shows;
    const { step } = d;
    switch (step.do) {
      case "copy": return this.own(step.sides);
      case "give":
        if (step.save) { if (!this.foreign) this.autosave(); return this.send(true); }
        return this.endTurn();
      case "load": this.load = { from: step.from, seen: slot.write }; return;
      case "build": if (step.send) { if (this.autosave()) this.send(false); else this.ask(); } return;
      case "want": if (step.soon) this.askAt = this.w.server.t + 5; else this.ask({ want: true, fresh: step.fresh }); return;
      case "watch": this.idle = this.turn; if (step.done) this.endTurn(); return;
      case "again": return this.ask({ fresh: step.fresh });
    }
  }
  private confirm(now: { rev: number; upload: string }) {
    const { slot } = this.p, { rec } = slot;
    if (!this.locked || !rec.shared.sent.some((s) => s.id === now.upload)) return;
    const c = confirmed({ ...copyOf(slot, rec), rev: rec.rev, savedEdit: rec.edit!, savedAt: rec.syncedAt, sent: rec.shared.sent }, now);
    slot.rec = { ...rec, rev: c.rev, edit: c.savedEdit, syncedAt: c.savedAt, shared: { ...rec.shared, sent: c.sent } };
  }
  private own(sides: ("memory" | "slot")[]) {
    const { p } = this;
    if (sides.includes("memory")) p.copies.push(new Set(this.edits));
    if (sides.includes("slot")) p.copies.push(new Set(p.slot.edits));
    if (this.turn) { p.ended.set(this.turn, -Infinity); p.sayEnded(); } // before the slot's record loses it
    if (sides.includes("slot") || (this.locked && !this.foreign)) p.settle();
    this.away();
  }
  away() { this.open = false; if (this.p.lock === this) this.p.lock = null; this.locked = false; }
  loseLock() {
    this.locked = false; this.p.lock = null; this.gate = false; this.wanting = "no"; this.n++;
    if (this.owes) this.own(["memory"]);
  }
  /** cloud.ts `saveShared`, up to the request */
  private saveShared(turn: string, begun: (sent: Sent) => void, done: boolean, got: (r: ReturnType<Server["save"]>, upload: string) => void) {
    const { slot } = this.p, c = copyOf(slot, slot.rec), sent = { id: newId(), edit: c.edit, at: c.at };
    this.tie((s) => ({ sent: [...s.sent, sent] }));
    begun(sent);
    const body: Save = { turn, upload: sent.id, base: c.rev, edits: new Set(slot.edits), hours: slot.hours, done };
    this.w.net.push({ p: this.p, tab: this, kind: "save", run: () => this.w.server.save(this.p.who, body), got: (r) => got(r, sent.id) });
  }
  send(done: boolean) {
    const { slot } = this.p, { turn } = slot.rec.shared;
    if (this.save) return;
    if (!copyOf(slot, slot.rec).rev || !turn) return this.ask();
    const save = this.save = { at: this.w.server.t };
    // another tab's bytes are no part of the memory
    const begun = (sent: Sent) => { if (!this.foreign) this.memory = { ...this.memory, sent: [...this.memory.sent, sent] }; };
    this.saveShared(turn, begun, done, (r, upload) => {
      if (this.save !== save) return;
      this.save = null;
      if (r.ok) {
        this.confirm({ rev: r.rev, upload });
        this.memory = confirmed(this.memory, { rev: r.rev, upload });
        this.last = { state: r.state, rev: r.rev, upload };
        this.n++;
        if (done) this.spent = turn;
      } else {
        if (r.upload === upload) this.w.resent++;
        if (this.w.blindMoved && r.code === "moved") { // what `upload` does for a game of one's own
          slot.rec = { ...slot.rec, rev: r.rev };
          this.memory = { ...this.memory, rev: r.rev };
          return this.send(done);
        }
      }
      this.ask();
    });
  }
  loaded(ok: boolean) {
    const { load, p } = this, { slot } = p, { server } = this.w;
    if (!load || !this.open) return;
    this.load = null;
    if (slot.write !== load.seen) return this.ask(); // `writeShared` throws: another tab wrote the slot meanwhile
    if (!ok) { this.wanting = "no"; return this.ask(); }
    if (load.from === "slot") {
      this.memory = copyOf(slot, slot.rec); this.edits = new Set(slot.edits); this.hours = slot.hours; this.write = slot.write; this.read = slot.edit;
    } else if (this.locked) {
      assert(!unsent(copyOf(slot, slot.rec)), "a load is about to replace a slot with an unsent change");
      const at = Math.min(p.now, Math.round((server.savedAt + 1e6) * 1000)), write = newId();
      this.edits = new Set(server.edits); this.hours = server.hours; this.write = write; this.read = at;
      p.slot = { edits: new Set(server.edits), hours: server.hours, edit: at, at, write, rec: { ...slot.rec, rev: server.rev, syncedAt: at, edit: at, shared: { ...slot.rec.shared, write, sent: [] } } };
      this.memory = copyOf(p.slot, p.slot.rec);
    }
    this.n++;
    this.ask();
  }
  press(wanting: Wanting) {
    if (!this.open) return;
    if (!this.locked && wanting === "asked" && !this.p.lock) {
      this.locked = true; this.p.lock = this; this.n++;
      this.p.adopt();
      if (!this.foreign) this.memory = copyOf(this.p.slot, this.p.slot.rec);
    }
    if (!this.locked) return;
    this.wanting = wanting;
    this.check = null;
    this.ask();
  }
  tick() {
    const { t } = this.w.server;
    if (this.save && t - this.save.at >= 180) { this.save = null; this.ask(); }
    if (this.check && t - this.check.at >= 20) { this.check = null; this.take(null); }
    if (this.askAt !== null && t >= this.askAt && this.wanting === "asked") this.ask({ want: true, fresh: this.over });
    else if (t >= this.nextCheck) this.ask();
  }
  /** the page closed: its slot written and one save tried. Not with changes the slot can't take: the rule settles those. */
  close() {
    if (!this.open || (this.owes && !this.autosave())) return;
    if (this.locked && !this.foreign) { this.autosave(); if (this.p.slot.rec.shared.turn && !this.save && this.last?.state === "yours") this.send(true); }
    this.away();
  }
  /** the tab dies: what no slot has is gone with it, as in any game */
  kill() {
    if (!this.open) return;
    for (const e of this.edits) if (!this.p.slot.edits.has(e)) this.w.died.add(e);
    this.away();
  }
}

class World {
  server = new Server();
  net: Message[] = [];
  edits = 0;
  died = new Set<number>();
  alice: Player; bob: Player;
  /** whether a message is lost on its way: "out" the request, "back" the answer */
  lose: (m: Message, way: "out" | "back") => boolean = () => false;
  /** whether the browser sends a request again by itself, the first one's answer cut off; and the saves refused for their own first */
  twice: (m: Message) => boolean = () => false;
  resent = 0;
  players: Player[];
  constructor(readonly blindMoved = false, a = 0, b = 0) { this.alice = new Player(this, "alice", a); this.bob = new Player(this, "bob", b); this.players = [this.alice, this.bob]; }
  newEdit() { return ++this.edits; }
  /** one step of message `i`: it reaches the server, or its answer the page */
  move(i: number) {
    const m = this.net[i], { p } = m, back = "reply" in m;
    if (!p.online || (back && p.asleep) || this.lose(m, back ? "back" : "out")) { this.net.splice(i, 1); return; }
    if (!back) { if (this.twice(m)) m.run(); m.reply = m.run(); return; }
    this.net.splice(i, 1);
    if (!m.tab || m.tab.open) m.got(m.reply);
  }
  /** `seconds` in which every message is through within the second */
  calm(seconds: number) {
    for (let s = 0; s < seconds; s++) {
      this.server.t++;
      for (let k = 0; this.net.length && k < 200; k++) this.move(0);
      for (const p of this.players) if (!p.asleep) { p.sayEnded(); for (const tab of p.live) { tab.loaded(true); tab.tick(); } }
    }
  }
  where(e: number) { return this.server.edits.has(e) ? "newest" : this.players.some((p) => p.copied(e)) ? "copy" : "lost"; }
  settle() {
    this.lose = this.twice = () => false;
    for (const p of this.players) { p.online = true; p.asleep = false; for (const tab of p.live) { tab.check = null; tab.ask(); } }
    this.calm(300);
    for (const p of this.players) for (const tab of p.live) { assert(!tab.owes, `${p.who} has a change unsent after five calm minutes (${tab.shows})`); tab.close(); }
    for (const p of this.players) { p.open("no"); this.calm(260); for (const tab of p.live) tab.close(); this.calm(5); }
    for (const p of this.players) assert(!unsent(copyOf(p.slot, p.slot.rec)), `${p.who}'s slot has a change nobody settled`);
    for (let e = 1; e <= this.edits; e++) assert(this.died.has(e) || this.where(e) !== "lost", `edit ${e} is lost`);
    for (const p of this.players) {
      const tab = p.open();
      this.calm(20);
      assert(tab.gate && tab.shows === "mine", `${p.who} can't build on a map nobody has (${tab.shows})`);
      tab.edit();
      tab.close();
      this.calm(5);
      assert(this.where(this.edits) === "newest", `${p.who}'s last edit didn't get through`);
    }
  }
}

// ---------------------------------------------------------------- the twelve orders of the plan's first check (T-5138)
function order(name: string, f: (w: World, a: Player, b: Player) => void) {
  const w = new World(false, 120_000, -90_000);
  try { f(w, w.alice, w.bob); w.settle(); }
  catch (err) { throw new Error(`order "${name}": ${(err as Error).message}`); }
}
const build = (w: World, p: Player) => { const tab = p.open(); w.calm(20); assert(tab.gate, `${p.who} should have the turn, is ${tab.shows}`); tab.edit(); return tab; };
const noSaves = (m: Message, way: "out" | "back") => m.kind === "save" && way === "out";

order("1a: killed with a change unsent, a friend builds and leaves", (w, a, b) => {
  const tab = build(w, b), mine = w.edits;
  tab.autosave(); tab.kill();
  w.calm(200);
  build(w, a).close();
  w.calm(5);
  b.open();
  w.calm(20);
  assert(b.copied(mine), "the change left in the slot becomes an own copy");
});
order("1b: killed with a change unsent, the friend is still building", (w, a, b) => {
  const tab = build(w, b), mine = w.edits;
  tab.autosave(); tab.kill();
  w.calm(200);
  const hers = build(w, a);
  b.open();
  w.calm(10);
  assert(b.copied(mine) && hers.gate, "an own copy, and the friend goes on building");
});
order("1c: woken to a free turn, and someone else is first", (w, a, b) => {
  const tab = build(w, b), mine = w.edits;
  w.lose = noSaves;
  tab.autosave();
  b.asleep = true;
  w.calm(200);
  // the turn is free in the answer that wakes him, and taken by the time he asks
  tab.take({ n: tab.n, state: "free", rev: w.server.rev, upload: w.server.upload });
  w.net = [];
  build(w, a);
  b.asleep = false; tab.check = null;
  tab.ask({ want: true, fresh: true });
  w.calm(5);
  assert(b.copied(mine) && !tab.open, "an own copy once the turn is someone else's");
});
order("1d: the line drops while the map opens", (w, _a, b) => {
  const tab = b.open();
  w.calm(1);
  b.online = false;
  w.calm(30);
  assert(tab.gate, "building goes on without a connection");
  tab.edit();
});
order("2: an hour of the clock, then the turn is given back", (w, _a, b) => {
  const tab = build(w, b);
  w.calm(30);
  tab.run(1);
  tab.press("no");
  w.calm(5);
  assert(w.server.hours === 1 && !w.server.turn, "the last save carries the clock");
});
order("3: leaving to the menu, and staying after all", (w, _a, b) => {
  const tab = build(w, b), mine = w.edits;
  tab.press("no");
  tab.gate = false;
  tab.press("free");
  w.calm(5);
  assert(tab.gate && w.where(mine) === "newest", "the turn is kept or taken again, and the edit is in");
  tab.close();
  w.calm(5);
  assert(!w.server.turn, "left with the last save");
});
order("4: the newest version doesn't load", (w, a, b) => {
  build(w, a).close();
  w.calm(5);
  const tab = b.open();
  for (let i = 0; i < 6; i++) { w.server.t++; while (w.net.length) w.move(0); tab.tick(); }
  assert(tab.load?.from === "server", "the newest version is loading");
  tab.loaded(false);
  while (w.net.length) w.move(0);
  assert(!w.server.turn && !tab.gate, "the turn is given back");
});
order("5: a matched upload confirms its own edits alone", (w, a, b) => {
  const tab = b.open();
  w.calm(20);
  const first = (tab.edit(), w.edits);
  let n = 0;
  w.lose = (m, way) => m.kind === "save" && (way === "back" ? true : n++ > 0);
  tab.autosave(); tab.send(false);
  while (w.net.length) w.move(0);
  tab.save = null;
  const second = (tab.edit(), w.edits);
  tab.autosave(); tab.send(false);
  while (w.net.length) w.move(0);
  b.asleep = true;
  w.calm(200);
  const hers = a.open();
  w.calm(5);
  b.asleep = false; tab.check = null; tab.ask();
  w.calm(5);
  assert(w.where(first) === "newest" && b.copied(second), "the first is in, the second in an own copy");
  assert(hers.open, "the friend isn't disturbed");
});
order("6: a second tab takes over after the first left a change", (w, a, b) => {
  const tab = build(w, b), two = b.open(), mine = w.edits;
  w.calm(2);
  assert(!two.locked && !two.gate, "the second tab watches");
  w.lose = noSaves;
  tab.edit();
  tab.autosave(); tab.kill();
  w.calm(200);
  w.lose = () => false;
  build(w, a).close();
  w.calm(5);
  two.press("asked");
  w.calm(5);
  assert(w.where(mine) !== "lost" && b.copied(mine + 1) && !two.open, "the slot's bytes are the copy");
});
order("6b: the same with nobody else building", (w, _a, b) => {
  const tab = build(w, b), two = b.open();
  w.lose = noSaves;
  tab.edit();
  tab.autosave(); tab.kill();
  w.lose = () => false;
  two.press("asked");
  w.calm(10);
  assert(two.gate && !b.copies.length && w.where(w.edits) === "newest", "its bytes are loaded from the slot and sent");
});
order("7: an old tab takes the slot while edits are only on screen", (w, _a, b) => {
  b.old = { edits: new Set(), hours: 0, seen: b.slot.edit };
  w.lose = noSaves;
  const tab = b.open();
  w.calm(5);
  w.net = [];
  tab.check = null;
  tab.edit();
  const mine = w.edits;
  b.oldWrites();
  assert(b.copied(mine) && !b.copied(mine + 1), "what was on screen is a copy");
  b.open();
  w.lose = () => false;
  w.calm(5);
  assert(b.copied(mine + 1), "bytes an old tab wrote are a copy too");
});
order("8: an edit made after the check went out", (w, a, b) => {
  const tab = build(w, b);
  w.lose = noSaves;
  b.asleep = true;
  w.calm(200);
  const hers = a.open();
  w.lose = () => false;
  w.calm(20);
  hers.edit();
  b.asleep = false; tab.check = null;
  tab.ask();
  tab.edit();
  const late = w.edits;
  w.calm(5);
  assert(b.copied(late), "the copy holds the changes up to the decision");
});
order("9: what is changed before the gate shuts is in the last save", (w, _a, b) => {
  const tab = build(w, b);
  tab.press("no");
  tab.edit(); // the crossovers finished in the queue, before the gate shuts
  const last = w.edits;
  w.calm(5);
  assert(!tab.gate && !w.server.turn && w.where(last) === "newest", "given back with it");
});
order("10: answers that take 12 seconds", (w, _a, b) => {
  const tab = b.open();
  for (let s = 0; s < 120 && !tab.gate; s++) { w.server.t++; if (s % 6 === 5 && w.net.length) w.move(0); tab.tick(); }
  assert(tab.shows === "mine", "the turn is taken all the same");
});
order("11: a crash right after the turn came", (w, _a, b) => {
  const tab = b.open();
  w.lose = (m, way) => way === "back" && !!w.server.turn && m.kind === "check";
  w.calm(3);
  assert(w.server.turn?.who === "bob" && tab.shows !== "mine", "had, and the answer lost");
  tab.kill();
  w.lose = () => false;
  const again = b.open();
  w.calm(3);
  assert(again.shows === "mine", "the id in the slot finds the turn again");
});
order("12: the last save can't go, and the page plays on", (w, a, b) => {
  const tab = build(w, b), mine = w.edits;
  w.lose = noSaves;
  tab.press("no");
  w.calm(5);
  tab.save = null;
  tab.press("free");
  w.calm(5);
  assert(tab.gate && !b.copies.length, "building again");
  b.asleep = true;
  w.calm(200);
  w.lose = () => false;
  a.open();
  w.calm(5);
  b.asleep = false; tab.check = null; tab.ask();
  w.calm(5);
  assert(b.copied(mine), "an own copy when the turn goes before it is sent");
});
order("an owner's request sent as the turn was free takes it from nobody", (w, a, b) => {
  const hers = a.open();
  w.move(0); w.move(0); // "free": her request is on its way
  const late = w.net.splice(0);
  const tab = b.open();
  while (w.net.length) w.move(0);
  w.net.push(...late);
  while (w.net.length) w.move(0);
  w.calm(60);
  assert(tab.gate && !hers.gate && w.server.turn?.who === "bob", "bob goes on building");
});
order("the same with its answer lost", (w, a, b) => {
  const hers = a.open();
  w.move(0); w.move(0);
  const late = w.net.splice(0);
  w.server.t += 10; // so her next check comes before his
  const tab = b.open();
  while (w.net.length) w.move(0);
  w.net.push(...late);
  w.move(0);
  assert(w.server.want?.coming != null, "her request waits, and he has 40 s");
  w.net = [];
  w.calm(60);
  assert(tab.gate && !hers.gate && !w.server.want && w.server.turn?.who === "bob", "bob goes on building");
});
order("the same with the request's end lost", (w, a, b) => {
  const hers = a.open();
  w.move(0); w.move(0);
  const late = w.net.splice(0);
  const tab = b.open();
  while (w.net.length) w.move(0);
  let n = 0;
  w.lose = (m) => m.kind === "check" && m.p === a && !!m.ask!.done && n++ === 0;
  w.net.push(...late);
  while (w.net.length) w.move(0);
  w.calm(60); // her next check comes just before his
  assert(n > 1 && tab.gate && !hers.gate && !w.server.want && w.server.turn?.who === "bob", "bob goes on building");
});
order("an own copy whose `done` is lost", (w, a, b) => {
  const tab = build(w, b);
  w.lose = noSaves;
  b.asleep = true;
  w.calm(200);
  const hers = build(w, a);
  b.asleep = false; tab.check = null;
  w.net = [];
  let n = 0;
  w.lose = (m) => m.p === b && !!m.ask?.done && n++ < 2;
  tab.press("asked");
  w.calm(5);
  assert(!tab.open && n === 1 && b.ended.size === 1, "his change is in an own copy, and the server hasn't heard");
  w.calm(45);
  assert(n > 2 && !b.ended.size && !w.server.want && hers.gate, "said again until it is answered");
});
order("a tab that gave its turn back gets the lock again, with another tab's turn", (w, _a, b) => {
  const tab = b.open();
  w.calm(5);
  tab.press("no");
  w.calm(5);
  assert(w.server.past.length === 1, "given back");
  tab.loseLock();
  const two = build(w, b), id = w.server.turn!.id;
  w.calm(30);
  two.kill();
  tab.press("asked");
  w.calm(5);
  assert(tab.gate && w.server.turn?.id === id, "the turn that is had is kept");
});
order("the clock set back an hour", (w, a, b) => {
  const tab = build(w, b), early = w.edits;
  w.calm(30);
  assert(w.where(early) === "newest", "saved");
  b.offset -= 3_600_000;
  tab.edit();
  const late = w.edits;
  b.asleep = true;
  w.calm(200);
  const hers = build(w, a);
  b.asleep = false; tab.check = null; tab.ask();
  w.calm(5);
  assert(b.copied(late), "what is built after it is unsent");
  w.calm(30);
  a.offset -= 3_600_000;
  hers.run(1);
  hers.press("no");
  w.calm(5);
  assert(w.server.hours === 1, "and so is the clock's progress");
});
order("a save whose answer is lost, and saves the browser sends twice", (w, _a, b) => {
  const tab = build(w, b), good = (why: string) => assert(w.where(w.edits) === "newest" && !b.copies.length, why);
  w.lose = (m, way) => m.kind === "save" && way === "back";
  w.calm(45);
  good("the check finds the page's own upload");
  assert(tab.gate, "and he goes on building");
  w.lose = () => false;
  tab.save = null;
  w.twice = (m) => m.kind === "save";
  tab.edit(); tab.saveDue();
  w.calm(5);
  good("`moved` by its own first sending");
  tab.edit(); tab.press("no");
  w.calm(5);
  good("`elsewhere`, as the first gave the turn back");
  assert(w.resent === 2 && !w.server.turn, "both refused for themselves");
});

/** The turn comes in an answer that is lost, after a friend built: the page builds on what it has and saves with the turn. */
function onAnOldVersion(blindMoved: boolean) {
  const w = new World(blindMoved), tab = w.bob.open();
  w.move(0); w.move(0); // "free": his request is on its way
  const late = w.net.splice(0);
  w.bob.asleep = true;
  build(w, w.alice).close();
  w.calm(5);
  w.bob.asleep = false;
  w.net.push(...late);
  w.move(0);
  w.net = [];
  w.server.t += 20;
  tab.tick();
  w.net = [];
  tab.edit();
  const mine = w.edits;
  tab.saveDue();
  w.calm(30);
  assert(w.bob.copied(mine), "a save refused as `moved` is no save");
  w.settle();
}
onAnOldVersion(false);
let fault = "";
try { onAnOldVersion(true); } catch (err) { fault = (err as Error).message; }
assert(fault.includes("never loaded"), `a refused save sent again on the version the server names must fail this test: "${fault}"`);

order("asked once, then lost asleep: it doesn't ask again by itself", (w, a, b) => {
  const hers = build(w, a), tab = b.open();
  w.calm(5);
  tab.press("asked");
  w.calm(10);
  assert(tab.shows === "asked", "he waits");
  hers.close();
  w.calm(10);
  assert(tab.gate, "the turn comes");
  b.asleep = true;
  w.calm(200);
  const again = build(w, a);
  b.asleep = false; tab.check = null; tab.ask();
  w.calm(60);
  assert(!tab.gate && tab.askAt === null && !w.server.want && again.gate, "he watches, and asks for nothing");
});

// ---------------------------------------------------------------- random orders
function random(seed: number) {
  let a = seed;
  return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const seen = { newest: 0, copies: 0, died: 0, saves: 0, resent: 0 };
function play(seed: number) {
  const r = random(seed), pick = <T>(l: T[]) => l[Math.floor(r() * l.length)], w = new World(false, (r() - 0.5) * 6e5, (r() - 0.5) * 6e5);
  if (r() < 0.3) w.players.push(new Player(w, "phone", (r() - 0.5) * 6e5));
  const lossy = r() * 0.3;
  w.lose = () => r() < lossy;
  w.twice = () => r() < 0.1;
  for (let i = 0; i < 250; i++) {
    w.server.t += r() < 0.03 ? 60 + r() * 200 : r() * 3;
    if (r() < 0.004) w.server.restart();
    if (w.net.length && r() < 0.6) { w.move(Math.floor(r() * r() * w.net.length)); continue; }
    const p = pick(w.players), tab = pick(p.live), x = r();
    if (!p.asleep) p.sayEnded();
    if (p.asleep) { if (x < 0.1) { p.asleep = false; for (const t of p.live) { t.check = null; t.ask(); } } continue; }
    if (!tab || (x < 0.02 && p.live.length < 3)) p.open(r() < 0.8 ? "free" : "no");
    else if (x < 0.31) tab.edit();
    else if (x < 0.32) p.offset = (r() - 0.5) * 6e5;
    else if (x < 0.38) tab.autosave();
    else if (x < 0.42) tab.saveDue();
    else if (x < 0.62) tab.tick();
    else if (x < 0.74) tab.loaded(r() < 0.85);
    else if (x < 0.80) tab.press("asked");
    else if (x < 0.84) tab.press("no");
    else if (x < 0.87) tab.press("free");
    else if (x < 0.90) tab.close();
    else if (x < 0.92) tab.kill();
    else if (x < 0.94) p.asleep = true;
    else if (x < 0.97) p.online = !p.online;
    else if (x < 0.985) p.old = { edits: new Set(p.slot.edits), hours: p.slot.hours, seen: p.slot.edit };
    else p.oldWrites();
  }
  w.settle();
  for (let e = 1; e <= w.edits; e++) { if (w.where(e) === "newest") seen.newest++; else if (w.where(e) !== "lost") seen.copies++; else seen.died++; }
  seen.saves += w.server.rev - 1; seen.resent += w.resent;
}
const SEEDS = 5000;
for (let seed = 1; seed <= SEEDS; seed++) {
  try { play(seed); }
  catch (err) { throw new Error(`random order, seed ${seed}: ${(err as Error).message}`); }
}
assert(seen.newest > SEEDS && seen.copies > SEEDS && seen.saves > SEEDS && seen.resent > SEEDS / 20, `the orders exercise little: ${JSON.stringify(seen)}`);
console.log(`turn: ${SEEDS} random orders, ${JSON.stringify(seen)}; ${Math.round(performance.now() / 1000)} s`); // i18n-ignore
