// T-4145: the edits waiting to show (notes/T-4145.md). Each is drawn and shown from the click, from what the page can
// tell (`ahead`), and armed by the worker's word for it (workers/clockWord.ts), whose parts replace the guess's.
// The worker numbers edits and outside changes. A network clears the map part through its number, rows clear the
// panel part and money clears the cost. A refused edit's entry goes in the frame its answer lands.
// T-4170, one path: an edit's entry is made in one place, when it is sent (`pendingSent`, which every edit passes), so an
// edit has at most one. What it shows is read from its op (`setOpGuess`: game/editGuess.ts, or the undo's from the
// networks), joined with what the caller drew at the click with `ahead()` (a ghost's box, a quoted price).
// T-4214: the same messages say which edits the map the tools pick on lacks (`editsOut`), which map clicks wait for.
// T-6773: a click can outlive its draw anchor, so each entry keeps the anchor of all its positions.

import { computed, signal } from "@preact/signals";
import { timed } from "./stepTimes";
import type { EdgeLook, EditOp, EditWord, MapPatch, StationBox } from "../workers/protocol";
import { TRAITS } from "../workers/editTraits";
import { clearPicture, takePicture } from "./stationPicture";
import type { DrawnEdge, NetworkBuffers, Strokes } from "../map/networkTypes";
import { keepBrought, keepReplaced, movedBox, movedRawStations, noneReplaced, type RawStations, type Replaced } from "../map/lineAhead";
import { anchor, anchorShift, type Anchor } from "../map/geo";
import { movedStrokes } from "../map/trackStrokes";
import type { BusAhead } from "../map/busAhead";

/** What an edit shows ahead of the worker: every part optional (notes/T-4145.md). */
export interface Show {
  /** a rail line's strokes draw these edges (null: the line is gone) */
  lines?: Map<number, Iterable<number> | null>;
  /** edges not drawn, track and lines */
  hideEdges?: Iterable<number>;
  /** edges drawn with a new look */
  edges?: Map<number, EdgeLook>;
  /** station node ids not drawn */
  hideStations?: Iterable<number>;
  stations?: StationBox[];
  /** line colours, 0-255 */
  colours?: Map<number, [number, number, number]>;
  /** panel fields by record ("line:12", "station:40", "edge:7") */
  fields?: Map<string, Record<string, unknown>>;
  /** cash taken at the click (the quote), the cash's units: only a figure the worker will charge exactly, else none */
  cost?: number;
  /** Without a quote, avoid drawing a likely refusal. This estimate never changes the displayed cash. */
  drawThreshold?: number;
  /** strokes and stations drawn as they are, and lines whose network strokes are not drawn (an undo's, from the network
   * before the edit) */
  track?: Strokes[];
  lineStrokes?: Strokes[];
  hideLines?: Iterable<number>;
  rawStations?: RawStations[];
  /** an undo's: its hidden ids and strokes are the map before the edit, so they stand in place of its patch's points */
  before?: true;
  /** bus and ferry lines drawn on a new route in the bus layer (map/busAhead.ts), until the rows that hold them: a part
   * of the panel's kind */
  buses?: Map<number, BusAhead>;
}

/** T-3060: the look of edges while a choice is made for them (the Select bar's rebuild), drawn under every edit's. It is not
 * an edit: nothing sends it and nothing clears it but its owner (`setPreview`). */
let preview: Map<number, EdgeLook> | null = null;
export function setPreview(edges: Map<number, EdgeLook> | null) {
  const was = preview;
  preview = edges?.size ? edges : null;
  if (was || preview) changed(true);
}

/** The edits drawn ahead, composed: every entry's map part, later edits over earlier ones. */
export interface Composed {
  lines: Map<number, Set<number> | null>;
  hideEdges: Set<number>;
  edges: Map<number, EdgeLook>;
  hideStations: Set<number>;
  stations: StationBox[];
  colours: Map<number, [number, number, number]>;
  track: Strokes[];
  lineStrokes: Strokes[];
  hideLines: Set<number>;
  rawStations: RawStations[];
  buses: Map<number, BusAhead>;
  patches: readonly MapPatch[];
}

interface Entry {
  /** -1 for an outside change or a guess without a current try */
  seq: number;
  show: Show;
  anchor: Anchor;
  /** the worker change number of its word, -1 before it */
  armed: number;
  /** which parts still show */
  map: boolean;
  panel: boolean;
  money: boolean;
  /** when its edit was clicked or sent: entries are drawn in this order */
  t: number;
  at: number;
  /** Only edits that clicks can wait for have a run (0 outside track runs). */
  run?: number;
  tries: boolean;
  patch?: MapPatch;
  atWord?: (laid: boolean) => Show | null;
}

/** A guess never sent (a caller that never sent its edit) goes after this, ms */
const GUESS_MAX_MS = 15_000;
let entries: Entry[] = [];
/** bumped on every change, so panels reading `shown` and `cashShown` redraw */
export const pendingVersion = signal(0);
let sending: Entry | null = null;
let sink: ((c: Composed, incoming?: NetworkBuffers) => void) | null = null;
let sweep = 0;

/** map/aheadShow.ts: where the composed map parts go. */
export function setAheadSink(f: (c: Composed, incoming?: NetworkBuffers) => void) { sink = f; }

function changed(mapToo: boolean, incoming?: NetworkBuffers) {
  pendingVersion.value++;
  if (mapToo) sink?.(compose(incoming ?? netNow()), incoming);
  pendingListener?.(false);
}

const unsent = (e: Entry) => e.seq < 0 && e.armed < 0;
function sweepGuesses() {
  if (sweep) return;
  sweep = window.setTimeout(() => {
    sweep = 0;
    const now = performance.now(), was = entries.length;
    entries = entries.filter(e => !unsent(e) || now - e.at < GUESS_MAX_MS);
    if (entries.length !== was) changed(true);
    if (entries.some(unsent)) sweepGuesses();
  }, GUESS_MAX_MS);
}

let doubled = 0;

/** (an empty list draws nothing, and an entry with only that would wait for a network that may never come) */
const some = (x: Iterable<unknown> | undefined) => !!x && !x[Symbol.iterator]().next().done;
/** what the network draws (an entry waits for the network that holds it) */
const hasDrawn = (s: Show) => !!(s.lines?.size || some(s.hideEdges) || s.edges?.size || some(s.hideStations) || s.stations?.length || s.colours?.size || s.track?.length || s.lineStrokes?.length || some(s.hideLines) || s.rawStations?.length);
/** anything drawn at the click: the network's, or the bus layer's */
const hasMap = (s: Show) => hasDrawn(s) || !!s.buses?.size;

/** T-5816: a later edit's look of an edge over an earlier one's: its fields win; its stretches join the earlier ones
 * (the later winning where they overlap), and a later look with none drops them, since it was made from the edge as the
 * model had it after them */
export function mergeLook(was: EdgeLook | undefined, look: EdgeLook): EdgeLook {
  const { spans: _, slots, ...rest } = was ?? {};
  // (a later type is for its own tracks)
  return { ...rest, ...(look.kind === undefined && slots !== undefined ? { slots } : {}), ...look, ...(look.spans && was?.spans ? { spans: [...was.spans, ...look.spans] } : {}) };
}

function moveShow(s: Show, from: Anchor, to: Anchor): Show {
  const near = s.stations?.[0]?.lx ?? s.track?.[0]?.seg[0] ?? s.lineStrokes?.[0]?.seg[0] ?? s.rawStations?.[0]?.st[0];
  const [dx, dy] = anchorShift(from, to, near), moved = { ...s };
  if (s.track) moved.track = s.track.map((t) => movedStrokes(t, dx, dy));
  if (s.lineStrokes) moved.lineStrokes = s.lineStrokes.map((t) => movedStrokes(t, dx, dy));
  if (s.stations) moved.stations = s.stations.map((b) => movedBox(b, dx, dy));
  if (s.rawStations) moved.rawStations = s.rawStations.map((r) => movedRawStations(r, dx, dy));
  return moved;
}

function atNow(e: Entry): Show {
  const now = anchor();
  if (e.anchor !== now) {
    e.show = moveShow(e.show, e.anchor, now);
    e.anchor = now;
  }
  return e.show;
}

// An outside change can arrive between a click and its word. Only unanswered guesses still use click order.
const order = (e: Entry) => e.armed < 0 ? Infinity : e.armed;
const inOrder = () => [...entries].sort((a, b) => order(a) - order(b) || a.t - b.t);
const changesPoints = (p?: MapPatch) => !!(p?.edges.length || p?.goneEdges.length);
const changesRows = (p: MapPatch) => changesPoints(p) || !!(p.nodes.length || p.goneNodes.length || p.lines?.length || p.goneLines?.length || p.newLines?.length);

export function canLayPatch(p: MapPatch, drawn = netNow()): boolean {
  return p.anchor === anchor().version && (!changesPoints(p) || (!!drawn && (drawn.anchor?.version ?? 0) === p.anchor));
}

// The list's identity is its version. A preview or a panel change must not rebuild the tools' snap grid.
let laid: readonly MapPatch[] = [];
export const pendingPatches = () => laid;

// Rows can arrive before the network. Their version must also be available inside atWord, before changed().
type RowEntry = { readonly armed: number; readonly patch: MapPatch };
let rows: readonly RowEntry[] | null = null;
export function pendingRows() {
  return rows ??= inOrder().filter((e): e is Entry & RowEntry => e.panel && !!e.patch);
}

export function patchEdges(patches: readonly MapPatch[], start = 0) {
  type Piece = { row: MapPatch["edges"][number]; pts: Float32Array; drawn?: DrawnEdge | null };
  const edges = new Map<number, Piece | null>();
  for (let k = start; k < patches.length; k++) {
    const p = patches[k];
    for (const id of p.goneEdges) edges.set(id, null);
    p.edges.forEach((row, i) => edges.set(row.id, { row, pts: p.pts[i], drawn: p.draw?.[i] }));
  }
  return edges;
}

export function hideEdge(c: Composed, id: number) {
  c.hideEdges.add(id);
  c.edges.delete(id);
  for (const edges of c.lines.values()) edges?.delete(id);
}

function lay(ordered: Entry[], drawn: NetworkBuffers | null) {
  const patches = ordered.flatMap(e => e.map && e.patch && changesPoints(e.patch) && canLayPatch(e.patch, drawn) ? [e.patch] : []);
  if (patches.length !== laid.length || patches.some((p, i) => p !== laid[i])) laid = patches;
  return laid;
}

function compose(drawn: NetworkBuffers | null): Composed {
  const ordered = inOrder();
  const c: Composed = { lines: new Map(), hideEdges: new Set(), edges: new Map(), hideStations: new Set(), stations: [], colours: new Map(), track: [], lineStrokes: [], hideLines: new Set(), rawStations: [], buses: new Map(), patches: lay(ordered, drawn) };
  if (preview) for (const [x, look] of preview) c.edges.set(x, look);
  for (const e of ordered) {
    // (the bus layer's routes come from the world, so they go with the rows, not the network)
    if (e.panel) for (const [l, b] of e.show.buses ?? []) c.buses.set(l, b);
    if (!e.map) continue;
    const s = atNow(e);
    for (const [l, edges] of s.lines ?? []) c.lines.set(l, edges ? new Set(edges) : null);
    // (an edge hidden by a later edit is not drawn by an earlier one's look or line)
    for (const id of s.hideEdges ?? []) hideEdge(c, id);
    if (e.patch && !s.before && canLayPatch(e.patch, drawn)) {
      for (const { id } of e.patch.edges) c.hideEdges.delete(id);
    }
    for (const [x, look] of s.edges ?? []) c.edges.set(x, mergeLook(c.edges.get(x), look));
    for (const x of s.hideStations ?? []) c.hideStations.add(x);
    c.stations.push(...(s.stations ?? []));
    for (const [l, rgb] of s.colours ?? []) c.colours.set(l, rgb);
    c.track.push(...(s.track ?? []));
    c.lineStrokes.push(...(s.lineStrokes ?? []));
    for (const x of s.hideLines ?? []) c.hideLines.add(x);
    c.rawStations.push(...(s.rawStations ?? []));
  }
  return c;
}

/** A handle on one edit shown ahead (`ahead`). */
export interface Ahead {
  /** `f` sends the edit (it must call `edit()` before it first awaits): the entry is keyed by that edit's seq, and
   * moves to the new one when called again (another try) */
  send<T>(f: () => Promise<T>): Promise<T>;
  /** taken away now */
  drop(): void;
  /** the guess replaced */
  set(show: Show): void;
}

function guessEntry(show: Show, now: number): Entry {
  const e: Entry = { seq: -1, show, anchor: anchor(), armed: -1, map: true, panel: true, money: true, t: now, at: now, tries: false };
  entries.push(e);
  return e;
}

/** Show an edit at the click. `tries`: a refusal leaves it shown, unkeyed, until `drop()` or the next `send` (an edit
 * sent several ways until one is taken). `atWord` (T-4214 stage E): parts read off the map the tools pick on when the
 * edit's word comes, its patch laid by then (workers/clockClient.ts), in place of the same parts drawn at the click. */
export function ahead(show: Show, opts: { tries?: boolean; atWord?: (laid: boolean) => Show | null } = {}): Ahead {
  const e = guessEntry(show, performance.now());
  e.tries = !!opts.tries;
  e.atWord = opts.atWord;
  sweepGuesses();
  changed(hasMap(show));
  return {
    send<T>(f: () => Promise<T>): Promise<T> {
      if (!entries.includes(e)) return f();
      if (sending && import.meta.env.DEV) console.warn("T-4170: an edit shown ahead was sent inside another's send");
      sending = e;
      e.seq = -1;
      e.at = performance.now();
      try { return f(); } finally {
        sending = null;
        if (e.seq < 0 && import.meta.env.DEV) console.warn("T-4145: an edit shown ahead was not sent at once; it goes in 15 s");
      }
    },
    drop() { drop(e); },
    set(s: Show) {
      if (!entries.includes(e)) return;
      e.show = s;
      e.anchor = anchor();
      changed(true);
    },
  };
}

function drop(e: Entry, redraw = (e.map && (!!e.patch || hasDrawn(e.show))) || (e.panel && !!e.show.buses?.size)) {
  const was = entries.length;
  entries = entries.filter((x) => x !== e);
  if (e.patch && e.panel) rows = null;
  if (entries.length !== was) changed(redraw);
}

// ---------------------------------------------------------------- from clockClient

/** Two shows as one: `b`'s parts over `a`'s where both say something of the same record, lists joined. */
export function mergeShow(a: Show, b: Show): Show {
  const out: Show = { ...a, ...b };
  const maps = ["lines", "edges", "colours", "buses"] as const;
  for (const k of maps) if (a[k] && b[k]) (out as Record<string, unknown>)[k] = new Map<number, unknown>([...a[k]!, ...b[k]!]);
  if (a.fields && b.fields) {
    const f = new Map(a.fields);
    for (const [r, v] of b.fields) f.set(r, { ...f.get(r), ...v });
    out.fields = f;
  }
  const lists = ["hideEdges", "hideStations", "stations", "track", "lineStrokes", "hideLines", "rawStations"] as const;
  for (const k of lists) if (a[k] && b[k]) (out as Record<string, unknown>)[k] = [...(a[k] as Iterable<unknown>), ...(b[k] as Iterable<unknown>)];
  return out;
}

/** T-4097: edits sent so far: a read of the track model asked after the nth is of the model holding the first n */
let sentCount = 0;
export const editsSentCount = () => sentCount;
/** T-4214 stage D: the seq of the edit sent last (a track run's next segment names the end of the one before by it) */
let lastSeq = -1;
export const lastSentSeq = () => lastSeq;

let opGuess: ((op: EditOp) => Show | null) | null = null;
/** the cash now and whether every price is paid (a sandbox), the cash's units */
let cashNow: () => { cash: number; sandbox: boolean } | null = () => null;
/** map/aheadShow.ts: where the cash is read (game/money.ts) */
export function setCashSource(f: () => { cash: number; sandbox: boolean } | null) { cashNow = f; }
/** map/aheadShow.ts: what an edit shows at its click, read from its op (game/editGuess.ts) */
export function setOpGuess(f: (op: EditOp) => Show | null) { opGuess = f; }

/** An edit went to the worker as `seq` (every edit passes here once): its one entry is made, from the `ahead` being sent
 * if there is one, with what its op says joined in. `quiet`: no other edit was unanswered. `stop`: a stop click's (T-2766),
 * which no map click waits for. */
export function pendingSent(seq: number, op: EditOp, quiet: boolean, stop = false) {
  const now = performance.now();
  let guess: Show | null = null;
  const ended = endBefore();
  if (op.op === "undo" || op.op === "redo") guess = undoGuess(op, quiet);
  else {
    noteEdit(seq, op, quiet);
    try { guess = opGuess?.(op) ?? null; } catch (err) { console.error("T-4170: an edit's guess failed", err); }
  }
  const e = sending ?? guessEntry(guess ?? {}, now);
  if (sending && guess) e.show = mergeShow(guess, atNow(e));
  sending = null;
  e.seq = seq;
  e.run = stop ? undefined : runTag;
  e.at = now;
  const affordable = priced(e.show, quiet, e);
  const redraw = affordable ? !!guess && hasMap(guess) : hasMap(e.show);
  if (!affordable) e.show = {};
  changed(redraw || ended);
  if (entries.filter((x) => x.seq === seq).length > 1) { doubled++; console.error("T-4170: two entries for one edit", seq, op.op); }
  // (after the guess, which reads whether any edit went since its read)
  sentCount++;
  lastSeq = seq;
  // T-4311: an undo or redo the track run did not send may take away the node it goes on from
  if ((op.op === "undo" || op.op === "redo") && !runTag) runBreak?.();
}

/** Whether an edit's show can stand, its price made right first: a price is shown only for an edit sent with no other
 * unanswered (another's could change it, and the worker's word gives the exact one a moment later), and an edit the cash
 * cannot pay (the worker refuses it) shows nothing. */
function priced(s: Show, quiet: boolean, self?: Entry): boolean {
  if (!quiet) { delete s.cost; return true; }
  const need = s.cost ?? s.drawThreshold ?? 0, m = cashNow();
  if (!(need > 0) || !m || m.sandbox) return true;
  let cash = m.cash;
  for (const x of entries) if (x !== self && x.money && x.show.cost) cash -= x.show.cost;
  return need <= cash + 1e-6;
}

/** Armed by its word or its answer: a part it has nothing for is done already (a panel edit's map, a free edit's cost),
 * so it waits only for the states that hold what it shows. False when nothing is left. */
function arm(e: Entry, upTo: number, noNet = false): boolean {
  e.armed = upTo;
  e.at = performance.now();
  // (no network follows a service edit or a rename: whatever it guessed on the map is not what the network will draw)
  e.map = !noNet && (e.run !== undefined || changesPoints(e.patch) || hasDrawn(e.show));
  e.panel = !!(e.patch || e.show.fields?.size || e.show.buses?.size);
  e.money = !!e.show.cost;
  return e.map || e.panel || e.money;
}

// ---------------------------------------------------------------- undo (stage 0b)

/** The newest edit on the undo history while nothing else was waiting, with the network drawn before it: an undo of it
 * right after is drawn at its click (`undoAhead`). `replaced`: what every network since then replaced, null once one of
 * them could not be copied (`keepReplaced`); `word`: its word's number, -1 before; `netIn`: a network holding it is drawn. */
let last: { seq: number; was: NetworkBuffers; replaced: Replaced | null; ok: boolean; word: number; netIn: boolean } | null = null;
let netNow: () => NetworkBuffers | null = () => null;
type UndoShow = (was: NetworkBuffers, now: NetworkBuffers, replaced: Replaced) => Show;
let undoShow: UndoShow | null = null;
/** map/aheadShow.ts: the network drawn now, and the undo's show from the network before an edit, the one now and what was
 * replaced between them */
export function setUndoSource(net: () => NetworkBuffers | null, show: UndoShow) { netNow = net; undoShow = show; }
/** A newer change of the map ends an undo's drawing of it as it was: what that change does to the same track or lines would
 * be hidden under it. The undo is then drawn from its patch. */
function endBefore(): boolean {
  let any = false;
  for (const e of entries) if (e.map && e.show.before) {
    const { before, track, lineStrokes, hideEdges, hideLines, hideStations, rawStations, ...rest } = e.show;
    e.show = rest;
    any = true;
  }
  return any;
}
/** edits outside the track model's undo history: the page keeps the fares' own (game/fareUndo.ts), loans have none */
const offHistory = (op: EditOp) => TRAITS[op.op].history === "off";
/** edits outside that history that change what is drawn: an undo after one takes back an older edit than it shows */
const drawnOffHistory = (op: EditOp) => TRAITS[op.op].history === "drawn";

/** An undo's show at its click: what the newest edit changed, from the network before it (null when that cannot be told) */
function undoGuess(op: EditOp, quiet: boolean): Show | null {
  const l = last, now = netNow();
  last = null;
  undoMiss = op.op !== "undo" ? "redo" : !l ? "no edit kept" : !l.ok ? "not answered" : !l.netIn ? "its network not in" : !quiet ? "another edit out" : !now || now === l.was || !undoShow ? "no network" : now.anchor?.version !== l.was.anchor?.version ? "the draw anchor moved" : !l.replaced ? "too much replaced, or no patch" : entries.some((e) => e.armed >= 0 && e.map) ? "another edit drawn ahead" : ""; // i18n-ignore: diagnostics, not shown to players
  return undoMiss ? null : undoShow!(l!.was, now!, l!.replaced!);
}
/** why the last undo was not drawn at its click, "" when it was (for checks) */
let undoMiss = "";

/** An edit on the undo history: kept with the network drawn before it, when nothing else is waiting. */
function noteEdit(seq: number, op: EditOp, quiet: boolean) {
  if (offHistory(op)) return;
  const was = netNow();
  last = !drawnOffHistory(op) && quiet && was && !entries.some((e) => e.armed >= 0 && e.map) ? { seq, was, replaced: noneReplaced(), ok: false, word: -1, netIn: false } : null;
}

export function pendingOutside(patch: MapPatch, upTo: number) {
  if (!changesRows(patch)) return;
  const t = performance.now(), map = changesPoints(patch);
  entries.push({ seq: -1, show: {}, anchor: anchor(), armed: upTo, patch, map, panel: true, money: false, t, at: t, tries: false });
  rows = null;
  if (map) endBefore();
  changed(map);
}

export function pendingWord(seq: number, word: EditWord, upTo: number, noNet = false, patch?: MapPatch) {
  // (an edit an undo would not take back whole: none is drawn at the undo's click)
  if (last?.seq === seq) { if (word.noUndo) last = null; else last.word = upTo; }
  const e = entries.find((x) => x.seq === seq);
  if (!e) return;
  const fromWord = wordShow(word);
  if (word.picture) takePicture(word.picture.id, word.picture.data);
  if (word.canRedo !== undefined) {
    fromWord.fields = new Map<string, Record<string, unknown>>([
      ["history", { canUndo: !word.noUndo, canRedo: word.canRedo }],
      ["pick", { patched: !!patch }],
    ]);
  }
  // Even an empty patch lets clicks proceed without waiting for a network.
  if (patch) e.run = undefined;
  const records = patch && changesRows(patch) ? patch : undefined;
  if (records) {
    e.patch = records;
    e.armed = upTo;
    rows = null;
    if (changesPoints(records) && !e.show.before) fromWord.track = [];
    // placedBox reads the patched points as well as the rows.
    if (e.atWord) lay(inOrder(), netNow());
  }
  let late: Show | null = null;
  try { late = e.atWord?.(!!patch) ?? null; } catch (err) { console.error("T-4214: an edit's drawing from the tools' map failed", err); }
  if (late) Object.assign(fromWord, late);
  // (a one-way word names no end nodes: the guess's are the same edges')
  if (fromWord.edges && e.show.edges) for (const [id, look] of fromWord.edges) { const ends = e.show.edges.get(id)?.ends; if (look.oneWay !== undefined && ends) look.ends = ends; }
  const drawn = changesPoints(e.patch) || hasMap(e.show) || hasMap(fromWord);
  e.show = { ...atNow(e), ...fromWord };
  if (!arm(e, upTo, noNet)) return drop(e, drawn);
  // (a word with nothing to draw, a cost alone, leaves the map as it is)
  changed(drawn);
}

function wordShow(w: EditWord): Show {
  const s: Show = {};
  if (w.lines?.length) s.lines = new Map(w.lines.map((l) => [l.line, l.edges]));
  // (a word's pieces, an empty list too, replace the guess's: T-5442, a piece the guess hid that the edit kept is drawn,
  // and a look the edit did not give is not)
  if (w.hideEdges) s.hideEdges = w.hideEdges;
  if (w.edges) s.edges = new Map(w.edges.map(({ edge, ...look }) => [edge, look]));
  if (w.hideStations?.length) s.hideStations = w.hideStations;
  if (w.colours?.length) s.colours = new Map(w.colours.map((c) => [c.line, c.rgb]));
  if (w.charge !== undefined) s.cost = w.charge;
  return s;
}

/** `seq`'s answer: refused, its entry goes now (or, tried several ways, waits unkeyed for the next try); taken and with
 * no word yet (a worker that sent none), armed now. */
export function pendingAnswer(seq: number, ok: boolean, upTo: number) {
  const e = entries.find((x) => x.seq === seq);
  if (last?.seq === seq) { if (ok) last.ok = true; else last = null; }
  if (!e) return;
  if (ok) {
    if (e.armed < 0) { if (arm(e, upTo)) changed(false); else drop(e); }
    return;
  }
  if (e.tries && e.armed < 0) {
    e.seq = -1;
    e.run = undefined;
    e.at = performance.now();
    sweepGuesses();
    changed(false);
    return;
  }
  drop(e);
}

/** Release the parts covered through this change number.
 * `net`: a network is about to be set (it builds what is drawn ahead, so this only updates the model); `pendingDrawn`
 * follows once it is. */
export function pendingTaken(upTo: number, what: { net?: NetworkBuffers; rows?: boolean; money?: boolean }): Map<number, Set<number> | null> {
  let map = false, any = false;
  /** the lines the cleared entries drew, the newest's edges each, for the dev check that the network holds them */
  const held = new Map<number, Set<number> | null>();
  if (what.net && last) {
    if (last.word >= 0 && last.word <= upTo) last.netIn = true;
    const { replaced } = last, now = netNow(), net = what.net;
    if (replaced && !(now && timed("undo.keep", () => keepReplaced(replaced, now, net)))) last.replaced = null;
  }
  for (const e of inOrder()) {
    if (what.net && e.map && (e.patch || e.anchor !== anchor())) map = any = true;
    if (e.armed < 0 || e.armed > upTo) continue;
    if (what.net && e.map) {
      e.map = false;
      map = any = true;
      for (const [l, edges] of e.show.lines ?? []) held.set(l, edges ? new Set(edges) : null);
    }
    if (what.rows && e.panel) {
      e.panel = false;
      if (e.patch) rows = null;
      any = true;
      if (e.show.buses?.size) map = true;
    }
    if (what.money && e.money) { e.money = false; any = true; }
  }
  // a line drawn ahead looks as the world says (running or not, fast), which a new line gets with its rows
  const redraw = !!what.rows && !what.net && entries.some((e) => e.map && e.show.lines?.size);
  if (!any && !redraw) return held;
  entries = entries.filter((e) => e.map || e.panel || e.money);
  changed(map || redraw, what.net);
  return held;
}

/** The network `pendingTaken` was told of is drawn. */
export function pendingDrawn(net: NetworkBuffers) {
  if (last?.replaced) keepBrought(last.replaced, net);
}

/** No pending edit can carry over to a new game or survive the loss of the model. */
export function pendingClear() {
  clearPicture();
  last = null;
  pendingListener?.(true);
  if (!entries.length) return;
  entries = [];
  rows = null;
  changed(true);
}

/** T-4170: the entries waiting now and how many times two shared a seq, for checks (checks/t4170-one-path.mjs). */
export function pendingNow() {
  const now = performance.now();
  return { doubled, out: entries.filter(isOut).map(e => ({ seq: e.seq, word: e.armed, run: e.run })), entries: entries.map((e) => ({ seq: e.seq, armed: e.armed, map: e.map, panel: e.panel, money: e.money, tries: e.tries, ageMs: Math.round(now - e.at) })), undo: last && { seq: last.seq, ok: last.ok, word: last.word, netIn: last.netIn, sameNet: last.was === netNow() }, undoMiss };
}

// ---------------------------------------------------------------- T-4214: edits out, which map clicks wait for

const isOut = (e: Entry) => e.run !== undefined && e.map;
let runTag = 0;
let pendingListener: ((cleared: boolean) => void) | null = null;
export function setPendingListener(f: (cleared: boolean) => void) { pendingListener = f; }

/** `f` sends the edits of the track tool's run `run` (it must call `edit()` before it first awaits). */
export function asRun<T>(run: number, f: () => T): T {
  const was = runTag;
  runTag = run;
  try { return f(); } finally { runTag = was; }
}
/** the track run whose edit is being sent (`asRun`), 0 for none: game/world.ts keeps it across an undo's waits */
export const sendingRun = () => runTag;

/** T-4311: told when the node a track run goes on from may be gone, and map/tools.ts ends the run: an undo or redo sent
 * from outside the run, or the worker's model rebuilt after a panic (`breakRun`) */
let runBreak: (() => void) | null = null;
export function setRunBreak(f: () => void) { runBreak = f; }
export function breakRun() { runBreak?.(); }

/** How many edits are out, leaving out those of track run `run` (0: none left out). */
export function editsOut(run = 0): number {
  let n = 0;
  for (const e of entries) if (isOut(e) && (!run || e.run !== run)) n++;
  return n;
}

/** The worker abandoned this edit's follow-up after answering it. */
export function releaseClickWait(seq: number) {
  const e = entries.find(x => x.seq === seq);
  if (e) drop(e);
}

// ---------------------------------------------------------------- what panels read

// Group names in both lists read these. Map and cash changes alone must leave those readers still.
export const panelFields = computed(() => {
  void pendingVersion.value;
  const fields = [];
  for (let i = entries.length - 1; i >= 0; i--) {
    const e = entries[i];
    if (e.panel && e.show.fields?.size) fields.push(e.show.fields);
  }
  return fields.length ? fields : null;
});

/** The value an edit not yet in the world gives `record`'s `field` (the newest), else `value`. */
export function shown<T>(record: string, field: string, value: T): T {
  const fields = panelFields.value;
  if (!fields) return value;
  for (const row of fields) {
    const f = row.get(record);
    if (f && field in f) return f[field] as T;
  }
  return value;
}

/** The cash less what edits not yet in the money cost (their quote, then the worker's charge). */
export function cashShown(cash: number): number {
  void pendingVersion.value;
  let c = cash;
  for (const e of entries) if (e.money && e.show.cost) c -= e.show.cost;
  return c;
}

/** Whether any edit is waiting to show (undo reads it). */
export function anyPending(): boolean {
  return entries.length > 0;
}
