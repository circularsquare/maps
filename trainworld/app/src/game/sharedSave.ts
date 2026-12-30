// T-3115: a save shared to Community so others can open a copy (notes/T-2887.md, "Open a copy"; shonei-server's
// docs/trainworld-api.md). `forShare` makes what goes up; `copyFromShare` checks a stranger's file before the loader
// sees any of it and makes the bytes that open as the viewer's own copy. The server checks only the outer shape.
//
// What a save holds that others then see: the network (stations and their names, lines and their names, groups), the
// money and its history (each region's only its last DAYS_KEPT days: `forShare` leaves the older ones behind, T-3642), the zones opened, the achievements, the line sound notes. What it never held: the game's
// name (the slot's, outside the bytes), account or device ids, playtime, other settings (localStorage). The Getting
// started card's progress, currency and map drawings stay private.
//
// Against a hostile file: sizes are capped before and while unpacking (a gzip bomb stops at the cap); the header is
// parsed by JSON.parse alone, walked with depth, size and key limits (no `__proto__`, `constructor` or `prototype`
// keys, every number finite, strings short), and each field must have its type or the file is refused; unknown
// fields are dropped; the copy is re-encoded from the checked header, so the loader reads only what passed. The
// network bytes go to the track model as any loaded file's do: its reader refuses what it cannot read, a panic is
// caught and the model replaced (clock.worker.ts `afterLoadPanic`), and the copy loads into a new slot, so nothing
// of the viewer's is touched whatever happens.

import { KIND_FARE_KEYS } from "./fareCurve";
import { isLineShape } from "./lineShape";
import { decompressGzip } from "../workers/gzip";
import { GZIP_DAMAGED } from "../workers/gzipCore";
import { saveHeaderLength } from "../workers/saveCodec";
import { DAYS_KEPT } from "../workers/ledgerFold";
import { appendLineageHop, cleanLineage, encodeSave, fleetFields, isLineageShare, isNewerTrackFormat, isRetiredTrackFormat, isSaveLineage, isThisWorld, NEW_HEADWAY_KINDS, SAVE_FORMAT, SAVE_HEADER_FIELDS, SAVE_LEVEL, savedBorders, stripLineageSnapshots, type LineageHop, type SaveHeader } from "../workers/saveFile";

/** Match shonei-server's MaxTwCommunitySave and MaxTwCommunitySaveUnpacked so viewers can open every shared copy. */
export const MAX_SHARED_SAVE = 4 << 20;
const MAX_RAW = 128 << 20;
/** A stranger's header is parsed only up to this; a shared copy's region ledgers are cut to DAYS_KEPT days, so a real
 * one is far under it */
const MAX_HEADER = 32 << 20;
const MAX_DEPTH = 8, MAX_NODES = 4_000_000, MAX_STRING = 1000, MAX_KEYS = 100_000;
const BAD_KEYS = new Set(["__proto__", "constructor", "prototype"]);

/** Why a copy did not open: "version" (another world, a retired or newer format), "big" (over the size limit), "bad" (not a save, damaged). */
export class CopyRefused extends Error {
  constructor(readonly why: "version" | "bad" | "big") { super(why); }
}

/** `gz` unpacked; throws CopyRefused: "bad" when the stream is cut short or damaged, "big" for any other failure (past
 * `cap` bytes, or no room to unpack it), which says nothing about the bytes (T-3642) */
async function gunzipCapped(gz: Uint8Array, cap: number): Promise<Uint8Array> {
  try { return await decompressGzip(gz, cap); }
  catch (e) { throw new CopyRefused(String((e as Error | null)?.message ?? e).includes(GZIP_DAMAGED) ? "bad" : "big"); }
}

const plain = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const num = (v: unknown) => typeof v === "number" && Number.isFinite(v);
const str = (v: unknown) => typeof v === "string";
const arr = (f: (v: unknown) => boolean) => (v: unknown) => Array.isArray(v) && v.every(f);
const rec = (f: (v: unknown) => boolean) => (v: unknown) => plain(v) && Object.values(v).every(f);
const entries = arr((e) => plain(e) && Object.values(e).every((x) => x === undefined || num(x)));
const opt = (f: (v: unknown) => boolean) => (v: unknown) => v === undefined || f(v);

/** Each header field's shape; every field of `SaveHeader` must be here (the type says so). */
const FIELDS: Record<keyof SaveHeader, (v: unknown) => boolean> = {
  currency: opt(str),
  drawings: opt(arr(arr(num))),
  rules: opt((v) => v === "next"),
  game: (v) => v === "anitabuilder", format: (v) => num(v) && Number.isInteger(v), city: str, region: opt(str), cities: opt(arr(str)),
  clock: (v) => num(v) && (v as number) >= 0, cash: num, loan: opt(num), loanPay: opt(num), loanDays: opt(num),
  ...fleetFields(opt(num)),
  fares: (v) => plain(v) && num(v.base) && num(v.perKm) && opt(arr((p) => Array.isArray(p) && p.length === 2 && p.every(num)))(v.nodes)
    && opt(rec(num))(v.scales) && opt(rec(num))(v.cityScales) && opt((b) => typeof b === "boolean")(v.byCity) && opt(rec(num))(v.lines) && opt(str)(v.baseline) && opt(str)(v.ref) && opt((b) => b === "usd")(v.basis)
    && ["income", ...KIND_FARE_KEYS, "transfer", "perStop"].every((k) => opt(num)(v[k])),
  ledger: entries, hours: opt(entries),
  regions: opt(rec((r) => plain(r) && opt(entries)(r.ledger) && opt(entries)(r.hours))),
  lineDays: opt(rec(arr(num))),
  running: opt(arr(num)),
  stars: opt(rec(num)), goals: opt(rec(rec(num))),
  notes: opt(rec((n) => Array.isArray(n) && n.length === 2 && num(n[0]) && str(n[1]))),
  shapes: opt(rec(isLineShape)), madeSymbols: opt(rec(str)), hidden: opt(arr(str)), schematic: opt(arr(str)),
  mode: opt((m) => m === "normal" || m === "sandbox"), start: opt(str), dayShift: opt((v) => typeof v === "number" && Number.isFinite(v)), opened: opt(arr(str)),
  demandFine: opt(arr(str)), demandBuilt: opt(arr(arr(str))), demandCosts: opt(rec((v) => Array.isArray(v) && v.length >= 5 && v.length <= 7 && v.every((x) => num(x) && (x as number) >= 0))), newCars: opt(num), newWeekendShare: opt(num), newHeadway: opt((v) => plain(v) && Object.keys(v).every((k) => (NEW_HEADWAY_KINDS as readonly string[]).includes(k)) && Object.values(v).every((h) => Array.isArray(h) && (h.length === 3 || h.length === 5) && h.every(num))), level: opt(num), release: opt(str),
  bought: opt(arr(str)), guide: opt(plain), achievements: opt(rec((a) => plain(a) && num(a.at) && opt(str)(a.of) && opt(num)(a.v) && opt(arr(str))(a.in))),
  home: opt(str), copy: opt(str), lineage: opt(isSaveLineage), modded: opt(arr(str)),
  borders: opt((v) => plain(v) && Object.keys(savedBorders(v)).length === Object.keys(v).length),
  inactive: opt(arr(str)), legacyAsked: opt((v) => v === true), typesAsked: opt((v) => v === true), busesOpposite: opt((v) => typeof v === "boolean"),
};

/** Whether a parsed value stays inside the limits: depth, node (up to `maxNodes`) and key counts, string lengths,
 * finite numbers, no key that could reach a prototype; "big" past the node count. */
function withinLimits(root: unknown, maxNodes: number): "ok" | "big" | "bad" {
  let nodes = 0;
  const walk = (v: unknown, depth: number): boolean => {
    if (++nodes > maxNodes) return false;
    if (typeof v === "number") return Number.isFinite(v);
    if (typeof v === "string") return v.length <= MAX_STRING;
    if (v === null || typeof v === "boolean") return true;
    if (typeof v !== "object" || depth >= MAX_DEPTH) return false;
    if (Array.isArray(v)) return v.every((x) => walk(x, depth + 1));
    const keys = Object.keys(v);
    if (keys.length > MAX_KEYS) return false;
    return keys.every((k) => !BAD_KEYS.has(k) && k.length <= MAX_STRING && walk((v as Record<string, unknown>)[k], depth + 1));
  };
  return walk(root, 0) ? "ok" : nodes > maxNodes ? "big" : "bad";
}

/** A save's header and network out of its file, checked; throws CopyRefused. `own`: the playing game's save, which
 * is under no shared-save size limit (`forShare` cuts it and checks what it makes). */
async function readChecked(gz: Uint8Array, own = false): Promise<{ header: SaveHeader; track: Uint8Array }> {
  if (!own && gz.length > MAX_SHARED_SAVE) throw new CopyRefused("big");
  if (gz[0] !== 0x1f || gz[1] !== 0x8b) throw new CopyRefused("bad");
  const raw = await gunzipCapped(gz, MAX_RAW);
  const n = saveHeaderLength(raw);
  if (n === null || 8 + n + 4 > raw.length) throw new CopyRefused("bad");
  if (!own && n > MAX_HEADER) throw new CopyRefused("big");
  let parsed: unknown;
  try { parsed = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(raw.subarray(8, 8 + n))); } catch { throw new CopyRefused("bad"); }
  if (!plain(parsed)) throw new CopyRefused("bad");
  const limits = withinLimits(parsed, own ? Infinity : MAX_NODES);
  if (limits !== "ok") throw new CopyRefused(limits);
  if (parsed.game !== "anitabuilder") throw new CopyRefused("bad");
  if (!num(parsed.format) || (parsed.format as number) > SAVE_FORMAT) throw new CopyRefused("version");
  // T-4014: a newer build's level; its unknown fields are dropped below, which a copy may do
  if (parsed.level !== undefined && !((parsed.level as number) <= SAVE_LEVEL)) throw new CopyRefused("version");
  const header: Record<string, unknown> = {};
  for (const k of Object.keys(parsed)) if (SAVE_HEADER_FIELDS.has(k)) header[k] = parsed[k];
  for (const [k, ok] of Object.entries(FIELDS)) if (!ok(header[k])) throw new CopyRefused("bad");
  const track = raw.slice(8 + n);
  const magic = new TextDecoder().decode(track.subarray(0, 4));
  if (isRetiredTrackFormat(track) || isNewerTrackFormat(track)) throw new CopyRefused("version");
  if (!/^TWT[4-7]$/.test(magic)) throw new CopyRefused("bad");
  const h = header as unknown as SaveHeader;
  if (!isThisWorld(h)) throw new CopyRefused("version");
  const { currency: _c, drawings: _d, guide: _g, ...shared } = h;
  return { header: shared, track };
}

/** The playing game's save as it goes up with a share, its private parts and its regions' old days out; "big" when it
 * is over a limit a viewer's copy is checked against, null if it is not a save this build can read back. */
export async function forShare(bytes: Uint8Array): Promise<Uint8Array | "big" | null> {
  try {
    const { header, track } = await readChecked(bytes, true);
    const { copy: legacyCopy, lineage, ...rest } = header;
    const kept = lineage ? stripLineageSnapshots(cleanLineage(lineage, legacyCopy)) : legacyCopy ? cleanLineage(undefined, legacyCopy) : undefined;
    const out = await encodeSave(recentRegions({ ...rest, ...(kept ? { lineage: kept } : {}) }), track);
    await readChecked(out); // every check `copyFromShare` makes, so what goes up opens
    return out;
  } catch (e) { return e instanceof CopyRefused && e.why === "big" ? "big" : null; }
}

/** `h` with each region's day ledger cut to its last DAYS_KEPT days (the 30-day chart, yesterday's figures), keeping
 * its last entry: the region ledgers are most of a long game's header even after `foldLedger` folds older days into
 * weeks and months (notes/T-3642.md). The network's own ledger stays whole. */
function recentRegions(h: SaveHeader): SaveHeader {
  const today = h.ledger.at(-1)?.day;
  if (!h.regions || today === undefined) return h;
  const cut = today - DAYS_KEPT;
  const regions = Object.fromEntries(Object.entries(h.regions).map(([k, r]) =>
    [k, { ...r, ledger: (r.ledger ?? []).filter((d, i, all) => d.day >= cut || i === all.length - 1) }]));
  return { ...h, regions };
}

/** A shared save, as downloaded, checked and made the viewer's copy of share `hop`: tagged with its lineage (so its
 * figures never rank and earlier hops stay intact), no Getting started card, and the legacy station redraw not yet
 * offered (the sharer's answer was theirs, T-5325). Throws CopyRefused. */
export async function copyFromShare(gz: Uint8Array, hop: LineageHop): Promise<Uint8Array> {
  if (!isLineageShare(hop?.share)) throw new CopyRefused("bad");
  const { header, track } = await readChecked(gz);
  const { legacyAsked: _l, copy: legacyCopy, lineage, ...rest } = header;
  const base = lineage ? stripLineageSnapshots(cleanLineage(lineage, legacyCopy)) : legacyCopy ? cleanLineage(undefined, legacyCopy) : undefined;
  const next = appendLineageHop(base, hop);
  const parent = next.hops?.at(-1)?.share;
  return encodeSave({ ...rest, ...(parent ? { copy: parent } : {}), lineage: next }, track);
}
