// T-4585: small digests of a network as demand reads it (demandClient.ts `Service`): one per station, one per line and
// field, one per other part (the frame, the fares, passages ...), so the diagnostics can name what differs between two
// networks: one that changed with no edit, or a reload's against the one its slot's kept trips were for. Never a key.

type Part = Record<string, unknown>;
interface Net { stations: readonly Part[]; lines: readonly Part[] }

export interface NetDigest {
  /** per top-level part besides the stations and lines */
  parts: Record<string, number>;
  /** per station id, its place, complex, level and upgrades */
  stations: Record<string, number>;
  /** per line id, per field */
  lines: Record<string, Record<string, number>>;
}

const f64 = new Float64Array(1);
const words = new Uint32Array(f64.buffer);
const mix = (h: number, v: number) => Math.imul(h ^ v, 16777619) >>> 0;

/** FNV-1a of a value's numbers, strings and shape (object keys in sorted order) */
function digest(v: unknown, h = 2166136261): number {
  if (typeof v === "number") {
    f64[0] = v;
    return mix(mix(h, words[0]), words[1]);
  }
  if (typeof v === "string") {
    h = mix(h, 0x73);
    for (let i = 0; i < v.length; i++) h = mix(h, v.charCodeAt(i));
    return h;
  }
  if (typeof v === "boolean") return mix(h, v ? 0x74 : 0x66);
  if (v === null || v === undefined) return mix(h, 0x6e);
  if (Array.isArray(v) || ArrayBuffer.isView(v)) {
    const a = v as unknown as ArrayLike<unknown>;
    h = mix(mix(h, 0x5b), a.length);
    for (let i = 0; i < a.length; i++) h = digest(a[i], h);
    return h;
  }
  if (typeof v === "object") {
    h = mix(h, 0x7b);
    for (const k of Object.keys(v).sort()) h = digest((v as Part)[k], digest(k, h));
    return h;
  }
  return h;
}

export function netDigest(net: Net): NetDigest {
  const parts: Record<string, number> = {};
  for (const [k, v] of Object.entries(net)) if (k !== "stations" && k !== "lines") parts[k] = digest(v);
  const stations: Record<string, number> = {};
  for (const { id, ...rest } of net.stations) stations[String(id)] = digest(rest);
  const lines: Record<string, Record<string, number>> = {};
  for (const { id, ...rest } of net.lines) {
    const f: Record<string, number> = {};
    for (const [k, v] of Object.entries(rest)) f[k] = digest(v);
    lines[String(id)] = f;
  }
  return { parts, stations, lines };
}

/** What differs from `a` to `b`, in brief (counts, the fields that moved, the first lines that did), or null */
export function netDiff(a: NetDigest, b: NetDigest): Record<string, unknown> | null {
  const out: Record<string, unknown> = {};
  const parts = [...new Set([...Object.keys(a.parts), ...Object.keys(b.parts)])].filter((k) => a.parts[k] !== b.parts[k]);
  if (parts.length) out.parts = parts;
  let added = 0, gone = 0, changed = 0;
  for (const id in b.stations) if (!(id in a.stations)) added++; else if (a.stations[id] !== b.stations[id]) changed++;
  for (const id in a.stations) if (!(id in b.stations)) gone++;
  if (added || gone || changed) out.stations = { of: Object.keys(b.stations).length, added, gone, changed };
  const moved: string[] = [], fields: Record<string, number> = {};
  let lAdded = 0, lGone = 0;
  for (const id in b.lines) {
    const x = a.lines[id], y = b.lines[id];
    if (!x) { lAdded++; continue; }
    const fs = [...new Set([...Object.keys(x), ...Object.keys(y)])].filter((k) => x[k] !== y[k]).sort();
    if (!fs.length) continue;
    moved.push(id + " " + fs.join("+"));
    for (const k of fs) fields[k] = (fields[k] ?? 0) + 1;
  }
  for (const id in a.lines) if (!(id in b.lines)) lGone++;
  if (moved.length || lAdded || lGone) out.lines = { of: Object.keys(b.lines).length, changed: moved.length, added: lAdded, gone: lGone, fields, first: moved.slice(0, 8) };
  return Object.keys(out).length ? out : null;
}
