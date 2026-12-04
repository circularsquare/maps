// T-5382: a JS context's heap snapshot, summarised: its biggest object groups by constructor (self size) and who holds
// its ArrayBuffer bytes (each backing store's ArrayBuffer, the typed array on it and that array's holder, by property
// name). The snapshot is kept as a Buffer, never one string, so a page's or worker's 300+ MB snapshot can be read.
import { createWriteStream } from 'node:fs';
import { mb } from './memory.mjs';

/** take a snapshot of the context behind `session` (a flat session of `rawCdp`); `file` also writes it out */
export async function takeSnapshot(cdp, session, file = null) {
  const parts = [], out = file ? createWriteStream(file) : null;
  const off = cdp.on('HeapProfiler.addHeapSnapshotChunk', (p, s) => { if (s !== session) return; const b = Buffer.from(p.chunk); parts.push(b); out?.write(b); });
  try {
    await cdp.send('HeapProfiler.enable', {}, session);
    await cdp.send('HeapProfiler.takeHeapSnapshot', { reportProgress: false }, session, 600000);
  } finally {
    off();
    if (out) await new Promise((r) => out.end(r));
  }
  return Buffer.concat(parts);
}

/** the non-negative integers of the array after `"key":[`, read off the bytes */
function numbersAt(buf, key) {
  const at = buf.indexOf(`"${key}":[`);
  if (at < 0) return new Uint32Array(0);
  let out = new Uint32Array(1 << 20), n = 0, v = 0, inNum = false;
  for (let i = at + key.length + 4; i < buf.length; i++) {
    const c = buf[i];
    if (c >= 48 && c <= 57) { v = v * 10 + (c - 48); inNum = true; continue; }
    if (inNum) {
      if (n === out.length) { const o = new Uint32Array(out.length * 2); o.set(out); out = o; }
      out[n++] = v; v = 0; inNum = false;
    }
    if (c === 93) break;
  }
  return out.subarray(0, n);
}

/** `top` biggest groups: `byName` [constructor or (type), MB, count], `buffers` [holder path, MB, count] */
export function summarise(buf, top = 30) {
  const nodesAt = buf.indexOf('"nodes":[');
  const meta = JSON.parse(buf.toString('utf8', 0, nodesAt).replace(/,\s*$/, '') + '}').snapshot.meta;
  const nodes = numbersAt(buf, 'nodes'), edges = numbersAt(buf, 'edges');
  const sAt = buf.indexOf('"strings":[');
  const strings = JSON.parse(buf.toString('utf8', sAt + 10, buf.lastIndexOf(']') + 1));
  const NF = meta.node_fields.length, EF = meta.edge_fields.length, ntypes = meta.node_types[0], etypes = meta.edge_types[0];
  const [iType, iName, iSize, iEdges] = ['type', 'name', 'self_size', 'edge_count'].map((f) => meta.node_fields.indexOf(f));
  const [eType, eName, eTo] = ['type', 'name_or_index', 'to_node'].map((f) => meta.edge_fields.indexOf(f));
  const count = nodes.length / NF;
  const first = new Uint32Array(count + 1);
  for (let k = 0; k < count; k++) first[k + 1] = first[k] + nodes[k * NF + iEdges] * EF;
  const type = (k) => ntypes[nodes[k * NF + iType]], name = (k) => strings[nodes[k * NF + iName]], size = (k) => nodes[k * NF + iSize];
  const edgeName = (e) => (['element', 'hidden'].includes(etypes[edges[e + eType]]) ? '[]' : String(strings[edges[e + eName]]));
  const label = (k) => (['object', 'native', 'closure'].includes(type(k)) ? name(k).slice(0, 60) : `(${type(k)})`);

  const by = new Map();
  let total = 0;
  for (let k = 0; k < count; k++) {
    const l = label(k), e = by.get(l) ?? by.set(l, [0, 0]).get(l);
    e[0] += size(k); e[1]++; total += size(k);
  }
  // each backing store (the target of an ArrayBuffer's `backing_store` edge) and its ArrayBuffer
  const store = new Map();
  for (let k = 0; k < count; k++) for (let e = first[k]; e < first[k + 1]; e += EF) if (edgeName(e) === 'backing_store') store.set(k, edges[e + eTo] / NF);
  // the first strong retainer of each node in `want`, by one pass over every edge: [retainer, edge name]
  const retainers = (want) => {
    const got = new Map();
    for (let k = 0; k < count && got.size < want.size; k++) {
      if (type(k) === 'synthetic') continue;
      for (let e = first[k]; e < first[k + 1]; e += EF) {
        const to = edges[e + eTo] / NF;
        if (want.has(to) && !got.has(to) && etypes[edges[e + eType]] !== 'weak') got.set(to, [k, edgeName(e)]);
      }
    }
    return got;
  };
  const r1 = retainers(new Set(store.keys()));
  const r2 = retainers(new Set([...r1.values()].map(([k]) => k)));
  const r3 = retainers(new Set([...r2.values()].map(([k]) => k)));
  const buffers = new Map();
  for (const [ab, bs] of store) {
    const path = [label(ab)];
    let k = ab;
    for (const r of [r1, r2, r3]) { const x = r.get(k); if (!x) break; path.push(`${x[1]}@${label(x[0])}`); k = x[0]; }
    const l = path.join(' <- '), e = buffers.get(l) ?? buffers.set(l, [0, 0]).get(l);
    e[0] += size(bs); e[1]++;
  }
  const rank = (m) => [...m].sort((a, b) => b[1][0] - a[1][0]).slice(0, top).map(([l, [b, n]]) => [l, mb(b), n]);
  return { nodes: count, totalMB: mb(total), byName: rank(by), buffersMB: mb([...store.values()].reduce((a, b) => a + size(b), 0)), buffers: rank(buffers) };
}
