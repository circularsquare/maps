// A worker's WASM start, made once more when it fails (loadfail, 2026-11-06): one dropped or
// cut-short fetch of the .wasm (a busy local server, a rebuild replacing files, a flaky connection)
// otherwise ended the whole load at "Failed to load". wasm-bindgen's init keeps nothing from a failed
// try, so calling it again starts clean. A memory refusal is not retried: it would only fail again.

import { WholeFiles } from "./wholeFiles";

const WASM_PAGE = 65536;
const MAX_WASM32_PAGES = 65536;
const CAP_STEP_BYTES = 128 * 2 ** 20;
const CAP_MIN_BYTES = 256 * 2 ** 20;

/** `init` starts from the file at `url`, which is fetched again into the browser's cache before the second start. */
export async function initWasm<T>(url: string, init: () => Promise<T>, what: string): Promise<T> {
  try {
    return await init();
  } catch (err) {
    if (/memory/i.test(String(err))) throw err;
    console.warn(`${what}: WASM did not start (${err}); trying again`); // i18n-ignore
    const failed = await new WholeFiles({ WebAssembly: url }, () => {}).again(["WebAssembly"]);
    if (failed) throw failed;
    return init();
  }
}

function readU32(bytes: Uint8Array, pos: number): [number, number] {
  let val = 0, shift = 0;
  while (pos < bytes.length) {
    const b = bytes[pos++];
    val |= (b & 0x7f) << shift;
    if ((b & 0x80) === 0) return [val >>> 0, pos];
    shift += 7;
    if (shift > 35) throw new Error("invalid LEB128"); // i18n-ignore
  }
  throw new Error("truncated LEB128"); // i18n-ignore
}

function writeU32(n: number): number[] {
  const out: number[] = [];
  let v = n >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

/** T-2868: rewrites a WebAssembly binary's memory section (id 5) to declare `maxPages` (64 KiB pages) as its
 * linear memory's maximum, clamped to [min, 65536] and no higher than any maximum already declared. Returns the
 * original bytes unchanged if the header or memory section has an unexpected shape. */
export function withMaxMemory(bytes: Uint8Array, maxPages: number): Uint8Array {
  if (bytes.length < 8 || bytes[0] !== 0x00 || bytes[1] !== 0x61 || bytes[2] !== 0x73 || bytes[3] !== 0x6d) return bytes;
  let pos = 8;
  while (pos < bytes.length) {
    const secStart = pos;
    const id = bytes[pos++];
    const [size, payloadStart] = readU32(bytes, pos);
    const payloadEnd = payloadStart + size;
    if (payloadEnd > bytes.length) return bytes;
    if (id === 5) {
      let p = payloadStart;
      const [count, afterCount] = readU32(bytes, p);
      p = afterCount;
      if (count !== 1 || p >= payloadEnd) return bytes;
      const flags = bytes[p++];
      if (flags !== 0 && flags !== 1) return bytes;
      const [min, afterMin] = readU32(bytes, p);
      p = afterMin;
      let existingMax: number | undefined;
      if (flags === 1) {
        const [m, afterMax] = readU32(bytes, p);
        existingMax = m;
        p = afterMax;
      }
      if (p !== payloadEnd) return bytes;
      const cap = Math.max(min, Math.min(Math.floor(maxPages), existingMax ?? MAX_WASM32_PAGES, MAX_WASM32_PAGES));
      const payload = [1, 1, ...writeU32(min), ...writeU32(cap)];
      const header = [5, ...writeU32(payload.length)];
      const out = new Uint8Array(secStart + header.length + payload.length + (bytes.length - payloadEnd));
      out.set(bytes.subarray(0, secStart), 0);
      out.set(header, secStart);
      out.set(payload, secStart + header.length);
      out.set(bytes.subarray(payloadEnd), secStart + header.length + payload.length);
      return out;
    }
    pos = payloadEnd;
  }
  return bytes;
}

/** T-2868: fetches `url` (retrying dropped fetches via `initWasm`) and instantiates it with a declared memory
 * maximum of `maxBytes`, stepping down by 128 MiB to 256 MiB if the browser cannot reserve that much contiguous
 * address space (32-bit SpiderMonkey), and finally unpatched if no capped reservation fits. Returns the cap
 * actually used (bytes), or undefined when instantiated unpatched. */
export async function initWasmWithMax<T>(
  url: string,
  maxBytes: number,
  init: (bytes: Uint8Array) => Promise<T>,
  what: string,
): Promise<{ out: T; maxBytes?: number }> {
  const bytes = await initWasm(url, async () => {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`failed to fetch Wasm: ${r.status} ${r.statusText}`); // i18n-ignore
    return new Uint8Array(await r.arrayBuffer());
  }, what);
  const caps: number[] = [];
  for (let b = maxBytes; b >= CAP_MIN_BYTES; b -= CAP_STEP_BYTES) caps.push(b);
  if (!caps.length && maxBytes > 0) caps.push(maxBytes);
  for (const cap of caps) {
    try {
      const patched = withMaxMemory(bytes, Math.floor(cap / WASM_PAGE));
      const out = await init(patched);
      return { out, maxBytes: patched === bytes ? undefined : cap };
    } catch (err) {
      if (!(err instanceof RangeError || /memory|alloc/i.test(String(err)))) throw err;
      console.warn(`${what}: WASM max memory ${Math.round(cap / 2 ** 20)} MB refused (${err}); trying less`); // i18n-ignore
    }
  }
  return { out: await init(bytes) };
}
