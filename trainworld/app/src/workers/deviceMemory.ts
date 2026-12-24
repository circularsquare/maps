// T-2122: the device as the demand pool sizes itself by it (notes/T-2122.md). A phone's browser tab has
// far less memory than the phone: iOS kills an iPhone's tab near 2 GB however much the phone holds, and
// Chrome on Android below 8 GB is 32-bit, its page and workers sharing one 4 GB address space. Chrome and
// Edge report the device's memory (`navigator.deviceMemory`, a power of two, at most 8); Safari and
// Firefox do not.

/** A WASM module's failed allocation (`failed_alloc` of either module) in words, as `isMemoryFailure` knows it; here
 * since the demand workers take no message text (game/loadText.ts) in. */
export const allocFailed = (bytes: number) => `out of memory: ${bytes} bytes could not be allocated`; // i18n-ignore: diagnostics

let mobile: boolean | null = null;
/** A phone or tablet, by its user agent (iPadOS gives a desktop Mac's, with touch) */
export function mobileDevice(): boolean {
  if (mobile === null) {
    const ua = navigator.userAgent;
    mobile = /Android|iPhone|iPad|iPod|Mobi/i.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);
  }
  return mobile;
}

let bits32: boolean | null = null;
/** T-2867: a 32-bit browser, whose page and workers share about 2-4 GB of address space however much the
 * machine holds (notes/T-2867.md). The user agent cannot tell: 32-bit Firefox on 64-bit Windows says "Win64; x64",
 * as a 64-bit one does. A resizable ArrayBuffer is the tell: a 32-bit engine refuses a 4 GB maximum at once,
 * and a 64-bit one only reserves it (3 ms). A browser too old to know the option is taken as 64-bit.
 * `?bits32=1` or `0` says, for checks. */
export function addressLimited(): boolean {
  if (bits32 === null) {
    const q = new URLSearchParams(location.search).get("bits32");
    if (q === "0" || q === "1") bits32 = q === "1";
    else try {
      new (ArrayBuffer as unknown as new (n: number, o: { maxByteLength: number }) => ArrayBuffer)(0, { maxByteLength: 2 ** 32 });
      bits32 = false;
    } catch { bits32 = true; }
  }
  return bits32;
}

/** GB, as `navigator.deviceMemory` reports it; 4 for a phone or tablet that does not report it;
 * undefined for any other device that does not (desktop Safari and Firefox) */
export function deviceGB(): number | undefined {
  const dm = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  return dm ?? (mobileDevice() ? 4 : undefined);
}

/** T-1205: what a game may take in all: about 8 GB (Anita, T-1199), less on a device with less
 * (`deviceGB` reports at most 8). Shown by Settings' Memory row and the saves' memory warning (T-3329). */
export function memBudget(): number {
  if (addressLimited()) return 1.5 * 2 ** 30; // T-2867: what a 32-bit browser's workers can share
  const dm = deviceGB();
  return (dm === undefined ? 6 : dm >= 8 ? 8 : dm * 0.75) * 2 ** 30;
}

/** T-3329: whether the browser says how much memory the device has (Chrome, Edge) or the budget is known for
 * another reason (a 32-bit browser). Elsewhere the budget is a guess and nothing warns against it. */
export const budgetKnown = (): boolean => addressLimited() || (navigator as Navigator & { deviceMemory?: number }).deviceMemory !== undefined;

/** T-3940: a phone or tablet whose browser does not report memory: every iPhone and iPad browser (all WebKit; iPadOS
 * Safari by its Mac user agent with touch) and Firefox on Android. An iPhone's tab is killed near 1.4-2 GB whatever
 * the phone holds (notes/T-3781.md), and the budget above is only a guess there. */
export const tabLimited = (): boolean => mobileDevice() && (navigator as Navigator & { deviceMemory?: number }).deviceMemory === undefined;

/** T-4103: a phone or tablet loads lighter, figures unchanged: its one solving worker is the aux worker too, and
 * a coarse zone is not refined for being looked at (notes/T-4103.md) */
export const phoneLoad = (): boolean => mobileDevice();

/** A phone or tablet, or a device of 4 GB or less: one solving worker and no focus pool, and the map's lean
 * ways (T-2794: its pixel ratio capped, the outlines kept compact) */
export function smallDevice(): boolean {
  const gb = deviceGB();
  return mobileDevice() || (gb !== undefined && gb <= 4);
}

/** T-2802: a small device's WASM memories grow 8 MB at a time, not 32 (sim/src/heap.rs `set_heap_step`), so each
 * ends nearer what it holds; undefined elsewhere */
export const heapStep = (): number | undefined => (smallDevice() ? 8 << 20 : undefined);

/** T-2868: declared maximum WebAssembly memory (bytes) for a demand worker on a 32-bit browser, so SpiderMonkey
 * reserves contiguous address space once instead of moving the whole memory on each grow (notes/T-2867.md:
 * 1,008 MB with a maximum against 688 MB without). Aux holds far less (257 MB even on 162-zone Asia), so a
 * smaller cap leaves the largest contiguous range for the solving worker. Undefined on 64-bit. */
export const demandMaxMemory = (aux = false): number | undefined =>
  addressLimited() ? (aux ? 384 : 1024) * 2 ** 20 : undefined;

/** T-2794: the most a small device draws the map and overlays at (DECISIONS.md 2026-11-08, notes/T-2794.md) */
const SMALL_MAX_RATIO = 2;
/** The pixel ratio the map is capped to here, null where the device's own is used. */
export function cappedPixelRatio(): number | null {
  return smallDevice() ? Math.min(SMALL_MAX_RATIO, window.devicePixelRatio || 1) : null;
}
