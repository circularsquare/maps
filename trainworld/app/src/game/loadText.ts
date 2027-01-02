import { isNewerError, newerKey } from "../workers/saveFile";
import { t, type MessageKey } from "../i18n";
import { addressLimited, mobileDevice } from "../workers/deviceMemory";
// T-2545: what a load that fails says. A memory failure says so; any other or unknown one says it
// failed. T-2867: a memory failure's second sentence is what can help on this device: a phone is told
// about computers, a 32-bit browser about a 64-bit one, and a computer to close other tabs. Pure, so the
// clock worker can use it too.

const outOfMemoryKey = (): MessageKey =>
  mobileDevice() ? "loadText.outOfMemory" : addressLimited() ? "loadText.outOfMemory32" : "loadText.outOfMemoryDesktop";

/** The two sentences, read when needed so they follow the language. */
export const outOfMemoryText = () => t(outOfMemoryKey());

/** Text from a worker, or stored from one: it sends message keys (docs/localization.md "Workers"), worded here, one that
 * names a player with the name after a bar; anything else as it is. */
export function workerText(s: string): string;
export function workerText(s: string | undefined): string | undefined;
export function workerText(s: string | undefined): string | undefined {
  const key = s?.match(/^((?:clockWorker|issues|loadText)\.[A-Za-z0-9]+)(?:\|(.*))?$/s);
  return key ? t(key[1] as MessageKey, { name: key[2] }) : s;
}

/** Whether an error's text is a failed allocation: ours (`allocFailed`), V8's "could not
 * allocate" and "Array buffer allocation failed", and WebAssembly.Memory refusing to grow. A dead worker's
 * text always names its WASM size and a panic always aborts as `unreachable`, so those alone do not count (T-1891). */
export const isMemoryFailure = (why: string) => /out of memory|could not allocate|allocation failed|WebAssembly\.Memory|Array buffer allocation/i.test(why);

/** The sentence for a load that failed with `why`; T-3948: a save from a newer version says so (`SAVE_NEWER`). */
export const loadFailKey = (why: string): MessageKey => (isNewerError(why) ? newerKey() : isMemoryFailure(why) ? outOfMemoryKey() : "loadText.failed");
/** T-4744: a failure with a sentence of its own for the screen: a load the memory check stopped once its network was in,
 * a tab older than the published game */
const REFUSED = "refused: ";
export const refusedWhy = (text: string) => REFUSED + text;
export const loadFailText = (why: string) => (why.startsWith(REFUSED) ? why.slice(REFUSED.length) : t(loadFailKey(why)));
