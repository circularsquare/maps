// A file in the data folder (game/dataBase.ts) that the page and a worker both read, downloaded once per page: the page
// fetches it, and a worker given a port (`dataFilesFrom`) asks the page for it instead of fetching a copy of its own.
// Data files are served no-store, so a cache in each thread was still a download in each: a zone's boundary was fetched
// by the page (outlines, the demand pool's reach) and again by the clock worker (which zone a station pays into).
// A failed fetch is forgotten, so the next ask, from either thread, tries again.

import { dataUrl } from "./dataBase";
import { keepUnlessRejected, patientFetch } from "../workers/patientFetch";

const files = new Map<string, Promise<Blob>>();
/** a worker's way to the page's copy; null on the page (and in Node checks), which fetches */
let fromPage: ((name: string) => Promise<Blob>) | null = null;

/** The data file `name` (`dataUrl(name)`), fetched once per page whichever thread asks first. */
export function dataFile(name: string): Promise<Blob> {
  return keepUnlessRejected(files, name, () => (fromPage ? fromPage(name) : fetchFile(name)));
}

async function fetchFile(name: string): Promise<Blob> {
  const r = await patientFetch(dataUrl(name));
  if (!r.ok) throw new Error(`${r.status} ${r.url}`);
  return r.blob();
}

type Ask = { ask: number; name: string };
type Answer = { ask: number; blob: Blob } | { ask: number; error: string };

/** The page's side: answer the asks of the worker holding `port`'s other end. */
export function serveDataFiles(port: MessagePort) {
  port.onmessage = ({ data: { ask, name } }: MessageEvent<Ask>) => {
    dataFile(name).then(
      (blob) => port.postMessage({ ask, blob } satisfies Answer),
      (err) => port.postMessage({ ask, error: String(err instanceof Error ? err.message : err) } satisfies Answer),
    );
  };
}

/** A worker's side: its data files come from the page's copies, over `port`. */
export function dataFilesFrom(port: MessagePort) {
  let next = 0;
  const waiting = new Map<number, { ok: (b: Blob) => void; fail: (e: Error) => void }>();
  port.onmessage = ({ data }: MessageEvent<Answer>) => {
    const w = waiting.get(data.ask);
    if (!w) return;
    waiting.delete(data.ask);
    if ("blob" in data) w.ok(data.blob);
    else w.fail(new Error(data.error));
  };
  fromPage = (name) => new Promise((ok, fail) => {
    const ask = next++;
    waiting.set(ask, { ok, fail });
    port.postMessage({ ask, name } satisfies Ask);
  });
}
