// T-7937: a set of files that must all arrive before a start, fetched under one rule. They share one line, so a file waiting
// behind another is not silent while that one gets bytes; and a try that got further than any before it starts the count
// of tries again, so a slow or breaking line gets there in the end while a dead one gives up. The bytes are read and
// dropped: the point is the browser's cache.

import { patientFetch, STALL_MS, type SharedLine } from "./patientFetch";

/** the waits after a file's first and second try; its third in a row that got no further is the last */
const WAITS_MS = [1_000, 4_000];
/** How much more than the best try counts as further, bytes as read (unpacked: Content-Length is the packed size or
 * missing). A line that cuts every try a little later would otherwise go round without end. */
export const FURTHER_BYTES = 256 * 1024;

/** `gone`: the server has no such file, so this tab is older than the published game */
export class FileFailed extends Error {
  constructor(why: string, readonly gone: boolean) { super(why); }
}

/** `tookMs`: how long the try that brought it in took; null until it is in */
interface WholeFile { url: string; best: number; tries: number; failedOnce: boolean; whole: Promise<void> | null; tookMs: number | null }

export class WholeFiles<Name extends string> {
  private files = new Map<Name, WholeFile>();
  private line: SharedLine;
  /** `heard`: called at every sign of life (headers, bytes) of any of the files */
  constructor(urls: Record<Name, string>, heard: () => void) {
    for (const name in urls) this.files.set(name, { url: urls[name], best: 0, tries: 0, failedOnce: false, whole: null, tookMs: null });
    const line = (this.line = { heardAt: -Infinity, heard() { line.heardAt = performance.now(); heard(); } });
  }

  /** whether any file needed more than one try */
  get triedAgain() { return [...this.files.values()].some((f) => f.failedOnce); }

  /** null once all of `names` are in, or the first of them given up, at once. Asking counts the tries from here, and
   * starts a file given up earlier again. */
  ask(names: Name[]): Promise<FileFailed | null> {
    return Promise.all(names.map((name) => {
      const f = this.files.get(name)!;
      f.tries = 0;
      if (!f.whole) f.best = 0;
      return (f.whole ??= this.fetchWhole(name, f).catch((err) => { f.whole = null; throw err; }));
    })).then(() => null, (err: FileFailed) => err);
  }

  /** `ask` for files a worker could not start from: one already in is fetched anew, past the browser's cache, and one on
   * its way is waited for, so workers that failed together share its download. */
  again(names: Name[]): Promise<FileFailed | null> {
    for (const name of names) {
      const f = this.files.get(name)!;
      f.failedOnce = true;
      if (f.tookMs !== null) f.whole = f.tookMs = null;
    }
    return this.ask(names);
  }

  /** ms; 0 until the file is in */
  tookMs(name: Name): number { return this.files.get(name)!.tookMs ?? 0; }

  private async fetchWhole(name: Name, f: WholeFile): Promise<void> {
    for (;;) {
      const from = performance.now();
      let got = 0, gone = false;
      try {
        // (a broken answer the browser kept would come back at every try)
        const r = await patientFetch(f.url, f.failedOnce ? { cache: "reload" } : {}, STALL_MS, this.line);
        gone = r.status === 404;
        if (!r.ok || !r.body) {
          void r.body?.cancel(); // (an unread body keeps its silence timer)
          throw new Error(`HTTP ${r.status}`); // i18n-ignore: diagnostics
        }
        const reader = r.body.getReader();
        for (;;) {
          const { done, value } = await reader.read();
          if (done) { f.tookMs = performance.now() - from; return; }
          got += value.byteLength;
        }
      } catch (err) {
        f.failedOnce = true;
        f.tries = got >= f.best + FURTHER_BYTES ? 1 : f.tries + 1;
        f.best = Math.max(f.best, got);
        if (f.tries > WAITS_MS.length) throw new FileFailed(`${name}: ${err instanceof Error ? err.message : err}`, gone); // i18n-ignore: diagnostics
        await new Promise((res) => setTimeout(res, WAITS_MS[f.tries - 1]));
      }
    }
  }
}
