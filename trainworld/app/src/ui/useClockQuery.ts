// Asking the clock worker an inspector question and keeping the last answer in a panel.

import { untracked } from "@preact/signals";
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { language } from "../i18n";
import { POLL_LOST_MS, queryClock } from "../workers/clockClient";

export type ClockQuery = Parameters<typeof queryClock>[0];

const UNASKED = {};
/** `queryClock`'s `fresh` for a panel's asks: the returned check, called as a read is sent, is true for the first ask
 * since mounting and the first after `target` changes. Marked when sent, not when answered, so asks again before
 * the first answer (the clock or the riders moving while trips calculate) wait their turn instead of each going at
 * once (T-5631). */
export function useFirstAsk(): (target?: unknown) => boolean {
  const last = useRef<unknown>(UNASKED);
  return (target) => {
    const first = last.current !== target;
    last.current = target;
    return first;
  };
}

/** The worker's answer to `req`, parsed, asked again when `deps` change; null until it comes (and
 * with a null `req`). A newer ask drops an older answer still on its way, and one unanswered for `POLL_LOST_MS` is
 * asked again. The last answer stays while the next is awaited, unless `reset`: then only the answer to these `deps`
 * is given, and null in between. */
export function useClockQuery<T>(req: ClockQuery | null, deps: unknown[], parse: (d: Float64Array) => T, reset = false): T | null {
  const [got, set] = useState<{ deps: unknown[]; data: Float64Array; parse: (d: Float64Array) => T } | null>(null);
  useClockRead(req, deps, (data) => set({ deps, data, parse }));
  // `parse` may word text, so a kept answer is parsed again in a new language. Untracked: only a new answer or
  // language reparses, so the signals `parse` reads have nothing to redraw
  const value = useMemo(() => got && untracked(() => got.parse(got.data)), [got, language.value]);
  return got && req && (!reset || deps.every((d, i) => d === got.deps[i])) ? value : null;
}

export function useClockRead(req: ClockQuery | null, deps: unknown[], take?: (data: Float64Array) => void) {
  const first = useFirstAsk();
  useEffect(() => {
    if (!req) return;
    let on = true, timer: ReturnType<typeof setTimeout>;
    const send = () => {
      timer = setTimeout(send, POLL_LOST_MS);
      void queryClock(req, false, () => on, first()).then((d) => {
        if (!on || !d) return;
        clearTimeout(timer);
        take?.(d);
      });
    };
    send();
    return () => { on = false; clearTimeout(timer); };
  }, deps);
}

/** The latest answer of `ask`, asked again when `deps` change; null until one comes. A null answer
 * (a worker busy with something newer) keeps the last one, and `ask` null asks nothing. `live` turns false once the
 * answer is no longer wanted (`deps` changed, the panel gone): an ask of several questions checks it before each, as
 * every question sent waits in the clock worker's one queue ahead of edits, previews and save switches (T-4541). */
export function useLatestAnswer<T>(ask: ((live: () => boolean) => Promise<T | null>) | null, deps: unknown[]): T | null {
  const [value, set] = useState<T | null>(null);
  useEffect(() => {
    if (!ask) return;
    let on = true;
    void ask(() => on).then((r) => { if (on && r) set(r); });
    return () => { on = false; };
  }, deps);
  return value;
}
