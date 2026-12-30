import { collectParts, framePart, takeParts } from "./freezeTrace";

type Steady = { hide: number; back: number; jump: number };
type LongFrame = PerformanceEntry & {
  blockingDuration: number;
  styleAndLayoutStart: number;
  scripts: {
    duration: number; invoker: string; invokerType: string; sourceURL: string;
    sourceFunctionName: string; sourceCharPosition: number; forcedStyleAndLayoutDuration: number;
  }[];
};

export class FrameMinute {
  private gaps: number[] = [];
  private start = 0;
  /** the last frame seen; undefined before the first */
  last: number | undefined;

  tick(now: number) {
    if (this.last === undefined) this.start = now;
    else this.gaps.push(now - this.last);
    this.last = now;
    return now - this.start >= 60_000 ? this.finish(now) : undefined;
  }

  finish(next?: number) {
    const gaps = this.gaps;
    const elapsed = (this.last ?? this.start) - this.start;
    this.last = next;
    this.start = next ?? 0;
    this.gaps = [];
    if (!gaps.length) return;
    gaps.sort((a, b) => a - b);
    const n = gaps.length, mid = n >> 1;
    let i = 0;
    const count = (ms: number) => {
      while (i < n && gaps[i] <= ms) i++;
      return n - i;
    };
    return { elapsed, frames: n, over25: count(25), over33: count(33), over50: count(50), over100: count(100),
      worst: gaps[n - 1], median: (gaps[mid] + gaps[(n - 1) >> 1]) / 2 };
  }
}

export function scriptFile(url: string) {
  if (!url || /^(?:blob|data):/.test(url)) return "";
  const name = url.split(/[?#]/, 1)[0].split("/").pop();
  return name && /^[\w.-]+\.m?js$/.test(name) ? "assets/" + name : "";
}

function slowFrame(e: LongFrame) {
  const scripts = [...e.scripts].sort((a, b) => b.duration - a.duration);
  const render = e.styleAndLayoutStart ? e.startTime + e.duration - e.styleAndLayoutStart : 0;
  return {
    t: performance.timeOrigin + e.startTime, duration: e.duration, blocking: e.blockingDuration,
    scriptMs: scripts.reduce((sum, s) => sum + s.duration, 0),
    layoutMs: render + scripts.reduce((sum, s) => sum + (s.forcedStyleAndLayoutDuration ?? 0), 0),
    scripts: scripts.slice(0, 5).map((s) => ({
      duration: s.duration, invoker: /^(?:https?:|blob:|data:|file:|\/)/.test(s.invoker)
        ? scriptFile(s.invoker) : s.invoker, invokerType: s.invokerType,
      file: scriptFile(s.sourceURL), fn: s.sourceFunctionName, position: s.sourceCharPosition,
    })),
  };
}

/** `drawing` is read only for a gap over the limit: what the last draw sent */
export function startFrameTrace<F extends (...args: never[]) => unknown>(
  trace: (event: string, detail: unknown) => void, steady: Steady, context: () => object,
  drawing: () => object, map: { fire: F }) {
  const fire = map.fire;
  map.fire = new Proxy(fire, {
    apply(target, self, args) {
      const ev = args[0], type = typeof ev === "string" ? ev : ev?.type;
      const run = () => Reflect.apply(target, self, args);
      return type === "move" || type === "zoom" || type === "moveend" || type === "mousemove"
        ? framePart("map-on-" + type, run) : run();
    },
  });
  const minute = new FrameMinute();
  let before = { ...steady };
  function post(summary: ReturnType<FrameMinute["finish"]>) {
    if (summary) trace("frame-minute", { ...summary, ...context(), t: Date.now(),
      hide: steady.hide - before.hide, back: steady.back - before.back, jump: steady.jump - before.jump });
    before = { ...steady };
  }
  let id: number;
  let observer: PerformanceObserver | undefined;
  function sample(now: number) {
    const last = minute.last;
    const timing = takeParts(now);
    if (last !== undefined && now - last > 50)
      trace("frame-gap", { gap: now - last, t: performance.timeOrigin + now, ...context(), ...drawing(), ...timing });
    const summary = minute.tick(now);
    if (summary) post(summary);
    id = requestAnimationFrame(sample);
  }
  function focus() {
    trace("page-focus", { t: Date.now(), focus: document.hasFocus(), visible: !document.hidden });
  }
  function visibility() {
    focus();
    collectParts(!document.hidden);
    if (document.hidden) {
      cancelAnimationFrame(id);
      post(minute.finish());
    } else {
      before = { ...steady };
      id = requestAnimationFrame(sample);
    }
  }
  window.addEventListener("blur", focus);
  window.addEventListener("focus", focus);
  document.addEventListener("visibilitychange", visibility);
  visibility();
  function record(entries: PerformanceEntry[]) {
    for (const e of entries) if (e.duration >= 50) {
      trace("frame-slow", { ...slowFrame(e as LongFrame), ...context() });
    }
  }
  if (typeof PerformanceObserver !== "undefined" && PerformanceObserver.supportedEntryTypes?.includes("long-animation-frame")) {
    observer = new PerformanceObserver((list) => record(list.getEntries()));
    observer.observe({ type: "long-animation-frame", buffered: true });
  }
  return () => {
    map.fire = fire;
    collectParts(false);
    window.removeEventListener("blur", focus);
    window.removeEventListener("focus", focus);
    document.removeEventListener("visibilitychange", visibility);
    cancelAnimationFrame(id);
    if (observer) {
      record(observer.takeRecords());
      observer.disconnect();
    }
    post(minute.finish());
  };
}
