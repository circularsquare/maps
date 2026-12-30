import { useLayoutEffect, useRef, useState } from "preact/hooks";
import type { LineInput } from "../game/types";
import { selection } from "../game/ui";
import { GroupPill } from "./GroupPill";
import { Chip } from "./widgets";

/** Width kept for the "+" after a row's last whole bullet, px. */
const PLUS_W = 10;
const fitters = new WeakMap<Element, () => void>();
let chipsObserver: ResizeObserver | null = null;
/** Calls `f` once a frame while any of `els` changes size: a row narrowing, or a bullet drawn wider once
 * its symbol is measured (plain text until then, game/bullet.ts `bulletTextSoon`), reshaped or renamed. */
function watchSize(els: Element[], f: () => void) {
  chipsObserver ??= new ResizeObserver((es) => { for (const g of new Set(es.map((e) => fitters.get(e.target)))) g?.(); });
  for (const el of els) { fitters.set(el, f); chipsObserver.observe(el); }
  return () => { for (const el of els) { chipsObserver?.unobserve(el); fitters.delete(el); } };
}

export type StationBullet =
  | { kind: "line"; line: LineInput }
  | { kind: "group"; g: number; ls: LineInput[]; here: LineInput[] };

/** The Stations tab leaves room for the name but keeps at least three bullets. In the
 * complex inspector the grid already reserved the name's share. Hidden bullets stay
 * in place so a resize or a newly measured symbol can change which ones fit. */
export function StationChips({ bullets, name }: { bullets: StationBullet[]; name?: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  const [fit, setFit] = useState<{ shown: number; width: number }>({ shown: bullets.length, width: -1 });
  const grid = name === undefined;
  const key = bullets.map((b) => (b.kind === "line" ? b.line.id : "g:" + b.g)).join(",");
  useLayoutEffect(() => {
    const el = ref.current, row = el?.parentElement;
    if (!el || !row) return;
    const bullets = () => el.querySelectorAll<HTMLElement>(":scope > :is(.chip, .group-pill)");
    const measure = () => {
      const chips = bullets();
      const n = chips.length;
      const rtl = getComputedStyle(el).direction === "rtl";
      const end = (i: number) => rtl ? el.clientWidth - chips[i].offsetLeft : chips[i].offsetLeft + chips[i].offsetWidth;
      const room = grid ? el.clientWidth : roomBesideName(row, el);
      const min = grid ? 0 : 3;
      let shown = n;
      if (shown > min && end(shown - 1) > room) {
        do { shown--; } while (shown > min && end(shown - 1) + 2 + PLUS_W > room);
      }
      const width = (shown ? end(shown - 1) : 0) + (shown < n ? (shown ? 2 : 0) + PLUS_W : 0);
      setFit((f) => (f.shown === shown && f.width === width ? f : { shown, width }));
    };
    measure();
    return watchSize([grid ? el : row, ...bullets()], measure);
  }, [key, name, grid]);
  const shown = Math.min(fit.shown, bullets.length);
  return (
    <span class="chips" ref={ref} style={{ width: !grid && fit.width >= 0 ? `${fit.width}px` : undefined }}>
      {bullets.map((b, i) => b.kind === "line"
        ? <Chip key={b.line.id} line={b.line} size="sm" gone={i >= shown} />
        : <GroupPill key={"g:" + b.g} ls={b.ls} g={b.g} gone={i >= shown} tip={b.here.map((l) => l.name).join("\n")}
            onClick={(e) => { e.stopPropagation(); selection.value = { kind: "group", group: b.g }; }} />)}
      {shown < bullets.length && <span class="chips-more" style={{ insetInlineStart: `${fit.width - PLUS_W}px` }}
        data-tip={[...new Set(bullets.slice(shown).flatMap((b) => (b.kind === "line" ? [b.line.name] : b.here.map((l) => l.name))))].join("\n")}>+</span>}
    </span>
  );
}

function roomBesideName(row: HTMLElement, el: HTMLElement) {
  const cs = getComputedStyle(row);
  const gap = parseFloat(cs.columnGap) || 0;
  let room = row.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight) - gap * (row.children.length - 1);
  let nameW = 0;
  for (const c of row.children) {
    if (c === el) continue;
    if (c.classList.contains("grow")) nameW = (c.firstElementChild as HTMLElement | null)?.offsetWidth ?? 0;
    else room -= (c as HTMLElement).offsetWidth;
  }
  return room - nameW;
}
