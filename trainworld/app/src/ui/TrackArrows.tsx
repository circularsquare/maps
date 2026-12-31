// T-6080: stacked track-direction arrows shared by the selection bar's TrackPicture and the track tool's WayPicker.
// Red points right (east/north in TrackPicture, forward in WayPicker), blue left, grey both ways.

import type { ComponentChildren } from "preact";
import { createPortal } from "preact/compat";
import { useLayoutEffect, useRef, useState } from "preact/hooks";
import { directionActs, directionGesture, directionHint, type DirAct } from "../game/blueprintPick";
import { t } from "../i18n";
import { Icon } from "../map/icons";
import { touchInput } from "../map/touch";

export const ARROW_W = 36, ARROW_STEP = 8, ARROW_PAD = 4;
/** T-4848: an arrowhead's length and half its height, px, on a bold stroke and a thin one: under half ARROW_STEP, so
 * the heads of tracks side by side stay apart. */
const HEAD = { on: [5, 3], off: [4.5, 2.5] } as const;

export interface TrackArrowRow {
  key: string;
  /** 1 right (red), -1 left (blue), 0 both ways (grey) */
  dir: -1 | 0 | 1;
  /** bold stroke and larger arrowhead (picked track in TrackPicture) */
  bold?: boolean;
  /** row opacity (defaults to bold ? 1 : 0.55) */
  opacity?: number;
  label: string;
  oneWay: boolean;
  canAuto: boolean;
  /** high-speed track: a white middle, as on the map */
  fast?: boolean;
  pressed?: boolean;
  act: (a: DirAct) => void;
  pick?: () => void;
}

const colour = (h: -1 | 0 | 1) => (h === 0 ? "var(--none-grey)" : h > 0 ? "var(--dl-high)" : "var(--dl-low)");

type Rows = { rows: readonly TrackArrowRow[] };

export function directionMouse(r: TrackArrowRow, click = r.pick) {
  const gesture = (right: boolean, e: MouseEvent) => {
    const a = directionGesture(right, e);
    if (!a) return right ? undefined : click?.();
    if (a !== "auto" || r.canAuto) r.act(a);
  };
  return {
    role: "button" as const,
    "data-tip": [r.label, ...directionActs(r.oneWay, r.canAuto).map((a) => directionHint(a, r.oneWay))].join("\n"),
    onClick: (e: MouseEvent) => gesture(false, e),
    onContextMenu: (e: MouseEvent) => { e.preventDefault(); gesture(true, e); },
  };
}

function Arrows({ rows, mouse = false }: Rows & { mouse?: boolean }) {
  const h = ARROW_PAD * 2 + ARROW_STEP * Math.max(0, rows.length - 1);
  return (
    <svg class="track-arrows" width={ARROW_W} height={h} viewBox={`0 0 ${ARROW_W} ${h}`}>
      {rows.map((r, i) => {
        const y = ARROW_PAD + ARROW_STEP * i, c = colour(r.dir);
        const [len, half] = r.bold ? HEAD.on : HEAD.off;
        const op = r.opacity ?? (r.bold ? 1 : 0.55);
        // the stroke runs into the head, its round end inside it
        const head = (to: 1 | -1) => { const tip = to > 0 ? ARROW_W - 1 : 1, base = tip - to * len; return `M${tip} ${y}L${base} ${y - half}L${base} ${y + half}Z`; };
        return (
          <g key={r.key} class="tp-track" aria-label={r.label} aria-pressed={r.pressed} {...(mouse && directionMouse(r))}>
            <rect x={0} y={y - ARROW_STEP / 2} width={ARROW_W} height={ARROW_STEP} fill="transparent" stroke="none" />
            <g opacity={op}>
              <line x1={r.dir <= 0 ? 1 + len : 2} x2={r.dir >= 0 ? ARROW_W - 1 - len : ARROW_W - 2} y1={y} y2={y}
                stroke={c} stroke-width={r.bold ? 4 : 2} stroke-linecap="round" />
              {r.fast && <line x1={3 + len} x2={ARROW_W - 3 - len} y1={y} y2={y} stroke="#fff" stroke-width={r.bold ? 1.4 : 0.8} />}
              {r.dir >= 0 && <path d={head(1)} fill={c} stroke="none" />}
              {r.dir <= 0 && <path d={head(-1)} fill={c} stroke="none" />}
            </g>
          </g>
        );
      })}
    </svg>
  );
}

export function TrackArrows({ rows }: Rows) {
  return touchInput.value
    ? <DirectionToggle rows={rows} class="directions-toggle" label={t("toolBar.trackWays")}><Arrows rows={rows} /></DirectionToggle>
    : <Arrows rows={rows} mouse />;
}

export function DirectionToggle({ rows, class: cls, label, mouse, children }: Rows & {
  class: string; label: string; mouse?: TrackArrowRow; children: ComponentChildren;
}) {
  const [open, setOpen] = useState(false);
  const anchor = useRef<HTMLButtonElement>(null);
  const toggle = () => setOpen(!open);
  return <>
    <button class={cls} ref={anchor} aria-label={label} aria-expanded={open}
      {...(mouse && !touchInput.value ? directionMouse(mouse) : { onClick: toggle })}>{children}</button>
    {open && anchor.current && <DirectionsPop anchor={anchor.current}
      rows={mouse ? rows.map((r) => ({ ...r, bold: r === mouse })) : rows} close={() => setOpen(false)} />}
  </>;
}

function directionButton(act: DirAct, oneWay: boolean) {
  if (act === "turn") return { label: t("trackPicture.flip"), icon: <Icon.uturn /> };
  if (act === "auto") return { label: t("trackPicture.automatic"), icon: <Icon.auto /> };
  const label = oneWay ? t("trackPicture.twoWay") : t("trackPicture.oneWay");
  const icon = <svg viewBox="0 0 16 16">
    <path d="M2 8h12M10 4l4 4-4 4" />
    {oneWay && <path d="M6 4 2 8l4 4" />}
  </svg>;
  return { label, icon };
}

function DirectionsPop({ anchor, rows, close }: Rows & { anchor: HTMLElement; close: () => void }) {
  const box = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = box.current!;
    const panel = anchor.closest(".blueprint-bar, .tool-bar-pop, .tool-bar") ?? anchor;
    const place = () => {
      const gap = 6, margin = 8;
      const edge = panel.getBoundingClientRect();
      const above = edge.top - gap - margin, below = innerHeight - edge.bottom - gap - margin;
      el.style.maxHeight = Math.max(above, below) + "px";
      const { width, height } = el.getBoundingClientRect();
      const up = above >= below || above >= height;
      el.style.left = Math.max(margin, Math.min(anchor.getBoundingClientRect().left, innerWidth - width - margin)) + "px";
      el.style.top = (up ? edge.top - gap - height : edge.bottom + gap) + "px";
    };
    const away = (e: PointerEvent) => {
      if (!el.contains(e.target as Node) && !anchor.contains(e.target as Node)) close();
    };
    place();
    addEventListener("resize", place);
    document.addEventListener("pointerdown", away, true);
    return () => {
      removeEventListener("resize", place);
      document.removeEventListener("pointerdown", away, true);
    };
  }, [anchor]);
  // The selection bar and the phone's track bar clip what hangs out of them.
  return createPortal(<div class="directions-pop" ref={box}>
    {rows.map((r) => (
      <div key={r.key} role="group" aria-label={r.label}>
        {r.pick ? <button class="btn" aria-label={r.label} aria-pressed={r.pressed}
          onClick={() => { r.pick?.(); close(); }}><Arrows rows={[r]} /></button> : <Arrows rows={[r]} />}
        {directionActs(r.oneWay, r.canAuto).map((a) => {
          const { label, icon } = directionButton(a, r.oneWay);
          return <button key={a} class="btn" aria-label={label} data-tip={touchInput.value ? undefined : label}
            onClick={() => { r.act(a); close(); }}>{icon}</button>;
        })}
      </div>
    ))}
  </div>, document.body);
}
