// Small shared pieces: line chip, stepper, segmented buttons, checkbox; the icons are map/icons.tsx's.

import type { ComponentChildren, JSX } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { levelLabel } from "../game/format";
import { iconInk, inkOn, levelColour, MODE_ICON_COLOURS } from "../game/palette";
import { MODES, modeShown, TRACK_BUTTONS } from "../game/modes";
import { IDLE_TIP, isIdleLine } from "../game/lineRunning";
import { Icon } from "../map/icons";
import { BULLET_WRAP_W, chipClass, bulletDraw, bulletEpoch, bulletText, bulletTextSoon, type BulletDraw, type BulletSize } from "../game/bullet";
import { shapeOf } from "../game/lineShapeState";
import { LINE_SHAPES, type LineShape, type PickShape } from "../game/lineShape";
import { fifths, LEVEL_CAP, LEVEL_MAX, type Level, type LineInput } from "../game/types";
import { display, pickLevels, selection, uiScale, type ListSort } from "../game/ui";
import { playBuild } from "../map/buildSound";
import { knock } from "../game/world";
import { transitName, transitParts, type TransitMode, type TransitShares } from "../game/transitModes";
import type { Signal } from "@preact/signals";
import { t, tNumber, type MessageKey } from "../i18n";
import { tipKeys } from "./tip";
import { mobileDevice } from "../workers/deviceMemory";
import { composing, LEVEL_DOWN_KEY, LEVEL_UP_KEY } from "../game/keys";

export { Icon };

/** An edit-backed control leaves feedback to the accepted edit. */
export function tickIf(changed = true, quiet = false) {
  if (changed && !quiet) playBuild("tick");
}

/** A line's bullet (T-521). Everywhere it is drawn a hover names the line and a click selects it,
 * except `plain` (the selected line's own panel, a search row that is the line). `pick` replaces
 * the selecting. `gone`: hidden but keeping its space (a station row's bullets past its "+", T-530). */
/** `rim`: a thin rim in the page's colour around the bullet, so bullets drawn over each other read as many (T-3817). */

export function Chip({ line, size = "", plain, pick, gone, tip, rim }: { line: LineInput; size?: BulletSize; plain?: boolean; pick?: (l: LineInput) => void; gone?: boolean; tip?: string; rim?: boolean }) {
  const click = plain ? undefined : (e: MouseEvent) => {
    e.stopPropagation();
    const was = selection.peek();
    if (pick) pick(line);
    else selection.value = { kind: "line", line: line.id };
    const now = selection.peek();
    tickIf(now?.kind === "line" && (was?.kind !== "line" || was.line !== now.line));
  };
  void bulletEpoch.value;
  const zoom = useCssZoom();
  const shape = shapeOf(line.id);
  const b0 = bulletTextSoon(line.letter, size, zoom.value), b = b0 && bulletDraw(b0, shape);
  const wrap = !!b && b.w > BULLET_WRAP_W[size];
  const idle = isIdleLine(line.id);
  return (
    <span ref={zoom.ref} class={"chip " + size + (plain ? "" : " link") + chipClass(shape, wrap) + (idle ? " idle" : "") + (rim ? " rimmed" : "")} style={{ "--c": line.colour, "--ct": inkOn(line.colour), "--chip-max": wrap ? BULLET_WRAP_W[size] + "px" : undefined, visibility: gone ? "hidden" : undefined }}
      data-tip={plain ? undefined : (tip ?? line.name) + (idle ? "\n" + IDLE_TIP : "")} onClick={click}>
      {b && !wrap ? (
        <svg style={{ width: b.w + "px", height: b.h + "px" }}>
          {rim && <BulletRim b={b} />}
          <BulletOutline b={b} />
          <text x={b.x} y={b.y}>{line.letter}</text>
        </svg>
      ) : <span>{line.letter}</span>}
    </span>
  );
}

/** T-3319: a shape alone, sized as a 12 px bullet of it would be. */
export function ShapeIcon({ shape }: { shape: LineShape }) {
  void bulletEpoch.value;
  const b = bulletDraw({ w: 12, h: 12, x: 0, y: 0, top: 0, iw: 0, ih: 0, stem: bulletText("I", "")?.stem ?? 2 }, shape);
  return <svg class="shape-icon" style={{ width: b.w + "px", height: b.h + "px" }} aria-hidden="true"><BulletOutline b={b} /></svg>;
}

export function BoardingsHeader({ compact = false }: { compact?: boolean }) {
  return <span class={compact ? "val" : "right muted small"} data-tip={t("stationsTab.ridersWhat", { mode: "total", when: "" })}>
    {compact ? t("stationInspector.today") : t("cityDetails.boardingsToday")}
  </span>;
}

const SHAPE_NAME: Record<PickShape, MessageKey> = { circle: "widgets.circle", square: "widgets.square", diamond: "widgets.diamond", outline: "widgets.outline" };

/** T-3319: a row of the bullet shapes to pick from, drawn in `colour` (the text's when absent); `tips` for a hover on some. */
export function ShapePicker({ value, onChange, colour, tips, quiet }: { quiet?: boolean; value: LineShape; onChange: (s: PickShape) => void; colour?: string; tips?: (s: PickShape) => string | undefined }) {
  return (
    <div class="group shapes" role="radiogroup" style={colour ? { "--c": colour } : undefined}>
      {LINE_SHAPES.map((s) => (
        <button class={"btn" + (s === value ? " on" : "")} role="radio" aria-checked={s === value} aria-label={t(SHAPE_NAME[s])} data-tip={tips?.(s)} onClick={() => { if (s !== value) { onChange(s); tickIf(true, quiet); } }}>
          <ShapeIcon shape={s} />
        </button>
      ))}
    </div>
  );
}

/** T-3319: a bullet's outline in its shape (game/bullet.ts `bulletDraw`). */
const BulletOutline = ({ b }: { b: BulletDraw }) =>
  b.path ? <path d={b.path.d} stroke-width={b.path.stroke} /> : b.rect!.ring !== undefined ? <rect class="ring" x={b.rect!.x} y={b.rect!.y} width={b.rect!.w} height={b.rect!.h} rx={b.rect!.r} stroke-width={b.rect!.ring} />
  : <rect y={b.rect!.y} width={b.rect!.w} height={b.rect!.h} rx={b.rect!.r} />;

/** T-3817: the same outline a pixel wider all round, filled and stroked in the page's colour, under the bullet. */
const BulletRim = ({ b }: { b: BulletDraw }) =>
  b.path ? <path class="bullet-rim" d={b.path.d} stroke-width={b.path.stroke + 2} /> : b.rect!.ring !== undefined ? <rect class="bullet-rim" x={b.rect!.x} y={b.rect!.y} width={b.rect!.w} height={b.rect!.h} rx={b.rect!.r} stroke-width={b.rect!.ring + 2} />
  : <rect class="bullet-rim" y={b.rect!.y} width={b.rect!.w} height={b.rect!.h} rx={b.rect!.r} stroke-width={2} />;

/** The CSS zoom an element is drawn at (the panels are zoomed by the UI scale, T-247): the UI scale
 * until it is in the page, then what the browser reports, so a bullet's baseline lands on a whole
 * device pixel (game/bullet.ts). */
function useCssZoom() {
  const ref = useRef<HTMLSpanElement>(null);
  const guess = uiScale.value;
  const [seen, setSeen] = useState<number | null>(null);
  const value = seen ?? guess;
  // T-1021: read after the paint, when the page's style is worked out already: in a layout effect the
  // first chip's read worked out the whole new list's style in the same task (174 ms on Japan's Lines tab)
  useEffect(() => {
    const z = (ref.current as (HTMLElement & { currentCSSZoom?: number }) | null)?.currentCSSZoom;
    if (typeof z === "number" && z > 0 && Math.abs(z - value) > 1e-6) setSeen(z);
  });
  return { ref, value };
}

/** Shake a control once more, from the start if it is shaking already (style.css `.shake`; the
 * control clears the class on `animationend`). */
export function shakeEl(el: HTMLElement | null) {
  if (!el) return;
  el.classList.remove("shake");
  void el.offsetWidth;
  el.classList.add("shake");
}

/** `jump`: Shift-click steps by 5 and Ctrl-click by 20 (T-516), the buttons' hover says so, with
 * `jumpUnit` after the numbers ("min", the headway's, T-1888).
 * `type` (T-626): a click on the value opens a box for typing it; Enter or leaving the box applies
 * `set` with the number typed (anything else is dropped), Escape cancels; `set` returning false is a
 * refusal, shaken and knocked like a step's (T-3152). `text` is what the box
 * starts with, `tip` the value's hover. `onStep` returns false for a step refused (T-1844): the
 * stepper shakes and the refusal knock plays; a promise of false is an edit the worker refused.
 * `sizes`: the values it steps through, the box then as wide as the widest of them. */
export function Stepper(p: { quiet?: boolean; value: ComponentChildren; sizes?: readonly string[]; onStep: (d: number) => boolean | void | Promise<boolean>; wide?: boolean; label: string; jump?: boolean; jumpUnit?: string; jumpDiv?: number; type?: { text: string; set: (v: number) => void | boolean | Promise<boolean>; parse?: (s: string) => number | null; tip?: string }; tipDown?: string; tipUp?: string; tipValue?: string; count?: boolean; steps?: { by: [number, number, number]; tip: string }; disabled?: boolean }) {
  // T-3742: `steps`: a click's step, with Shift and with Ctrl, and the hover's line saying so
  const by = (e: MouseEvent) => (p.steps ? p.steps.by[e.ctrlKey ? 2 : e.shiftKey ? 1 : 0] : p.jump ? (e.ctrlKey ? 20 : e.shiftKey ? 5 : 1) : 1);
  const d = p.jumpDiv ?? 1;
  const jump = mobileDevice() ? undefined : p.steps ? p.steps.tip : p.jump ? (p.jumpUnit ? t("widgets.jumpUnit", { shift: tNumber(5 / d), ctrl: tNumber(20 / d), unit: p.jumpUnit }) : t("widgets.jump")) : undefined;
  const tip = (own?: string) => (own && jump ? own + "\n" + jump : own ?? jump);
  const box = useRef<HTMLSpanElement>(null);
  // T-1844: a step that returns false was refused (a limit, or no money): the stepper shakes and the
  // refusal knock plays, as for a refused edit
  const shake = () => shakeEl(box.current);
  // false: refused here for a limit, so the knock plays too. A promise of false: an edit the worker
  // refused, whose notice has played the knock already.
  const step = (d: number) => {
    const r = p.onStep(d);
    if (r === false) { knock(); shake(); }
    else if (r instanceof Promise) void r.then((ok) => { if (ok === false) shake(); else tickIf(true, p.quiet); });
    else tickIf(true, p.quiet);
  };
  const value = p.sizes ? <span class="v-fit" data-sizes={p.sizes.join("\n")}>{p.value}</span> : p.value;
  return (
    <span ref={box} class={"stepper" + (p.wide ? " wide" : "") + (p.disabled ? " dim" : "")} onAnimationEnd={() => box.current?.classList.remove("shake")}>
      <button class="btn" aria-label={t(p.count ? "widgets.fewer" : "widgets.less", { label: p.label })} data-tip={tip(p.tipDown)} disabled={p.disabled} onClick={(e) => step(-by(e))}>
        <Icon.minus />
      </button>
      {p.type ? <TypedValue label={p.label} type={{ ...p.type, set: (v) => {
        const r = p.type!.set(v);
        if (r === false) { knock(); shake(); }
        else if (r instanceof Promise) void r.then((ok) => { if (ok === false) shake(); });
      } }}>{value}</TypedValue> : <span class="v" data-tip={p.tipValue}>{value}</span>}
      <button class="btn" aria-label={t("widgets.more", { label: p.label })} data-tip={tip(p.tipUp)} disabled={p.disabled} onClick={(e) => step(by(e))}>
        <Icon.plus />
      </button>
    </span>
  );
}

/** A stepper's value that opens a box on a click (T-626); also alone, a typed value with no steps. */
export function TypedValue(p: { label: string; type: { text: string; set: (v: number) => void | boolean | Promise<boolean>; parse?: (s: string) => number | null; tip?: string }; children: ComponentChildren }) {
  const [draft, setDraft] = useState<string | null>(null);
  const done = useRef(false);
  const fresh = useRef(false);
  // focused as the box appears, so what is typed next goes into it
  const open = (el: HTMLInputElement | null) => {
    if (!el || !fresh.current) return;
    fresh.current = false;
    el.focus();
    el.select();
  };
  const commit = () => {
    if (done.current) return;
    done.current = true;
    const v = p.type.parse ? p.type.parse(draft ?? "") : parseFloat((draft ?? "").replace(/[^0-9.\-]/g, ""));
    setDraft(null);
    if (v !== null && Number.isFinite(v)) p.type.set(v);
  };
  if (draft === null) {
    return <button class="v typed" data-tip={p.type.tip} aria-label={t("widgets.type", { label: p.label })} onClick={() => { done.current = false; fresh.current = true; setDraft(p.type.text); }}>{p.children}</button>;
  }
  return (
    <input class="v typing" ref={open} value={draft} inputMode={p.type.parse ? "text" : "decimal"} aria-label={p.label}
      onInput={(e) => setDraft(e.currentTarget.value)} onBlur={commit}
      onKeyDown={(e) => {
        if (composing(e)) return;
        if (e.key === "Enter") { e.stopPropagation(); commit(); }
        if (e.key === "Escape") { e.stopPropagation(); e.preventDefault(); done.current = true; setDraft(null); }
      }} />
  );
}

/** Buttons sharing borders, one of them on. `tips`: a hover for the options that have one;
 * `hint`: lightly highlight an unselected option (e.g. active day/period when Current is selected);
 * `labels`: screen-reader label for icon-only options. */
export function Segmented<T>(p: {
  quiet?: boolean;
  options: [T, ComponentChildren][];
  value: T;
  onChange: (v: T) => void;
  tips?: (v: T) => string | undefined;
  disabled?: (v: T) => boolean;
  hint?: (v: T) => boolean;
  labels?: (v: T) => string | undefined;
}) {
  return (
    <div class="group">
      {p.options.map(([v, label]) => (
        <button
          class={"btn" + (v === p.value ? " on" : p.hint?.(v) ? " hint" : "")}
          aria-label={p.labels?.(v)}
          data-tip={p.tips?.(v)}
          disabled={p.disabled?.(v)}
          onClick={() => { if (v !== p.value) { p.onChange(v); tickIf(true, p.quiet); } }}
        >
          {label}
        </button>
      ))}
    </div>
  );
}

/** With no `children` the box stands alone: give it a `label` for screen readers (and a `tip` if it needs one). */
export function Check(p: { quiet?: boolean; checked: boolean; onChange: (v: boolean) => void; children?: ComponentChildren; label?: string; tip?: string }) {
  return (
    <label class="check" data-tip={p.tip}>
      <input type="checkbox" checked={p.checked} aria-label={p.label} onChange={(e) => {
        const v = e.currentTarget.checked;
        p.onChange(v);
        tickIf(v !== p.checked, p.quiet);
      }} />
      {p.children}
    </label>
  );
}

/** T-310: a list's column headers. A click sorts by the column (numbers biggest first), a second
 * click reverses it, and the sorted column carries a small arrow. A column with a `cls` is a
 * right-aligned number column of that width; the arrow sits before its label so the label stays
 * over the figures. */
/** `hand` (T-1813): the list is in the player's own order, so no column is on; a click sorts again
 * and calls it to drop the order. */
/** `beside` (T-3798): a header with no column under it, set right after the first one's label. */
export function SortHead<K extends string>({ sort, cols, hand }: { sort: Signal<ListSort<K>>; cols: { key: K; label: string; tip: string; first: 1 | -1; cls?: string; left?: boolean; beside?: boolean }[]; hand?: () => void }) {
  const s = sort.value;
  const btn = (c: (typeof cols)[number]) => {
    const on = !hand && s.key === c.key;
    const arrow = <i class={"sort-arrow" + (on ? (s.dir > 0 ? " up" : " down") : "")} />;
    return (
      <button key={c.key} class={"sort-btn" + (c.beside ? (c.cls ? " " + c.cls : "") : c.cls ? " val " + c.cls : " grow") + (on ? " on" : "")} data-tip={c.tip}
        onClick={() => { hand?.(); playBuild("tick"); sort.value = on ? { key: c.key, dir: s.dir === 1 ? -1 : 1 } : { key: c.key, dir: c.first }; }}>
        {c.cls && !c.left && !c.beside && arrow}{c.label}{(!c.cls || c.left || c.beside) && arrow}
      </button>
    );
  };
  const beside = cols.filter((c) => c.beside);
  if (!beside.length) return <div class="sort-head">{cols.map(btn)}</div>;
  return (
    <div class="sort-head">
      <span class="sort-lead">{btn(cols[0])}{beside.map(btn)}</span>
      {cols.slice(1).filter((c) => !c.beside).map(btn)}
    </div>
  );
}

/** T-748: one alert in a plain list (`<ul class="alerts">`): a red exclamation point, the text, and
 * under it any detail lines. */
export function Alert({ tip, children, inline }: { tip?: string; children: ComponentChildren; inline?: false } | { tip: string; children: string; inline: true }) {
  if (inline) {
    return <span class="alert-mark inline" role="img" aria-label={children} data-tip={children + "\n" + tip}><Icon.alert /></span>;
  }
  return (
    <li class="alert bad">
      <span class="alert-mark"><Icon.alert /></span>
      <div class="alert-body" data-tip={tip}>{children}</div>
    </li>
  );
}

export function Row(p: { label: ComponentChildren; children?: ComponentChildren; bold?: boolean }) {
  return (
    <li class={p.bold ? "b" : ""}>
      <span class="grow">{p.label}</span>
      {p.children !== undefined && <span class="val">{p.children}</span>}
    </li>
  );
}

/** T-1134: the buttons of an inspector, in a row right under its header, never after a list of any length. */
export function Actions({ children }: { children: ComponentChildren }) {
  return <div class="inspector-actions">{children}</div>;
}

/** A bar of coloured segments: `share` is a segment's part of the bar (0 to 1), `cls` its class or `colour` its fill, `tip`
 * its own hover (none where the whole bar has one). `kind` is the bar's look: the trip panels', the split bars' or the vehicles'. */
export function SegBar({ parts, kind, label }: { parts: { share: number; cls?: string; colour?: string; tip?: string }[]; kind: "trip-bar" | "split-bar" | "fleet-bar"; label: string }) {
  return (
    <div class={"bar " + kind} role="img" aria-label={label}>
      {parts.map((p) => p.share > 0 && (
        <i class={"seg" + (p.cls ? " " + p.cls : "")} style={{ width: 100 * p.share + "%", ...(p.colour && { background: p.colour }) }} data-tip={p.tip} />
      ))}
    </div>
  );
}

/** T-3695: a mode split bar's transit part, `train` % wide: one segment, or with `shares` one per type of line. */
export function TransitSegs({ train, shares }: { train: number; shares: TransitShares | null }) {
  if (!shares) return <i class="seg seg-train" style={{ width: train + "%" }} />;
  return <>{transitParts(train, shares).map((p) => <i key={p.mode} class="seg" style={{ width: p.n + "%", background: p.colour }} />)}</>;
}

/** The elevation buttons in the level colours, `value` on; `tip` words each hover; `levels`, only those (the
 * levels Settings offers, T-3691); none under `lowest`. T-4711: with Settings' Any level, `LevelStepper`. `close`:
 * after a button's pick (a pop-up that closes then). */
export function LevelButtons({ value, quiet, onPick: choose, tip, levels, lowest = -LEVEL_CAP, close }: { quiet?: boolean; value: Level | null; onPick: (l: Level) => void; tip: (l: Level) => string; levels?: readonly Level[]; lowest?: number; close?: () => void }) {
  const onPick = (l: Level) => { choose(l); tickIf(l !== value, quiet); };
  if (!levels && display.value.trackLevels === "any") return <LevelStepper value={value} onPick={onPick} tip={tip} lowest={lowest} />;
  return (
    <div class="group levels">
      {(levels ?? pickLevels.value).filter((l) => l >= lowest).map((l) => (
        <button class={"btn lv" + (l === value ? " on" : "")} style={{ "--lc": levelColour(l), "--lk": inkOn(levelColour(l)) }}
          data-tip={tip(l)} aria-label={t("widgets.level", { level: levelLabel(l) })} aria-pressed={l === value} onClick={() => { onPick(l); close?.(); }}>
          {levelLabel(l)}
        </button>
      ))}
    </div>
  );
}

/** T-5174: parse a typed numeric track level (accepting ASCII `-`, Unicode `−`, or `+`). */
function parseLevel(s: string): number | null {
  const cleaned = s.trim().replace(/\u2212/g, "-");
  if (!cleaned) return null;
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : null;
}

/** T-4711, T-5174: Any level's control: the level in its colour between Down a level and Up a level, from `lowest` to
 * `LEVEL_CAP` (a step past either refused as a stepper's is); from 0 while `value` is null (a pick of track at mixed
 * levels). Clicking the level opens a box to type a numeric level directly, clamped to those and rounded to 0.2. */
function LevelStepper({ value, onPick, tip, lowest }: { value: Level | null; onPick: (l: Level) => void; tip: (l: Level) => string; lowest: number }) {
  const box = useRef<HTMLDivElement>(null);
  const latest = useRef(value);
  latest.current = value;
  const [draft, setDraft] = useState<string | null>(null);
  const done = useRef(false);
  const fresh = useRef(false);
  const open = (el: HTMLInputElement | null) => {
    if (!el || !fresh.current) return;
    fresh.current = false;
    el.focus();
    el.select();
  };
  const commit = () => {
    if (done.current) return;
    done.current = true;
    const n = parseLevel(draft ?? "");
    setDraft(null);
    if (n === null) return;
    const to = Math.max(lowest, Math.min(LEVEL_CAP, fifths(n))) || 0;
    if (to !== latest.current) {
      latest.current = to;
      onPick(to);
    }
  };
  // T-4754: Shift-click moves 0.2 of a level
  const step = (d: number, e: MouseEvent) => {
    const to = fifths((latest.current ?? 0) + (e.shiftKey ? d / 5 : d));
    if (to > LEVEL_CAP || to < lowest) { knock(); shakeEl(box.current); }
    else onPick(to);
  };
  const c = value === null ? null : levelColour(value);
  const down = t("widgets.levelDown"), up = t("widgets.levelUp"), downTip = tipKeys(t("widgets.levelDownTip", { key: LEVEL_DOWN_KEY })), upTip = tipKeys(t("widgets.levelUpTip", { key: LEVEL_UP_KEY }));
  const levelAria = t("toolBar.level");
  return (
    <div ref={box} class="group levels level-step" onAnimationEnd={() => box.current?.classList.remove("shake")}>
      <button class="btn icon" aria-label={down} data-tip={downTip} onClick={(e) => step(-1, e)}><Icon.arrowDown /></button>
      {draft === null ? (
        <button class={c ? "btn lv on" : "btn"} style={c ? { "--lc": c, "--lk": inkOn(c) } : undefined} data-tip={value === null ? t("blueprint.levelMixed") : tip(value)}
          aria-label={value === null ? t("widgets.type", { label: levelAria }) : t("widgets.level", { level: levelLabel(value) })}
          onClick={() => { done.current = false; fresh.current = true; setDraft(value === null ? "" : String(fifths(value))); }}>
          {value === null ? <Icon.autoLevel /> : levelLabel(value)}
        </button>
      ) : (
        <input class="btn level-input" ref={open} value={draft} inputMode="text" aria-label={levelAria}
          onInput={(e) => setDraft(e.currentTarget.value)} onBlur={commit}
          onKeyDown={(e) => {
            if (composing(e)) return;
            if (e.key === "Enter") { e.stopPropagation(); commit(); }
            if (e.key === "Escape") { e.stopPropagation(); e.preventDefault(); done.current = true; setDraft(null); }
          }} />
      )}
      <button class="btn icon" aria-label={up} data-tip={upTip} onClick={(e) => step(1, e)}><Icon.arrowUp /></button>
    </div>
  );
}

/** T-3420: the level buttons with every level shown lit; a click hides or shows that level. T-4711: +5 and -5 also stand
 * for the levels past them, which their hovers say with Any level on. */
export function LevelToggles({ hidden, onToggle }: { hidden: ReadonlySet<Level>; onToggle: (l: Level) => void }) {
  const past = display.value.trackLevels === "any";
  return (
    <div class="group levels level-toggles">
      {pickLevels.value.map((l) => {
        const shown = !hidden.has(l);
        const tipKey: MessageKey = l === 0
          ? "widgets.levelToggleGround"
          : past && Math.abs(l) === LEVEL_MAX
            ? (l > 0 ? "widgets.levelToggleUp" : "widgets.levelToggleDown")
            : "widgets.levelToggle";
        return (
          <button class={"btn lv" + (shown ? " on" : "")} style={{ "--lc": levelColour(l), "--lk": inkOn(levelColour(l)) }}
            data-tip={t(tipKey, { level: levelLabel(l), shown })}
            aria-label={t("widgets.level", { level: levelLabel(l) })} aria-pressed={shown} onClick={() => { onToggle(l); playBuild("tick"); }}>
            {levelLabel(l)}
          </button>
        );
      })}
    </div>
  );
}

/** T-4400, T-4423, T-4479: the modes in Type order, with their icons and station/track-tool colours */
const SHOW_MODES: [TransitMode, () => JSX.Element, string][] =
  MODES.map((m) => [m.id, Icon[m.icon], m.colour]);

/** T-4400, T-4406, T-4423, T-6091: a button per kind of line offered or hidden now (T-4334), lit in the mode's colour
 * like the level buttons while drawn, pale while hidden; a click hides or shows it. */
export function ModeToggles({ hidden, onToggle }: { hidden: ReadonlySet<TransitMode>; onToggle: (m: TransitMode) => void }) {
  return (
    <div class="group mode-toggles">
      {SHOW_MODES.filter(([m]) => modeShown(m) || hidden.has(m)).map(([m, I, c]) => {
        const shown = !hidden.has(m);
        return (
          <button key={m} class={"btn icon" + (shown ? " on" : "")}
            style={{ "--lc": c, "--lk": inkOn(c) }}
            data-tip={t("widgets.modeToggle", { mode: m, shown })} aria-label={transitName(m)}
            aria-pressed={shown} onClick={() => { onToggle(m); playBuild("tick"); }}><I /></button>
        );
      })}
    </div>
  );
}

/** T-5047: More's icon for `n` tracks (3 to 16): the number above up to four lines, which show 3 and 4 as drawn. */
function TracksMore({ n }: { n: number }) {
  const xs = n === 3 ? [6, 10, 14] : [4, 8, 12, 16];
  return (
    <svg class="tracks" viewBox="0 0 20 20">
      <text x="10" y="10" font-size={n > 9 ? 10 : 12} font-weight="700" font-family="inherit" text-anchor="middle" fill="currentColor" stroke="none">{n}</text>
      <path d={xs.map((x) => `M${x} 12.5v6.5`).join("")} />
    </svg>
  );
}

export interface ModeIconOption<T> {
  value: T;
  label: string;
  icon: () => JSX.Element;
  colour?: string;
  tip?: string;
}

/** Coloured mode-icon button group shared by the station bar, track bar (desktop and phone), selection bar and Lines gear. */
export function ModeIcons<T>({ quiet, toggle, options, isOn, onPick, label, cls = "", children }: {
  quiet?: boolean;
  toggle?: boolean;
  options: readonly ModeIconOption<T>[];
  isOn: (v: T) => boolean;
  onPick: (v: T) => void;
  label: string;
  cls?: string;
  /** buttons after the last option, in the same group */
  children?: ComponentChildren;
}) {
  return (
    <div class={"group" + (cls ? " " + cls : "")} role="group" aria-label={label}>
      {options.map((o) => {
        const on = isOn(o.value);
        return (
          <button class={"btn icon" + (on ? " on" : "")} aria-label={o.label} aria-pressed={on} data-tip={o.tip ?? o.label}
            style={o.colour ? { color: iconInk(o.colour) } : undefined} onClick={() => { onPick(o.value); tickIf(toggle || !on, quiet); }}>
            <o.icon />
          </button>
        );
      })}
      {children}
    </div>
  );
}

/** One table of track types with their mode icons and colours, shared by the track bar and selection bar. */
export const trackTypeIcons = () => TRACK_BUTTONS.map((row) => ({
  value: row.type, kind: row.type === 2 ? "regular" as const : row.type, label: t(row.name), icon: Icon[row.icon], colour: MODE_ICON_COLOURS[row.colour],
}));

/** The track count's icon buttons for the track tool's bar: 1 line, 2 lines, and More (3 to 16, picked by the Advanced row's stepper). */
export function TrackCountButtons({ value, onPick, onMore, moreCount = 4, single = true }: { value: number | null; onPick: (n: 1 | 2) => void; onMore?: () => void; moreCount?: number; single?: boolean }) {
  const more = t("toolBar.moreTracks", { count: moreCount });
  return (
    <div class="group tb-count" role="group" aria-label={t("toolBar.trackCount")}>
      {single && <button class={"btn icon" + (value === 1 ? " on" : "")} aria-label={t("toolBar.singleTrack")} aria-pressed={value === 1} data-tip={t("toolBar.singleTrack")} // i18n-ignore: class names
        onClick={() => { onPick(1); tickIf(value !== 1); }}><Icon.tracks1 /></button>}
      <button class={"btn icon" + (value === 2 ? " on" : "")} aria-label={t("toolBar.doubleTrack")} aria-pressed={value === 2} data-tip={t("toolBar.doubleTrack")}
        onClick={() => { onPick(2); tickIf(value !== 2); }}><Icon.tracks2 /></button>
      {onMore && <button class={"btn icon" + (value === moreCount ? " on" : "")} aria-label={more} aria-pressed={value === moreCount} data-tip={more}
        onClick={() => { onMore(); tickIf(value !== moreCount); }}><TracksMore n={moreCount} /></button>}
    </div>
  );
}

/** T-2601: a button label that changes with its state, both laid in one cell so the button keeps
 * the wider one's width either way (a changing width wrapped the row, T-2525). */
export function SwapLabel({ on, off, onText }: { on: boolean; off: string; onText: string }) {
  return (
    <span class="swap-label">
      <span class={on ? "off" : undefined} aria-hidden={on}>{off}</span>
      <span class={on ? undefined : "off"} aria-hidden={!on}>{onText}</span>
    </span>
  );
}

/** A "Blueprint" note under an inspector's header until what it shows is constructed. */
export function Built({ built }: { built: boolean }) {
  return built ? null : <p class="blueprint-tag">{t("widgets.blueprint")}</p>;
}

/** Construct (while a blueprint) on the left and Remove on the right of one row. */
export function ConstructRemove({ built, construct, constructLabel, remove, removeLabel, removeTip }: {
  built: boolean; construct: () => void; constructLabel: string; remove: () => void; removeLabel: string; removeTip: string;
}) {
  return (
    <Actions>
      {!built ? <button class="btn text" onClick={construct}>{constructLabel}</button> : <span />}
      <button class="btn text" onClick={remove} data-tip={removeTip}>{removeLabel}</button>
    </Actions>
  );
}
