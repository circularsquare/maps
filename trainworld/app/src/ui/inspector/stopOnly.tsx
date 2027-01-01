// T-4013, T-4333: per-direction boarding-only / disembarking-only stops on rail and bus lines:
// the stop circle splits into two half-size semicircles with a gap (right half one way, left the other,
// following the driving side); clicking a half cycles both -> arrow in (board) -> arrow out (disembark) -> both.
import { uselessStops } from "../../game/stopUse";
import { ALIGHT_ONLY, BOARD_ONLY, onlyFor, type LineStats, type StopOnly } from "../../game/types";
import { vehicleOf } from "../../game/vehicle";
import { t, type MessageKey } from "../../i18n";
import { Alert, Icon } from "../widgets";

/** the stop's mark's hover, by kind */
export const ONLY_TIP: Record<StopOnly, MessageKey> = { [BOARD_ONLY]: "lineInspector.boardOnly", [ALIGHT_ONLY]: "lineInspector.alightOnly" };
/** what a click makes the stop in that direction, from its kind now (0 both) */
export const ONLY_NEXT: Record<0 | StopOnly, MessageKey> = { 0: "lineInspector.setBoardOnly", [BOARD_ONLY]: "lineInspector.setAlightOnly", [ALIGHT_ONLY]: "lineInspector.setBoardBoth" };

export function OnlyIcon({ kind }: { kind: 0 | StopOnly }) {
  return kind === BOARD_ONLY ? <Icon.boardOnly /> : kind === ALIGHT_ONLY ? <Icon.alightOnly /> : <Icon.boardBoth />;
}

/** One half (left or right of the line bar): semicircle when both, arrow pointing in when boarding only,
 * arrow pointing out when disembarking only. */
function HalfSvg({ side, kind }: { side: "left" | "right"; kind: 0 | StopOnly }) {
  if (kind === 0) {
    const d = side === "left" ? "M 9.5 6 A 5 5 0 0 0 9.5 16 Z" : "M 1.5 6 A 5 5 0 0 1 1.5 16 Z";
    return <svg viewBox="0 0 11 22" aria-hidden="true"><path class="so-semi" d={d} /></svg>;
  }
  const pointingRight = (side === "left") === (kind === BOARD_ONLY);
  const d = pointingRight
    ? (side === "left" ? "M 1.5 11 H 9.2 M 6.4 8.2 L 9.2 11 L 6.4 13.8" : "M 1.8 11 H 9.5 M 6.7 8.2 L 9.5 11 L 6.7 13.8")
    : (side === "left" ? "M 9.2 11 H 1.5 M 4.3 8.2 L 1.5 11 L 4.3 13.8" : "M 9.5 11 H 1.8 M 4.6 8.2 L 1.8 11 L 4.6 13.8");
  return (
    <svg viewBox="0 0 11 22" aria-hidden="true">
      <path class="so-halo" d={d} />
      <path class="so-arrow" d={d} />
    </svg>
  );
}

/** T-8686: the line panel's alerts for `uselessStops`; `name` is the panel's own name for a stop. */
export function StopUseAlert({ stops, st, name, dirLabels }: { stops: readonly string[]; st: LineStats; name: (stop: string) => string; dirLabels: [string, string] }) {
  if (st.status === "broken") return null;
  const useless = uselessStops(stops, st);
  if (!useless.length) return null;
  return (
    <ul class="alerts">
      {useless.map(({ station, run }) => (
        <Alert key={station}>{run === null ? t("stopOnly.useless", { station: name(station) }) : t("stopOnly.uselessWay", { station: name(station), direction: dirLabels[run] })}</Alert>
      ))}
    </ul>
  );
}

/** The classes of a stops-list row for its mark (style-inspector.css), the same in every list: the plain dot, split
 * only for a stop that is set one way, or under the pointer where a click can set it. */
export const stopMarkClass = (packed: number, editable: boolean): string => (editable ? " has-split" : "") + (packed ? " is-split" : "");

/** Side of the stop circle for `run` given list direction `flip` and driving side `right`
 * (game/world.ts `busRightHand` for a bus line, else `rightHand`).
 * In right-hand driving, going up the list is on the right and going down is on the left; left-hand flips them. */
export function runSide(run: 0 | 1, flip: boolean, right: boolean): "left" | "right" {
  return (run === (flip ? 1 : 0)) === right ? "left" : "right";
}

/** When `runs` has exactly one stopping run bit set, return that run (0 or 1); otherwise null. */
export function oneRun(runs: number): 0 | 1 | null {
  return runs === 1 ? 0 : runs === 2 ? 1 : null;
}

/** T-3041, T-5892: for a stop the line serves one way (`LineStats.oneWayAt`), the half of its dot that is filled,
 * the stopping run's side (the left where both runs stop); null for a stop served both ways. */
export function oneWaySide(st: Pick<LineStats, "oneWayAt" | "stopRuns"> | undefined, stop: string, flip: boolean, right: boolean): "left" | "right" | null {
  if (st?.oneWayAt?.[stop] === undefined) return null;
  const run = oneRun(st.stopRuns?.[stop] ?? 3);
  return run === null ? "left" : runSide(run, flip, right);
}

/** A stops-list row's class for its one-way dot (style-inspector.css `li.oneway`). */
export const oneWayClass = (side: "left" | "right" | null): string => (side ? " oneway " + side : "");

/** T-6059: the hover on a one-way stop's dot, which the half fill alone did not explain. */
export const oneWayTip = (st: LineStats, side: "left" | "right" | null): string | undefined =>
  side ? t("stopOnly.oneWay", { vehicle: vehicleOf(st) }) : undefined;

/** A stops-list row's hit area over its dot (style-inspector.css `.stop-hit`): `oneWay` (`oneWayTip`) first in its
 * hover, then `tip`, what a click does; with no click it only carries the hover. Null when there is nothing to say. */
export function DotHit({ oneWay, tip, onClick }: { oneWay?: string; tip?: string; onClick?: (e: MouseEvent) => void }) {
  const text = [oneWay, tip].filter(Boolean).join("\n");
  if (!text) return null;
  return <span class={"stop-hit" + (onClick ? "" : " info")} data-tip={text} onClick={onClick} />;
}

/** T-4333: split stop circle with left and right halves following the driving side `right` (`runSide`).
 * Only halves whose run stops at this station (`runs` bitmask) are active. */
export function SplitStopDot({ packed, flip, right, runs, editable, dirLabels, oneWay, onSet }: {
  packed: number;
  flip: boolean;
  right: boolean;
  runs: number;
  editable: boolean;
  dirLabels: [string, string];
  /** T-6059: `oneWayTip`, first in each half's hover and alone on a half with no stop */
  oneWay?: string;
  onSet: (run: 0 | 1, kind: 0 | StopOnly) => void;
}) {
  if (!editable && !packed) return null;
  const leftRun: 0 | 1 = runSide(0, flip, right) === "left" ? 0 : 1;
  const rightRun: 0 | 1 = (1 - leftRun) as 0 | 1;

  const renderHalf = (side: "left" | "right", run: 0 | 1) => {
    const active = ((runs >> run) & 1) === 1;
    if (!active) return <span class={"split-half " + side + " off"} aria-hidden="true" />;
    const cur = onlyFor(packed, run);
    const dir = dirLabels[run];
    const next = ((cur + 1) % 3) as 0 | StopOnly;
    const tip = (oneWay ? oneWay + "\n" : "") + (editable
      ? (cur ? `${t(ONLY_TIP[cur])} · ${dir}` : dir)
      : (cur ? t(ONLY_TIP[cur]) : dir));
    const tipMuted = editable
      ? t(ONLY_NEXT[cur])
      : (cur ? dir : undefined);
    const cls = `split-half ${side}${cur === BOARD_ONLY ? " board" : cur === ALIGHT_ONLY ? " alight" : ""}`;
    if (!editable) {
      return <span class={cls} data-tip={tip} data-tip-muted={tipMuted}><HalfSvg side={side} kind={cur} /></span>;
    }
    return (
      <button type="button" class={cls} data-tip={tip} data-tip-muted={tipMuted} aria-label={`${dir}: ${t(ONLY_NEXT[cur])}`}
        onClick={(e) => { e.stopPropagation(); onSet(run, next); }}>
        <HalfSvg side={side} kind={cur} />
      </button>
    );
  };

  return (
    <span class={"split-dot" + (editable ? " edit" : "")} data-tip={oneWay}>
      {renderHalf("left", leftRun)}
      {renderHalf("right", rightRun)}
    </span>
  );
}
