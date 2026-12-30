// T-4556 (T-4511 stage 14): the arrows above the picked train's column in the schedule window's timetable, moving it earlier
// or later than its row puts it (game/trainMove.ts). With no room one way the arrow's hover names the reason; a step
// past a limit knocks.

import { useEffect } from "preact/hooks";
import { t, tList, type MessageKey } from "../../i18n";
import { edit, knock, world } from "../../game/world";
import type { LineInput } from "../../game/types";
import type { Vehicle } from "../../game/vehicle";
import { useClockQuery } from "../useClockQuery";
import { moveKey, moveLimit, movesSeen, pendingMove, roomLimits, stepMove, type MoveTarget, type MoveWhy } from "../../game/trainMove";
import { Check, Stepper } from "../widgets";
import { NUDGE_STEPS, offsetSize, offsetText, parseOffset } from "./schedule";
import type { MovedBy } from "./lineTrips";

/** A time of day as a limit's hover names it, local: "7:38". */
function hm(at: number, shift: number): string {
  const m = ((Math.floor((at + shift) / 60) % 1440) + 1440) % 1440;
  return `${Math.floor(m / 60)}:${String(m % 60).padStart(2, "0")}`;
}

/** Why the train goes no further that way, or null to keep the arrow's own hover. */
function limitText(l: MoveWhy, vehicle: Vehicle, nameOf: (node: number) => string, lineName: (num: number) => string, shift: number): string | null {
  const station = l.node === null ? "" : nameOf(l.node), time = l.at === null ? "" : hm(l.at, shift);
  switch (l.why) {
    case "Leaves": return t("trainMove.leaves", { station, time, vehicle });
    case "Arrives": return t("trainMove.arrives", { station, time, vehicle });
    case "Close": {
      const line = l.node === null ? "" : lineName(l.node);
      return line ? t("trainMove.closeLine", { time, line }) : t("trainMove.close", { time });
    }
    case "Gap": return t("trainMove.closeLine", { time, line: l.node === null ? "" : lineName(l.node) });
    case "Far": return t("trainMove.far");
    case "Midnight": return t("trainMove.midnight");
    case "NoTimetable": return t("trainMove.circle", { vehicle });
    case "NoTrain": return null;
  }
}

/** A train's bullet's hover for its move: "Moved 2 min later", with why where the game moved it ("... to stay 90 s from
 * the 7:38 on Red"); empty for a train not moved. */
export function movedText(moved: number, by: MovedBy | null, otherLine: number | null, otherAt: number | null, lineName: (num: number) => string, shift: number): string {
  if (Math.abs(moved) < 0.5) return "";
  const line = by === "gap" && otherLine !== null ? lineName(otherLine) : "";
  const hasOther = by === "gap" && !!line && otherAt !== null;
  const why = hasOther ? "gapLine" : by === "gap" || by === "auto" ? by : "";
  return t(moved > 0 ? "trainMove.movedLater" : "trainMove.movedEarlier", {
    by: offsetSize(moved),
    why,
    time: hasOther ? hm(otherAt, shift) : "",
    line,
  });
}

/** T-4612: the timetable tool that puts every train the player moved on line `l` back where its row puts it: one edit, one undo.
 * Absent while none is moved. */
export function ResetMoves({ l, vehicle }: { l: LineInput; vehicle: Vehicle }) {
  const w = world.value;
  const n = useClockQuery({ what: "lineMoveCount", line: l.num }, [l.num, w?.version], (d) => d[0] ?? 0) ?? 0;
  if (n <= 0) return null;
  return (
    <button type="button" class="btn text mini" onClick={() => { pendingMove.value = null; void edit({ op: "resetMoves", line: l.num }); }}>
      {t("trainMove.reset", { count: n, vehicle })}
    </button>
  );
}

const AUTO_SPACE_WHY: Record<string, MessageKey> = {
  noTrains: "trainMove.autoSpaceNoTrains",
  noShared: "trainMove.autoSpaceNoShared",
  allFixed: "trainMove.autoSpaceAllFixed",
  packed: "trainMove.autoSpacePacked",
  even: "trainMove.autoSpaceEven",
};

/** T-4558: the timetable tool that turns line `l`'s auto-space on or off (the sim moves its trains to even out the waits at the stops it
 * shares): one edit, one undo. Only for a line that shares a stop (`shares`), a rail line that runs a timetable (no circle or balloon). */
export function AutoSpace({ l, vehicle, shares, onAlert }: { l: LineInput; vehicle: Vehicle; shares: boolean; onAlert?: (text: string | null) => void }) {
  const w = world.value;
  const on = useClockQuery({ what: "lineAutospace", line: l.num }, [l.num, w?.version], (d) => (d[0] ?? 0) > 0) ?? false;
  const st = w?.lineStats[l.id];
  if (!shares || st?.loop) return null;
  return (
    <Check quiet checked={on} tip={t("trainMove.autoSpaceTip", { vehicle })} onChange={(v) => {
      pendingMove.value = null;
      onAlert?.(null);
      void edit({ op: "autoSpace", line: l.num, on: v }, false, false).then((a) => {
        if (a.ok && v && a.autoSpaceWhy) {
          const key = AUTO_SPACE_WHY[a.autoSpaceWhy];
          if (key) {
            knock();
            onAlert?.(t(key, { vehicle }));
          }
        }
      });
    }}>
      {t("trainMove.autoSpace", { vehicle })}
    </Check>
  );
}

/** Local clock text for an exact train departure (`H:MM` or `H:MM:SS` when not on a whole minute). */
function exactTimeText(at: number, shift: number): string {
  const s = ((Math.round(at + shift) % 86400) + 86400) % 86400;
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return sec ? `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}` : `${h}:${String(m).padStart(2, "0")}`;
}

/** Parse either an absolute local clock time (`8:30`, `08:30:15`) as a delta from `baseAt + shift`, or a relative offset (`+5`, `-2m`). */
function parseExactInput(raw: string, baseAt: number, shift: number): number | null {
  const match = /^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*$/.exec(raw);
  if (match) {
    const h = Number(match[1]), min = Number(match[2]), sec = match[3] ? Number(match[3]) : 0;
    if (h >= 0 && h < 24 && min < 60 && sec < 60) {
      const targetLocal = h * 3600 + min * 60 + sec;
      const baseLocal = ((Math.round(baseAt + shift) % 86400) + 86400) % 86400;
      let diff = targetLocal - baseLocal;
      if (diff > 43200) diff -= 86400;
      if (diff < -43200) diff += 86400;
      return diff;
    }
  }
  return parseOffset(raw);
}

/** The stepper for train `m`, moved `moved` s now as the timetable's trips read at world version `version` say; `nameOf` names a
 * station by its node. */
export function TrainMove({ m, vehicle, moved, version, nameOf, shift, onExactMoved }: { m: MoveTarget; vehicle: Vehicle; moved: number; version: number; nameOf: (node: number) => string; shift: number; onExactMoved?: (delta: number) => void }) {
  const key = moveKey(m), p = pendingMove.value;
  useEffect(() => movesSeen(version), [version, p?.busy]);
  const now = p?.key === key ? p.target : moved;
  const l = moveLimit.value;
  const w = world.value;
  // the reason holds while the train is still at that end and nothing has been edited since
  const at = l && l.key === key && l.version === w?.version && Math.abs(now - l.limit) < 0.5 ? l : null;
  const lineName = (num: number) => w?.save.lines.find((x) => x.num === num)?.name ?? "";
  const why = at && limitText(at, vehicle, nameOf, lineName, shift);
  const limits = useClockQuery({ what: "trainRoom", line: m.line, ...(m.share ? { share: m.share } : {}), run: m.run, dep: m.at }, [m.line, m.share ?? 0, m.run, m.at, w?.version], roomLimits);
  const names = (limits?.lines ?? []).map(lineName).filter(Boolean);
  const pending = now - moved;
  const tip = (dir: -1 | 1) => {
    if (at?.dir === dir && why) return why;
    const plain = t(dir === 1 ? "schedule.offsetLater" : "schedule.offsetEarlier");
    if (!limits) return plain;
    const room = dir * ((dir === 1 ? limits.hi : limits.lo) - pending);
    // Match the unit spacing in the Shift-click hint below the duration.
    if (room >= 0.5) return t(dir === 1 ? "trainMove.roomLater" : "trainMove.roomEarlier", { by: offsetSize(room).replace(/(\d)(?=[a-z])/g, "$1 ") });
    return limitText(dir === 1 ? limits.hiWhy : limits.loWhy, vehicle, nameOf, lineName, shift) ?? plain;
  };
  const step = (d: number) => (at && Math.sign(d) === at.dir ? false : stepMove(m, now, now + d, onExactMoved));
  const set = (v: number) => {
    const to = Math.round(v);
    if (Math.abs(to - now) < 0.5) return;
    if (at && Math.sign(to - now) === at.dir) return false;
    return stepMove(m, now, to, onExactMoved);
  };
  const exactLabel = m.exact ? exactTimeText(m.at + now, shift) : null;
  return (
    <Stepper quiet value={exactLabel ?? offsetText(now)} label={t("schedule.offsetLabel")} steps={{ by: NUDGE_STEPS, tip: t("schedule.offsetSteps") }}
      tipDown={tip(-1)} tipUp={tip(1)}
      type={{
        text: exactLabel ?? String(Math.round(now) || 0),
        parse: m.exact ? (raw) => parseExactInput(raw, m.at, shift) : parseOffset,
        set,
        tip: names.length ? t("trainMove.timed", { lines: tList(names), count: names.length, vehicle }) : undefined,
      }}
      onStep={step} />
  );
}
