// The train inspector (SPEC 8): where the train is and who is aboard.

import { figuresFit, run0Stretch, runStops } from "../../game/lineRuns";
import { clock } from "../../game/clock";
import { demandView, lineDemand } from "../../game/demand";
import { loadFailure, tripsOff } from "../../game/loading";
import { PERIODS, periodAt } from "../../game/periods";
import { exact } from "../../game/format";
import { lowerWord, t } from "../../i18n";
import type { LineInput } from "../../game/types";
import { linesById, stationNames, world } from "../../game/world";
import { live } from "../../map/live";
import { tripAt } from "../../map/networkEval";
import { accountVersion, capacity, standLoad, tripLoad } from "../../game/boarding";
import type { LineAlight } from "../../game/riderSample";
import { useClockQuery } from "../useClockQuery";
import { nameBeforeNoun, vehicleCars, vehicleOf, type Vehicle } from "../../game/vehicle";
import { following, toggleFollow } from "../../map/cameraFollow";
import { Chip, Icon, Row } from "../widgets";
import { OneRider } from "./OneRider";
import { TrainStops } from "./TrainStops";
import { Speedometer } from "./Speedometer";
import { profileLine, profileRun } from "../../map/profiles";
import { scheduleShown } from "./SchedulePanel";
import { pickedTrain } from "./trainPick";

export function TrainInspector({ line, profile, dep }: { line: string; profile: number; dep: number }) {
  const w = world.value;
  void clock.minute.value; // re-render each game minute: the train moves
  const l = w ? linesById(w).get(line) : undefined;
  const net = live.overlay?.renderer.net;
  if (!w || !l || !net) return null;
  const st = w.lineStats[l.id];
  // a train standing at a terminal for its next departure is drawn past its trip (T-206)
  const ren = live.overlay!.renderer, ti = ren.tripIndex(profile, dep - ren.tripsEpoch);
  const at = tripAt(net, profile, dep + ren.tripLag(ti), clock.now(), ti >= 0 && ren.tripEnds ? ren.tripEnds[ti] + ren.tripsEpoch : -Infinity);
  const hour = ren.tripHour.value;
  const name = stationNames(w);
  const run = profileRun(profile);
  const stops = runStops(l.stops, st.backRun, run);
  const stopS = st.stopS[run] ?? [];
  const next = at ? stopS.findIndex((s) => s > at.s + 1) : -1;
  const head = stops.length - 1;
  return (
    <>
      <div class="title">
        <Chip line={l} size="lg" />
        <span class="name">{t("trainInspector.title", { name: nameBeforeNoun(l.name, vehicleOf(st)), vehicle: vehicleOf(st) })}</span>
        <button class="btn icon" data-tip={t("schedulePanel.open")} aria-label={t("schedulePanel.open")}
          onClick={() => { pickedTrain.value = { line: l.num, run, dep }; scheduleShown.value = { kind: "line", line: l.id }; }}><Icon.timetable /></button>
        <button class={"btn icon" + (following.value ? " on" : "")} aria-pressed={following.value} onClick={toggleFollow}
          data-tip={t(following.value ? "trainInspector.unfollow" : "trainInspector.follow", { vehicle: vehicleOf(st) })}
          aria-label={t(following.value ? "trainInspector.unfollow" : "trainInspector.follow", { vehicle: vehicleOf(st) })}>
          <Icon.follow />
        </button>
      </div>
      <div class="sub muted">{t("trainInspector.towards", { name: name.get(stops[head]) ?? "" })}</div>
      {at ? (
        <div class="next-stop">
          <div class="next-stop-text">
            <div>{t("trainInspector.nextStop")}</div>
            <div>{next >= 0 ? name.get(stops[next]) : t("trainInspector.terminus")}</div>
          </div>
          <Speedometer profile={profile} dep={dep} />
        </div>
      ) : (
        <p class="muted">{t("trainInspector.finished", { vehicle: vehicleOf(st) })}</p>
      )}
      {/* keyed by the line's local day of the loads drawn, whose riders it asks for */}
      {at && <OnBoard key={`${l.id}:${Math.floor((hour + (st.shift ?? 0)) / 86400)}`} hour={hour} line={l} run={run} s={at.s} stopS={stopS} cars={vehicleCars(st)} what={vehicleOf(st)} profile={profile} dep={dep} />}
    </>
  );
}

/**
 * Who is on board (T-083, T-164, SPEC 8): this train's own riders on the stretch it is running,
 * from the boarding account (game/boarding.ts), against seats and crush load; and the typical
 * train of the period, demand's riders on the stretch shared among the trains then.
 */
function OnBoard({ hour, line, run, s, stopS, cars, what, profile, dep }: { hour: number; line: LineInput; run: number; s: number; stopS: number[]; cars: number; what: Vehicle; profile: number; dep: number }) {
  const dm = lineDemand(line.id);
  const st = world.value?.lineStats[line.id];
  const n = stopS.length;
  // T-309: the period in the line's own local time
  const p = periodAt(clock.minute.value * 60 + (st?.shift ?? 0));
  const tph = line.tphP[p];
  const trains = tph * (PERIODS[p].to - PERIODS[p].from);
  let seg = 0;
  while (seg + 1 < n - 1 && stopS[seg + 1] <= s + 1) seg++;
  const loads = dm?.loads[p];
  const r = live.overlay?.renderer;
  const i = r?.board ? r.tripIndex(profile, dep - r.tripsEpoch) : -1;
  const stretch = run0Stretch(line.stops, st?.backRun, run, seg);
  const own = r?.board && i >= 0 ? tripLoad(r.board, i, stretch) : null;
  const answer = useClockQuery(Number.isNaN(hour) ? null : { what: "lineAlight", line: line.num, epoch: hour }, [accountVersion.value], (d) => d);
  // (an answer from before an edit changed the line's stops no longer fits)
  const nodes = line.stops.length + (st?.backRun?.length ?? line.stops.length);
  let riders: LineAlight | null = null;
  if (answer && answer.length === 2 * PERIODS.length * nodes) {
    const rows = (from: number) => PERIODS.map((_, k) => answer.subarray((from + k) * nodes, (from + k + 1) * nodes));
    riders = { board: rows(0), shares: rows(PERIODS.length) };
  }
  if(!demandView.value || own === null || !loads || !figuresFit([loads], line.stops.length, st?.backRun?.length) || trains <= 0)
    return (
      <ul class="rows">
        <Row label={t("trainInspector.riders")}>
          {/* the train is drawn striped while the riders are being worked out */}
          <span class="muted">{t(loadFailure.value || tripsOff.value ? "trainInspector.unavailable" : "trainInspector.calculating")}</span>
        </Row>
      </ul>
    );
  const atEnd = s >= stopS[n - 1] - 1;
  // the typical train this hour on this stretch, from the same account as this one (T-230): its
  // line's trains in this direction drawn this hour
  let sum = 0, many = 0;
  const b = r!.board!;
  for (let k = 0; k < r!.tripCount; k++) {
    const pk = r!.trips[k * 2];
    if (profileLine(pk) !== profileLine(profile) || profileRun(pk) !== run) continue;
    // (at the last stop, what each leaves with on its next trip)
    const v = !atEnd ? tripLoad(b, k, stretch) : Number.isNaN(r!.tripNexts?.[k] ?? NaN) ? null : r!.tripStands?.[k * 4 + 3] ?? null;
    if (v !== null) { sum += v; many++; }
  }
  const average = many ? sum / many : 0;
  const aboard = atEnd ? standLoad(r!.tripStands, i, clock.now() - r!.tripsEpoch) : own;
  // T-2186: the bar runs to crush, with a mark at the seats and at the rated load (100%), and past
  // it a second band to crush
  const { seats, rated, crush } = capacity(cars);
  const state = t("trainInspector.state", { state: aboard <= 0.5 ? "empty" : aboard <= seats ? "seats" : aboard < crush - 0.5 ? (aboard <= rated + 0.5 ? "standing" : "crowded") : "full" });
  const pct = (x: number) => (Math.min(x, crush) / crush) * 100 + "%";
  return (
    <>
      <div class="h">
        <span>{t("trainInspector.onBoard")}</span><span class="right muted small">{lowerWord(PERIODS[p].name)}{dm?.estimate && <span data-tip={t("trainInspector.estimateTip")}>{t("trainInspector.estimate")}</span>}</span>
      </div>
      <ul class="rows">
        <Row label={t("trainInspector.riders")} bold>{exact(aboard)}</Row>
        <Row label={t("trainInspector.typical", { vehicle: what })}>{exact(average)}</Row>
        <li>
          <span class="grow">
            <span class="board-bar" data-tip={t("trainInspector.barTip", { aboard: exact(aboard), crush: exact(crush) })}>
              <i class="fill" style={{ width: pct(Math.min(aboard, rated)) }} />
              {aboard > rated && <i class="fill over" style={{ left: pct(rated), width: `calc(${pct(aboard)} - ${pct(rated)})` }} />}
              <i class="seats" style={{ left: pct(seats) }} />
              {rated < crush && <i class="seats" style={{ left: pct(rated) }} />}
            </span>
          </span>
          <span class="val">{state}</span>
        </li>
        <Row label={t("trainInspector.fullAt")}>{exact(crush)}</Row>
      </ul>
      {!atEnd && riders && <TrainStops line={line} shares={riders.shares} board={b} trip={i} run={run} seg={seg} stopS={stopS} profile={profile} dep={dep} />}
      {!atEnd && riders && aboard > 0.5 && <OneRider key={`${profile}:${dep}`} line={line} riders={riders} run={run} seg={seg} p={p} vehicle={what} />}
    </>
  );
}
