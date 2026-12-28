// The junction inspector (SPEC 8): the routes through a junction, its flyover and what it saves.

import { clock } from "../../game/clock";
import { t, tNumber, tSeries } from "../../i18n";
import { duration, levelLabel, money } from "../../game/format";
import { compass, compassWord, stationTowards } from "../../game/places";
import { DEMAND_INDEX } from "../../game/types";
import { edit, linesByNum, say, world } from "../../game/world";
import { sortLines } from "../../game/placeLineOrder";
import { Actions, Built, Chip, Row } from "../widgets";
import { useClockQuery } from "../useClockQuery";
import { pctWhole } from "../../game/tripText";
import { movePlanRootForNodes } from "../../map/movePlan";
import { MovePlanActions } from "./MovePlanActions";

interface JPort {
  edge: number;
  end: number;
  dx: number;
  dy: number;
  station: string | null;
}
interface JMove {
  from: number;
  to: number;
  tph: number[];
  delay: number[];
  rho: number[];
  lines: number[];
  crosses: number[];
}

/** `TrackApi.junction_info` (T-031) in objects, with the station each edge end leads to. */
function parseJunction(d: Float64Array): { ports: JPort[]; moves: JMove[] } {
  const ports: JPort[] = [];
  let i = 1;
  for (let k = 0; k < d[0]; k++, i += 4) {
    const [edge, end, dx, dy] = [d[i], d[i + 1], d[i + 2], d[i + 3]];
    ports.push({ edge, end, dx, dy, station: stationTowards(edge, end) });
  }
  const moves: JMove[] = [];
  const nm = d[i++] ?? 0;
  for (let k = 0; k < nm; k++) {
    const m: JMove = { from: d[i], to: d[i + 1], tph: [d[i + 2], d[i + 3], d[i + 4]], delay: [d[i + 5], d[i + 6], d[i + 7]], rho: [d[i + 8], d[i + 9], d[i + 10]], lines: [], crosses: [] };
    i += 11;
    const nl = d[i++];
    for (let j = 0; j < nl; j++) m.lines.push(d[i++]);
    const nc = d[i++];
    for (let j = 0; j < nc; j++) m.crosses.push(d[i++]);
    moves.push(m);
  }
  return { ports, moves };
}

/** A name for each end, no two alike: the station it leads to, else its direction, then whatever tells
 * same-named ends apart. Made while rendering, so an open card follows the language. */
function portNames(ports: JPort[]): string[] {
  const names = ports.map((p) => p.station ?? compassWord(p.dx, p.dy));
  const which = (i: number, w: string) => t("junctionInspector.endWhich", { name: names[i], which: w });
  const out = [...names];
  const same = new Map<string, number[]>();
  names.forEach((n, i) => same.set(n, [...(same.get(n) ?? []), i]));
  for (const group of same.values()) {
    if (group.length < 2) continue;
    const station = group.every((i) => ports[i].station !== null);
    if (station && new Set(group.map((i) => compass(ports[i].dx, ports[i].dy))).size === group.length) {
      for (const i of group) out[i] = which(i, compassWord(ports[i].dx, ports[i].dy));
      continue;
    }
    // ends running east to west lie north to south of each other: order them that way, else west to east
    const eastWest = group.reduce((a, i) => a + Math.abs(ports[i].dx) - Math.abs(ports[i].dy), 0) >= 0;
    group.sort((a, b) => (eastWest ? ports[b].dy - ports[a].dy : ports[a].dx - ports[b].dx));
    group.forEach((i, k) => {
      if (group.length > 3) out[i] = station ? which(i, tNumber(k + 1)) : t("junctionInspector.endNumber", { name: names[i], number: tNumber(k + 1) });
      else {
        const side = k === 0 ? (eastWest ? "north" : "west") : k === group.length - 1 ? (eastWest ? "south" : "east") : "middle";
        out[i] = which(i, t("junctionInspector.side", { side }));
      }
    });
  }
  return out;
}

/** The junction from above: each track leaving it, and the moves as curves through the middle,
 * in the first line's colour; a move that crosses another is drawn thicker. */
function JunctionMap({ ports, moves, colourOf, tip }: { ports: JPort[]; moves: JMove[]; colourOf: (line: number) => string; tip: (m: JMove) => string }) {
  const R = 46, c = 56;
  // one curve per way through, though the list splits a way by what its lines wait for
  const ways: JMove[] = [];
  for (const m of moves) {
    const way = ways.find((x) => x.from === m.from && x.to === m.to);
    if (!way) ways.push({ ...m });
    else (way.tph = way.tph.map((v, k) => v + m.tph[k])), (way.crosses = [...way.crosses, ...m.crosses]);
  }
  // Branches leave almost along the main line; spread close ends to at least 30 degrees apart so
  // each can be told apart (a diagram, not a map).
  const ang = ports.map((p) => Math.atan2(p.dy, p.dx));
  const MIN = Math.PI / 6;
  for (let pass = 0; pass < 4; pass++)
    for (let i = 0; i < ang.length; i++)
      for (let j = i + 1; j < ang.length; j++) {
        let d = ang[j] - ang[i];
        d = Math.atan2(Math.sin(d), Math.cos(d));
        if (Math.abs(d) < MIN) {
          const push = (MIN - Math.abs(d)) / 2 * (d >= 0 ? 1 : -1);
          ang[i] -= push;
          ang[j] += push;
        }
      }
  const end = (p: JPort): [number, number] => {
    const a = ang[ports.indexOf(p)];
    return [c + Math.cos(a) * R, c - Math.sin(a) * R];
  };
  return (
    <svg class="junction-map" width={c * 2} height={c * 2} viewBox={`0 0 ${c * 2} ${c * 2}`}>
      {ports.map((p) => {
        const [x, y] = end(p);
        return <line x1={c} y1={c} x2={x} y2={y} stroke="var(--muted)" stroke-opacity="0.3" stroke-width="7" stroke-linecap="round" />;
      })}
      {ways.map((m) => {
        const [x1, y1] = end(ports[m.from]);
        const [x2, y2] = end(ports[m.to]);
        return <path d={`M${x1},${y1} Q${c},${c} ${x2},${y2}`} fill="none" stroke={colourOf(m.lines[0])} stroke-width={m.crosses.length ? 3 : 1.5} data-tip={tip(m)} />;
      })}
      <circle cx={c} cy={c} r="3" fill="var(--text)" />
    </svg>
  );
}

export function JunctionInspector({ node }: { node: number }) {
  const w = world.value;
  const info = useClockQuery({ what: "junction", node }, [node, w?.version], parseJunction);
  const price = useClockQuery({ what: "flyover", node }, [node, w?.version], (d) => d[0]);
  const demand = clock.demand.value;
  const lev = DEMAND_INDEX[demand];
  const n = w?.nodes.get(node);
  if (!w || !n) return null;
  const built = n.builtPorts >= 3;
  const movePlan = movePlanRootForNodes(w.movePlan, [node]);
  const setFlying = async (flying: boolean) => {
    const a = await edit({ op: "flying", node, flying });
    if (a.ok && flying) say(a.charge > 0 ? t("junctionInspector.built", { price: money(a.charge * 1e6) }) : t("junctionInspector.planned"));
  };
  const lineOf = linesByNum(w);
  const colourOf = (id: number) => lineOf.get(id)?.colour ?? "#888888";
  const moves = info?.moves ?? [];
  const names = info ? portNames(info.ports) : [];
  const label = (m: JMove) => t("junctionInspector.route", { from: names[m.from], to: names[m.to] });
  const demandWord = t("inspector.demand", { demand });
  const worst = moves.reduce((a, m) => Math.max(a, m.rho[lev]), 0);
  const crossing = moves.some((m) => m.crosses.length);
  // The waiting a flyover saves: a flying junction has no crossing paths, so all the waiting at
  // the junction goes (SPEC 6.2). Per train through it, at the demand level in force.
  const trains = moves.reduce((a, m) => a + m.tph[lev], 0);
  const waitPerHour = moves.reduce((a, m) => a + m.tph[lev] * m.delay[lev], 0);
  const perTrain = trains > 0 ? waitPerHour / trains : 0;
  return (
    <>
      <div class="title">
        <span class="name">{t("junctionInspector.title")}</span>
      </div>
      <div class="sub muted">
        {t("junctionInspector.level", { level: levelLabel(n.level), flying: !!n.flying })}
      </div>
      {n.flying ? (!built && (
        <Actions>
          <span />
          <button class="btn text" onClick={() => setFlying(false)}>
            {t("junctionInspector.remove")}
          </button>
        </Actions>
      )) : (
        <Actions>
          <span class="muted small">{built ? t("junctionInspector.paidAtOnce") : t("junctionInspector.addedToBlueprint")}</span>
          <button class="btn text" data-tip={t("junctionInspector.flyoverTip")} onClick={() => setFlying(true)}>
            {built ? t("junctionInspector.construct") : t("junctionInspector.add")}
          </button>
        </Actions>
      )}
      <Built built={built} />
      {movePlan && <MovePlanActions root={movePlan.root} />}
      {!n.flying && (
        <>
          <p class="note muted">{crossing ? t("junctionInspector.wait") : t("junctionInspector.noCross")}</p>
          <ul class="rows">
            <Row label={t("junctionInspector.price")}>{price === null ? "" : money(price * 1e6)}</Row>
            <Row label={t("junctionInspector.saves")}>{perTrain >= 1 ? t("junctionInspector.savesFigure", { time: duration(perTrain), demand: demandWord }) : t("junctionInspector.none")}</Row>
          </ul>
        </>
      )}
      {info && moves.length > 0 && (
        <>
          <JunctionMap ports={info.ports} moves={moves} colourOf={colourOf}
            tip={(m) => t("junctionInspector.moveTip", { route: label(m), count: Math.round(m.tph[lev]), demand: demandWord, crosses: m.crosses.length > 0 })} />
          <div class="h">
            {t("junctionInspector.routes")}<span class="right muted small">{t("junctionInspector.routesCols")}</span>
          </div>
          <ul class="rows moves">
            {moves.map((m) => (
              <li>
                <span class="grow what">
                  <span>
                    <span class="bullets">{sortLines(m.lines.flatMap((id) => lineOf.get(id) ?? [])).map((l) => <Chip line={l} size="sm" />)}</span> {label(m)}
                  </span>
                  {m.crosses.length > 0 && <span class="muted small">{t("junctionInspector.crosses", { list: tSeries([...new Set(m.crosses.map((k) => label(moves[k])))]) })}</span>}
                </span>
                <span class="val num">{Math.round(m.tph[lev])}</span>
                <span class="val num w-num">{m.delay[lev] > 0 ? "+" + duration(m.delay[lev]) : ""}</span>
              </li>
            ))}
          </ul>
          {crossing && (
            <ul class="rows">
              <Row label={t("junctionInspector.busiest")}>{t("junctionInspector.capacity", { pct: pctWhole(worst) })}</Row>
            </ul>
          )}
        </>
      )}
      {info && moves.length === 0 && <p class="note muted">{t("junctionInspector.noLine")}</p>}
    </>
  );
}
