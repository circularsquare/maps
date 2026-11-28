// T-4083: the connections made from bus stops (game/busConnections.ts) as a panel lists them, under "Connections": in a bus
// stop's panel with Add connection, and in a station's under its passages. Also the bus stop panel's helpers for places.

import { t } from "../../i18n";
import { busPlaceOf, type BusPlace } from "../../game/busLinks";
import { connectionsOf, keepStops, placeKeeps, stationConnections, type Connection } from "../../game/busConnections";
import { LINK_MAX_M } from "../../game/complexes";
import { length, roughDistance } from "../../game/format";
import { cancelLink, disconnect, fromBusStop, linking, startConnect } from "../../game/links";
import type { LineInput, WorldView } from "../../game/types";
import { selection } from "../../game/ui";
import { linesById, stationsById, stopLabel } from "../../game/world";
import { live } from "../../map/live";
import { mobileDevice } from "../../workers/deviceMemory";
import { Actions, Chip } from "../widgets";

/** The lines at a place in line order, a hidden twin as the line it runs for (T-3333). */
export function placeLines(w: WorldView, pl: BusPlace): LineInput[] {
  const byId = linesById(w), out: LineInput[] = [];
  for (const id of pl.lines) {
    const l = byId.get(id), shown = l?.twinOf ? byId.get(l.twinOf) : l;
    if (shown && !out.includes(shown)) out.push(shown);
  }
  return out;
}

/** A place's name: its train station's, else its first stop's. */
export function placeName(w: WorldView, pl: BusPlace): string {
  const st = pl.stations.length ? stationsById(w).get(pl.stations[0]) : undefined;
  return stopLabel(w, st?.id ?? String(pl.stops[0]?.id));
}

/** Open a place a walk away: its train station's panel, else its first plain stop's. */
export function openPlace(pl: BusPlace | null, stations: string[]) {
  const plain = pl?.stops.find((s) => s.station < 0);
  if (stations.length) selection.value = { kind: "station", station: stations[0] };
  else if (plain) selection.value = { kind: "busStop", stop: String(plain.id), at: [plain.lng, plain.lat] };
  live.overlay?.invalidate();
}

/** The lines stopping at a train station, by id. */
export function linesAtStation(w: WorldView, id: string): string[] {
  return w.save.lines.filter((l) => l.stops.includes(id)).map((l) => l.id);
}

/** A train station's lines as a place's, for its chips. */
const stationLines = (w: WorldView, id: string) => placeLines(w, { stops: [], stations: [id], lines: linesAtStation(w, id), walks: [] });

/** One end of a connection as a row shows it: its name, its lines, and the panel a click opens. */
interface End { name: string; lines: LineInput[]; open: () => void }

/** The kept stop's end: the place of the nearest stop it holds, or a plain "Bus stop" while no line stops there. */
function keepEnd(w: WorldView, stops: Connection["stops"]): End {
  const s = stops[0]?.stop, pl = s ? busPlaceOf(w, s.id) : null;
  return pl ? { name: placeName(w, pl), lines: placeLines(w, pl), open: () => openPlace(pl, pl.stations) } : { name: t("world.busStop"), lines: [], open: () => {} };
}

/** A connection's far end, seen from its kept stop. */
function farEnd(w: WorldView, c: Connection): End {
  if (c.station) {
    const id = c.station.id;
    return { name: stopLabel(w, id), lines: stationLines(w, id), open: () => openPlace(null, [id]) };
  }
  return keepEnd(w, c.stops);
}

function Rows({ rows }: { rows: { c: Connection; shown: End; near: End }[] }) {
  if (!rows.length) return null;
  return (
    <>
      <div class="h">{t("busConnections.heading")}</div>
      <ul class="rows pick">
        {rows.map(({ c, shown, near }) => {
          const seen = new Set<string>(), chips = shown.lines.filter((l) => !seen.has(l.name) && !!seen.add(l.name));
          return (
            <li onClick={shown.open}>
              <span class="grow chip-line">
                <span>{shown.name}</span>
                <span class="bullets">{chips.slice(0, 6).map((l) => <Chip line={l} size="sm" />)}</span>
              </span>
              <span class="val">{length(Math.max(10, Math.round(c.m / 10) * 10))}</span>
              <button class="btn text" onClick={(e) => { e.stopPropagation(); void disconnect(c, near.name, shown.name); }}>{t("stationInspector.removeLink")}</button>
            </li>
          );
        })}
      </ul>
    </>
  );
}

/** The bus stop panel's connections, and Add connection, which starts the pick (game/links.ts `connectPicked`). */
export function BusStopConnections({ w, pl, stop, at }: { w: WorldView; pl: BusPlace; stop: string; at: [number, number] }) {
  const conns = connectionsOf(w, placeKeeps(w, pl));
  const here: End = { name: stopLabel(w, stop), lines: [], open: () => {} };
  const from = linking.value, picking = fromBusStop(from) && from.stop === stop;
  return (
    <>
      <Rows rows={conns.map((c) => ({ c, shown: farEnd(w, c), near: here }))} />
      <Actions>
        <button class={"btn text" + (picking ? " on" : "")} aria-pressed={picking} onClick={() => (picking ? cancelLink() : startConnect(stop, at))}>{t("busConnections.add")}</button>
      </Actions>
      {picking && <p class="muted">{t(mobileDevice() ? "busConnections.pickingTouch" : "busConnections.picking", { distance: roughDistance(LINK_MAX_M) })}</p>}
    </>
  );
}

/** The connections made from bus stops to the stations `members` (a station or its complex). */
export function StationConnections({ w, members }: { w: WorldView; members: string[] }) {
  const rows = stationConnections(w, members).map((c) => {
    const st = c.station!;
    return { c, shown: keepEnd(w, keepStops(w, c.keep.id)), near: { name: stopLabel(w, st.id), lines: [], open: () => {} } };
  });
  return <Rows rows={rows} />;
}
