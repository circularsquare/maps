import type { Map as MlMap } from "maplibre-gl";
import { busPlaceOf } from "../game/busLinks";
import { metresBetween } from "../game/frame";
import { whenGameReady } from "../game/loading";
import { namingZones } from "../game/placeList";
import { KEEP_M, namedBusStops, stationsById, world } from "../game/world";
import type { WorldView } from "../game/types";
import { gameStamp } from "../workers/clockClient";
import type { ClockBus, ToClock } from "../workers/protocol";
import { whenIdle } from "./cellIndex";
import { newStationName, type NamedPoint } from "./stationNames";

type Stop = ClockBus["stops"][number];
type Batch = [number, string][];
type Job = { line: string; bus: ClockBus; stops: Stop[] };

export function startBusNaming(map: MlMap, post: (msg: ToClock) => void) {
  let game = -1, visit: (w: WorldView) => void;
  world.subscribe(w => {
    if (!w) return;
    if (game !== gameStamp.peek()) visit = naming(game = gameStamp.peek());
    visit(w);
  });

  function naming(stamp: number) {
    const live = () => stamp === gameStamp.peek();
    const seen = new WeakSet<ClockBus>(), asked = new Set<number>();
    // A later click can precede the state carrying an earlier answer.
    const answers = new Map<number, string>();
    const backlog: Job[] = [];
    let reserved: Set<string> | undefined, running = false, fresh = Promise.resolve();
    const send = (names: Batch) => {
      if (names.length && live()) post({ kind: "busStopNames", game: stamp, names });
    };

    async function fill({ line, bus, stops }: Job, batch: Batch, old?: Set<string>) {
      const zones = namingZones(stops);
      for (const [i, queued] of stops.entries()) {
        if (old && i && i % 3 === 0) {
          await new Promise<void>(resolve => whenIdle(resolve));
          await fresh;
        }
        const w = world.peek();
        if (!live() || !w) return;
        // Position ids can be reused by another stop while an earlier lookup is pending.
        const current = w.lineStats[line]?.bus;
        const active = current === bus ? queued : current?.stops.find(p => p.mark === queued.mark);
        const s = active ?? queued, route = active ? current! : bus;
        const custom = active && namedBusStops(w), stations = stationsById(w);
        const known = (p: Stop) => p.name || answers.get(p.mark!);
        const near = (p: Stop) => metresBetween(p.lng, p.lat, s.lng, s.lat) <= KEEP_M;
        const taken: NamedPoint[] = [], far = new Set<string>(), shared: string[] = [];
        for (const p of route.stops) {
          if (p.mark === s.mark) continue;
          const typed = custom?.get(String(p.id));
          if (typed) {
            taken.push({ name: typed, lng: p.lng, lat: p.lat });
            if (!near(p)) far.add(typed);
          }
          const name = p.station >= 0 ? stations.get(String(p.station))?.name : known(p);
          if (!name) continue;
          taken.push({ name, lng: p.lng, lat: p.lat });
          if (p.station < 0 && near(p)) shared.push(name);
          else far.add(name);
        }
        for (const p of (active && busPlaceOf(w, active.id)?.stops) ?? []) {
          if (p.station >= 0) continue;
          const other = w.lineStats[p.lineId]?.bus?.stops.find(q => q.id === p.id);
          if (!other || other.mark === s.mark || !near(other)) continue;
          const name = known(other);
          if (name) shared.push(name);
        }
        let name = shared.find(n => !far.has(n));
        if (!name) {
          const choose = await newStationName(map, s.lng, s.lat, null, { routeLL: route.routeLL, zones, old }).catch(() => null);
          if (!live()) return;
          name = choose?.(taken);
        }
        if (name) {
          answers.set(s.mark!, name);
          batch.push([s.mark!, name]);
          if (old && batch.length === 500) send(batch.splice(0));
        }
      }
    }

    async function saved() {
      running = true;
      await whenGameReady();
      if (!live()) return;
      const bounds = map.getBounds();
      const visible = (j: Job) => j.stops.some(s => bounds.contains([s.lng, s.lat]));
      backlog.sort((a, b) => Number(visible(b)) - Number(visible(a)));
      const batch: Batch = [];
      while (backlog.length) {
        await new Promise<void>(resolve => whenIdle(resolve));
        await fresh;
        if (!live()) return;
        reserved ??= new Set(world.peek()?.save.stations.map(s => s.name));
        await fill(backlog.shift()!, batch, reserved);
      }
      send(batch);
      running = false;
    }

    return (w: WorldView) => {
      for (const [line, { bus }] of Object.entries(w.lineStats)) {
        if (!bus || bus.ferry || seen.has(bus)) continue;
        seen.add(bus);
        const now: Stop[] = [], old: Stop[] = [];
        for (const s of bus.stops) {
          if (!s.mark || s.name || asked.has(s.mark)) continue;
          asked.add(s.mark);
          (s.old ? old : now).push(s);
        }
        if (old.length) backlog.push({ line, bus, stops: old });
        if (now.length) fresh = fresh.then(async () => {
          const batch: Batch = [];
          await fill({ line, bus, stops: now }, batch);
          send(batch);
        });
      }
      if (!running && backlog.length) void saved();
    };
  }
}
