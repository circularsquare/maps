// The ferry tool's questions to its water worker (T-2192): where a click by the water puts a port, what is
// under the pointer, and a line's route in the F1 -> F2 format (notes/T-2177.md). The tiles come from the
// basemap's own tile server, the template read from the style as the bus tool reads it.

import type { Map as MlMap } from "maplibre-gl";
import { roadTileTemplate } from "../map/busRoads";
import { runOn, type LegStats, type LineRoute, type LinePoint, type LonLat, type PortSnap } from "./route";
import { lonHome } from "../game/frame";
import { noteStaleBuild } from "../game/staleBuild";
import type { FerryIn, FerryOut } from "../workers/ferryWater.worker";

export type { LineRoute, LinePoint, LonLat, PortSnap, Refusal } from "./route";
export { KIND_PORT, KIND_ROUTE, KIND_WAYPOINT } from "./route";

type Waiting = (m: FerryOut) => void;

export class FerryWater {
  private worker: Worker | null = null;
  private next = 1;
  private waiting = new Map<number, Waiting>();

  constructor(private map: MlMap) {}

  private start(): Worker {
    if (this.worker) return this.worker;
    const w = new Worker(new URL("../workers/ferryWater.worker.ts", import.meta.url), { type: "module" });
    w.addEventListener("error", (e) => { if (!e.message) noteStaleBuild(); }); // no message: its script did not load
    w.onmessage = (e: MessageEvent<FerryOut>) => {
      const f = this.waiting.get(e.data.id);
      this.waiting.delete(e.data.id);
      f?.(e.data);
    };
    this.worker = w;
    void this.sendTemplate(w);
    return w;
  }

  /** The basemap's tile address, asked again until the style has it (T-3127: asked once, a style not yet loaded
   * left the worker waiting for ever, and the port tag never appeared). */
  private async sendTemplate(w: Worker) {
    for (let tries = 0; this.worker === w && tries < 240; tries++) {
      const url = await roadTileTemplate(this.map);
      if (url) return void w.postMessage({ kind: "template", url } satisfies FerryIn);
      await new Promise((res) => setTimeout(res, 500));
    }
  }

  private ask(m: FerryIn & { id: number }): Promise<FerryOut> {
    const w = this.start();
    return new Promise((res) => {
      // a point or a click never waits for ever (T-3127); lines can take long, so only the quick asks time out
      const timer = m.kind === "line" ? 0 : window.setTimeout(() => {
        if (this.waiting.delete(m.id)) res({ kind: "dropped", id: m.id });
      }, 40000);
      this.waiting.set(m.id, (o) => {
        clearTimeout(timer);
        res(o);
      });
      w.postMessage(m);
    });
  }

  /** A port for a click on land by the water: its landing and berth, or why not. */
  async port(at: LonLat, reach?: number): Promise<PortSnap | null> {
    const m = await this.ask({ kind: "port", id: this.next++, at, reach });
    if (m.kind !== "port") return null;
    const home = ([lon, lat]: LonLat): LonLat => [lonHome(lon), lat];
    return m.snap.ok ? { ...m.snap, landing: home(m.snap.landing), berth: home(m.snap.berth) } : m.snap;
  }

  /** What is under a point: water, or land a port could go on. Null while the tiles fail. */
  async probe(at: LonLat): Promise<{ water: boolean; shore: boolean } | null> {
    const m = await this.ask({ kind: "probe", id: this.next++, at });
    return m.kind === "probe" ? m.probe : null;
  }

  /** A line's route through its ports' berths and waypoints in order. A newer request with the same `key`
   * (a drag) drops an older one still waiting: it answers null. */
  async line(points: LinePoint[], key?: string): Promise<{ route: LineRoute; stats: (LegStats | null)[]; ms: number } | null> {
    const m = await this.ask({ kind: "line", id: this.next++, points: runOn(points), key });
    if (m.kind !== "line") return null;
    return { ...m, route: { ...m.route, ll: m.route.ll.map((v, i) => (i % 2 ? v : lonHome(v))) } };
  }

  dispose() {
    this.worker?.terminate();
    this.worker = null;
    for (const f of this.waiting.values()) f({ kind: "dropped", id: 0 });
    this.waiting.clear();
  }
}
