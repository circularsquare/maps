import type { CityId } from "../game/cities";
import { demandRecovered, figuresHole } from "../game/crashCount";
import type { FromDemand, ToDemand } from "./demandProtocol";
import { periodsOfWorker } from "./demandPack";
import { postAttractions } from "./demandAttractions";
import { demandMaxMemory } from "./deviceMemory";

export const FOCUS_MAX_ZONES = 3;

export interface FocusHooks {
  message(msg: FromDemand): void;
  opened(id: CityId): void;
  failed(why: string): void;
}

type Pack = { id: CityId; header: string; bin: ArrayBuffer; level?: number };

/** The viewed zone can finish while the main pool works on the rest of the network.
 * One worker handles all periods and queries to avoid keeping extra copies of each zone. */
export class FocusPool {
  readonly worker = new Worker(new URL("./demand.worker.ts", import.meta.url), { type: "module" });
  readonly open: CityId[] = [];
  private readonly opening = new Set<CityId>();
  private ended = false;

  constructor(private hooks: FocusHooks, view: ToDemand) {
    const w = this.worker;
    w.onmessage = (e: MessageEvent<FromDemand>) => this.receive(e.data);
    w.onerror = (e) => this.fail(`focus worker 0: ${e.message}`); // i18n-ignore
    w.postMessage({ kind: "init", packs: [], periods: periodsOfWorker(0, 1), aux: false, warmEveryday: false, maxMemory: demandMaxMemory(false), attractionsFollow: true } satisfies ToDemand);
    postAttractions(w);
    w.postMessage(view);
  }

  get alive() { return !this.ended; }
  holds(id: CityId) { return this.open.includes(id) || this.opening.has(id); }

  post(pack: Pack) {
    if (this.ended || this.holds(pack.id)) return;
    this.opening.add(pack.id);
    this.worker.postMessage({ kind: "open", packs: [pack], first: true } satisfies ToDemand, [pack.bin]);
    // the oldest zone beyond the cap goes (its figures stay shown; questions about it go to the main pool)
    while (this.open.length + this.opening.size > FOCUS_MAX_ZONES && this.open.length) this.close(this.open[0]);
  }

  close(id: CityId) {
    const k = this.open.indexOf(id);
    if (k >= 0) this.open.splice(k, 1);
    this.opening.delete(id);
    this.send({ kind: "close", ids: [id] });
  }

  send(msg: ToDemand) {
    if (!this.ended) this.worker.postMessage(msg);
  }

  go(version: number, round: number) {
    this.send({ kind: "go", version, round, group: 0 });
  }

  end() {
    if (this.ended) return;
    this.ended = true;
    this.worker.terminate();
  }

  private fail(why: string) {
    if (this.ended) return;
    this.end();
    this.hooks.failed(why);
  }

  private receive(msg: FromDemand) {
    if (this.ended) return;
    if (msg.kind === "recovered") { demandRecovered.value = msg.line; return; }
    if (msg.kind === "failed" || msg.kind === "dead") return this.fail(`focus worker 0: ${msg.error}`); // i18n-ignore
    // T-7606: the main pool's solve gives these zones their figures
    if (msg.kind === "result" && msg.hole) { figuresHole(msg.hole, "side pool ended"); return this.fail(`focus worker 0: ${msg.hole}`); } // i18n-ignore
    if (msg.kind === "opened") {
      for (const r of msg.rejected ?? []) if (!r.market) return this.fail(`focus worker 0: ${r.id} did not open`); // i18n-ignore
      for (const id of Object.keys(msg.cityInfo) as CityId[]) {
        if (!this.opening.delete(id)) continue;
        this.open.push(id);
        this.hooks.opened(id);
      }
      return;
    }
    if (msg.kind === "ready" || msg.kind === "closed" || msg.kind === "packOpened" || msg.kind === "plan" || msg.kind === "loads") return;
    this.hooks.message(msg);
  }
}
