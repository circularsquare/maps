// The page's side of workers/travelDraw.worker.ts.
import { timed } from "../game/stepTimes";
import type { TravelDrawIn, TravelDrawOut } from "../workers/travelDraw.worker";
import { travelDrawings, type TravelDrawing } from "./travelPicture";

type Job<K extends TravelDrawing> = Parameters<(typeof travelDrawings)[K]>[0];
type Drawn<K extends TravelDrawing> = ReturnType<(typeof travelDrawings)[K]>;

/** null: it cannot run, until the map is opened again */
let worker: Worker | null | undefined;
let asked = 0;
const waiting = new Map<number, { here: () => void; done: (drawn: never) => void; ended: () => void }>();

function stop(next: null | undefined) {
  // a reply already on its way must not reach a later worker's calls
  if (worker) worker.onmessage = worker.onerror = worker.onmessageerror = null;
  worker?.terminate();
  worker = next;
  const calls = [...waiting.values()];
  waiting.clear();
  return calls;
}

function failed(why: unknown) {
  console.warn("Isochrone worker unavailable", why);
  for (const call of stop(null)) call.here();
}

function start() {
  worker = new Worker(new URL("../workers/travelDraw.worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = ({ data: { id, drawn } }: MessageEvent<TravelDrawOut>) => {
    const call = waiting.get(id);
    waiting.delete(id);
    call?.done(drawn as never);
  };
  worker.onerror = e => failed(e.message);
  worker.onmessageerror = () => failed("unreadable reply");
}

/** Draws in the worker, or here if it cannot run. Always settles: undefined once the map has closed. What is handed in stays the page's. */
export function drawTravel<K extends TravelDrawing>(kind: K, job: Job<K>): Promise<Drawn<K> | undefined> {
  return new Promise((done, fail) => {
    const id = ++asked;
    const here = () => {
      try {
        done((travelDrawings[kind] as (job: Job<K>) => Drawn<K>)(job));
      } catch (error) {
        fail(error);
      }
    };
    if (worker === null) return here();
    waiting.set(id, { here, done, ended: () => done(undefined) });
    try {
      if (!worker) start();
      timed("travelDraw.send", () => worker!.postMessage({ id, kind, job } as TravelDrawIn));
    } catch (error) {
      failed(error);
    }
  });
}

export function endTravelDraw() {
  for (const call of stop(undefined)) call.ended();
}
