// docs/ui-demand-views.md "Isochrone map": a call for a picture always settles, whatever its worker does
import "../game/testBrowser";
import type { TravelDrawIn } from "../workers/travelDraw.worker";
const { travelKey } = await import("../workers/commutersProtocol");
const { drawTravel, endTravelDraw } = await import("./travelDraw");
const { mercator } = await import("./shadeMesh");
const { travelDrawings } = await import("./travelPicture");

function check(ok: boolean, message: string) {
  if (!ok) throw new Error(message);
}

let refuse = "";
class StandIn {
  static all: StandIn[] = [];
  onmessage: ((e: { data: unknown }) => void) | null = null;
  onerror: ((e: { message: string }) => void) | null = null;
  onmessageerror: (() => void) | null = null;
  asked: TravelDrawIn[] = [];
  ended = false;
  constructor() {
    if (refuse === "start") throw new Error(refuse);
    StandIn.all.push(this);
  }
  postMessage(m: TravelDrawIn) {
    if (refuse === "send") throw new Error(refuse);
    this.asked.push(structuredClone(m));
  }
  terminate() { this.ended = true; }
  answer() {
    const { id, kind, job } = this.asked.shift()!;
    this.onmessage?.({ data: { id, drawn: kind === "picture" ? travelDrawings.picture(job) : travelDrawings.edge(job) } });
  }
}
(globalThis as { Worker?: unknown }).Worker = StandIn;
const warn = console.warn;
console.warn = () => {};

// one cell in Cairo, in the middle of a box of about 1 km
const [x, y] = mercator(31.31702, 29.98668), half = 1.5e-5;
const box = { W: 60, H: 60, x0: x - half, x1: x + half, y0: y - half, y1: y + half };
const row = Float64Array.of(31.31702, 29.98668, 40, travelKey(0x893e628ccc3ffffn));
const job = { box, res: 9, cell: 10, parts: [row], answers: [row] };
const right = travelDrawings.picture(job);
check(right.areas.some(Boolean) && right.times[1] === 40, "The job has a cell to draw");
const ask = () => drawTravel("picture", job);
const same = (drawn: Awaited<ReturnType<typeof ask>>, message: string) =>
  check(!!drawn && drawn.pixels.every((v, i) => v === right.pixels[i]) && drawn.areas.every((v, i) => v === right.areas[i]), message);

const first = ask(), second = ask(), [worker] = StandIn.all;
check(StandIn.all.length === 1, "One worker for every call");
worker.answer();
same(await first, "The worker's picture comes back");
endTravelDraw();
check(worker.ended && await second === undefined, "Closing the map settles a waiting call");
check(!worker.onmessage && !worker.onerror && !worker.onmessageerror, "An ended worker is no longer listened to");

const again = ask(), next = StandIn.all[1];
next.answer();
same(await again, "Opening again starts another worker");
const dead = [ask(), ask()];
next.onerror!({ message: "stopped" });
for (const call of dead) same(await call, "A dead worker's pictures are made on the page");
same(await ask(), "So are the later ones");
check(StandIn.all.length === 2 && next.ended, "No other worker until the map is opened again");

for (const how of ["start", "send"]) {
  endTravelDraw();
  refuse = how;
  same(await ask(), "The page draws when the worker refuses to " + how);
}
endTravelDraw();
refuse = "";
const unread = ask();
StandIn.all[StandIn.all.length - 1].onmessageerror!();
same(await unread, "The page draws when a reply cannot be read");
console.warn = warn;
