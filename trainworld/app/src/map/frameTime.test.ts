// docs/architecture.md "Camera and time"
import "../game/testBrowser";

const timeline = { currentTime: 0 as number | null };
Object.assign(document, { timeline, visibilityState: "visible" });
const { startClock, SPEEDS, DEMAND_CAP } = await import("../game/clock");
const { Overlay } = await import("./overlay");

function equal(actual: number, wanted: number) {
  if (Math.abs(actual - wanted) < 1e-8) return;
  throw new Error(`expected ${wanted}, got ${actual}`);
}

let wall = 0;
const original = performance.now;
performance.now = () => wall;
try {
  const clock = startClock(3540);
  const times: number[] = [], record = (t: number) => times.push(t);
  const ov = Object.assign(Object.create(Overlay.prototype), {
    cam: {}, canvas: { width: 20, height: 20 }, drawMs: [], frameGap: [], frames: 0,
    map: { getPixelRatio: () => 1, getZoom: () => 10 },
    gl: { viewport() {}, clearColor() {}, clear() {}, enable() {}, disable() {}, scissor() {}, isContextLost: () => false },
    snap: { canvas: { getContext: () => null }, w: 10, h: 10, zoom: 10, mx: 0, my: 0 },
    options: record, renderer: { net: {}, draw: (_cam: unknown, t: number) => { record(t); wall++; } },
  });
  wall = 100;
  equal(clock.pictureTime(ov), clock.now());
  for (const [stamp, delay] of [[990, 20], [990, 24], [1010, 5]]) {
    timeline.currentTime = stamp;
    wall = stamp + delay;
    ov.draw();
    const expected = 3540 + stamp * SPEEDS[0] / 1000;
    equal(times.length, 3);
    times.splice(0).forEach(t => equal(t, expected));
    equal(clock.pictureTime(ov), expected);
    equal(clock.hour.peek(), Math.floor(expected / 3600));
    equal(clock.now(), 3540 + wall * SPEEDS[0] / 1000);
  }
  ov.drawMain(ov.cam, {}, 123);
  equal(clock.pictureTime(ov), 123);
  timeline.currentTime = null;
  equal(clock.frameTime(), clock.now());

  function change(apply: () => void, rate: number) {
    const before = clock.now();
    apply();
    equal(clock.now(wall - 50), before);
    wall += 1000;
    equal(clock.now(), before + rate);
  }
  change(() => clock.setRunning(false), 0);
  change(() => clock.setRunning(true), SPEEDS[0]);
  SPEEDS.forEach((rate, i) => change(() => clock.setSpeed(i), rate));
  change(() => clock.setMultiple(20), 20 * SPEEDS[0]);
  change(() => clock.setCapped(true), DEMAND_CAP * SPEEDS[0]);
  change(() => clock.setCapped(false), 20 * SPEEDS[0]);
  change(() => clock.stepSpeed(-1), 16 * SPEEDS[0]);
  change(() => clock.setHeld(true), 0);
  clock.set(120);
  equal(clock.now(), 120);
  change(() => clock.setHeld(false), SPEEDS[2]);
  change(() => clock.setHidden(true), 0);
  change(() => clock.setBackground(true), SPEEDS[2]);
  change(() => clock.setHidden(false), SPEEDS[2]);
} finally {
  performance.now = original;
}
