// docs/ui-windows.md "Account and leaderboards" (T-8307)
import "./testBrowser";
import { signal } from "@preact/signals";
import type { DayDemand } from "./demand";
const { demandByDay, demandCovered, demandEdit, finalWorld, networkWorld } = await import("./demand");
const { world } = await import("./world");
const { attachDemandFeed, moneyCaughtUp } = await import("./demandFeed");
const { scoreSettled, pointsShown } = await import("./points");

function check(ok: boolean, message: string) {
  if (!ok) throw new Error(message);
}

function onlyLine(status?: "running" | "planned") {
  world.value = {
    version: 1, save: { lines: status ? [{ id: "a" }] : [] }, lineStats: { a: { status } },
  } as unknown as NonNullable<typeof world.value>;
}

networkWorld.value = finalWorld.value = 1;
demandByDay.value = [{ view: { final: true, lines: new Map() }, cities: new Map(), intercity: null } as DayDemand];
onlyLine("running");
// Deliver the feed without leaving a message port open in Node.
globalThis.MessageChannel = class {
  port1 = { onmessage: () => {} };
  port2 = { postMessage: () => queueMicrotask(() => this.port1.onmessage()) };
} as unknown as typeof MessageChannel;
const feed = attachDemandFeed(msg => {
  if (msg.kind === "demandFeed") feed.onWorked({
    kind: "workedFigures", game: msg.game, world: msg.world, seq: msg.seq, inputs: 0,
    points: [], pointsOrder: [], beforeCover: false,
  });
}, signal(1));
await Promise.resolve();
check(moneyCaughtUp.value && scoreSettled.value === "solved", "The running line has settled");
const shown = pointsShown.value;

demandEdit.value = 2;
onlyLine("planned");
check(scoreSettled.value === null && pointsShown.value === shown, "An only line planned by an edit holds its score");
onlyLine("running");
demandCovered(2);
check(scoreSettled.value === "solved", "An edit trips don't need releases points at once");

demandEdit.value = 3;
onlyLine();
demandEdit.value = 4;
networkWorld.value = 3;
demandCovered(3);
finalWorld.value = 3;
check(scoreSettled.value === null, "An earlier edit's network cannot release a later one");
networkWorld.value = 4;
demandCovered(4);
check(scoreSettled.value === null, "Deletion waits for its own final");
finalWorld.value = 4;
check(scoreSettled.value === "idle", "A deleted only line is idle once its network is solved");
