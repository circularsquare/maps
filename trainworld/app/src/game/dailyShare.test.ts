// docs/ui-windows.md "Community", the daily update: it only ever replaces the share it was turned on for, as the server
// lists it just before sending, and never makes a share.
import type { ShareRow } from "./community";
import type { DailyDeps, Mine } from "./dailyShare";

function ok(v: unknown, why = "failed") { if (!v) throw new Error(why); }
const same = (a: unknown, b: unknown, why = "") => ok(JSON.stringify(a) === JSON.stringify(b), `${why} got ${JSON.stringify(a)}`);

const stored = new Map<string, string>();
Object.defineProperty(globalThis, "localStorage", { configurable: true, value: {
  getItem: (k: string) => stored.get(k) ?? null, setItem: (k: string, v: string) => void stored.set(k, v),
} });
const { dailyOn, dropShare, runDaily, setDaily } = await import("./dailyShare");

const hours = (n: number) => n * 3_600_000;
const row = (over: Partial<ShareRow> = {}): ShareRow => ({
  id: "aaaaaaaa", rev: 3, name: "n", city: "c", points: 1, lines: 1, stations: 2, day: 1, likes: 1, at: (Date.now() - hours(25)) / 1000,
  title: "T", copy: true, game: "g", ...over,
});

interface Play { reads?: (Mine | null)[]; edit?: number | null; answer?: string; leaveAt?: number; throwAt?: "make" | "send" }
/** one look with made-up lists and steps; `leaveAt`: the player comes back after that many of the drawing's steps */
async function look({ reads = [{ rows: [row()], left: 3 }], edit = 200, answer = "aaaaaaaa", leaveAt, throwAt }: Play = {}) {
  stored.clear();
  setDaily("g", { share: "aaaaaaaa", edit: 100 });
  const log: string[] = [];
  let away = true, n = 0;
  const deps: DailyDeps = {
    wanted: () => away,
    editedAt: async () => edit,
    read: async () => reads[Math.min(n++, reads.length - 1)],
    make: async (_row, wanted) => {
      for (let step = 1; step <= 3; step++) {
        if (throwAt === "make") throw new Error("draw");
        log.push("step");
        if (step === leaveAt) away = false;
        if (!wanted()) throw new Error("back");
      }
      return async () => { if (throwAt === "send") throw new Error("net"); log.push("send"); return answer; };
    },
    remove: async (id) => void log.push(`remove ${id}`),
    // (answers a turn later, as the server's list does)
    refresh: async () => { await new Promise((r) => setTimeout(r)); log.push("refresh"); },
    hold: async (upload) => { await upload(); log.push("released"); },
  };
  const next = await runDaily("g", deps);
  return { log, next, on: dailyOn("g", "aaaaaaaa"), entry: JSON.parse(stored.get("tw.community.daily")!).g };
}
const sent = (r: { log: string[] }) => r.log.includes("send");

{
  const r = await look();
  // the list is read again before a waiting stop goes
  same(r.log.slice(-3), ["send", "refresh", "released"]);
  same(r.entry, { share: "aaaaaaaa", edit: 200 });
}

// nothing to send
stored.clear();
same(await runDaily("g", {} as DailyDeps), 0, "no entry");
for (const [why, play] of Object.entries<Play>({
  "no change": { edit: 100 }, "no edit time": { edit: 0 }, "edit unread": { edit: null },
  "under a day": { reads: [{ rows: [row({ at: (Date.now() - hours(23)) / 1000 })], left: 3 }] },
  "hidden": { reads: [{ rows: [row({ hidden: true })], left: 3 }] },
  "one share left": { reads: [{ rows: [row()], left: 1 }] },
  "shares left unknown": { reads: [{ rows: [row()], left: null }] },
  "failed read": { reads: [null] },
  "no row": { reads: [{ rows: [], left: 3 }] },
})) {
  const r = await look(play);
  same(r.log, [], why);
  same(r.entry, { share: "aaaaaaaa", edit: 100 }, why);
}
{
  const at = (Date.now() - hours(23)) / 1000;
  same((await look({ reads: [{ rows: [row({ at })], left: 3 }] })).next, at * 1000 + hours(24), "looks again at a day old");
}

// changed by the second read
for (const [why, second] of Object.entries<Mine | null>({
  "gone": { rows: [], left: 3 }, "title": { rows: [row({ title: "U" })], left: 3 }, "rev": { rows: [row({ rev: 4 })], left: 3 },
  "copy tick": { rows: [row({ copy: false })], left: 3 }, "hidden": { rows: [row({ hidden: true })], left: 3 },
  "one share left": { rows: [row()], left: 1 }, "failed read": null,
})) ok(!sent(await look({ reads: [{ rows: [row()], left: 3 }, second] })), why);

{
  const r = await look({ answer: "bbbbbbbb" });
  same(r.log.slice(-4), ["send", "remove bbbbbbbb", "refresh", "released"]);
  same(r.entry, undefined, "the entry goes");
}
{
  const r = await look({ leaveAt: 2 });
  same(r.log, ["step", "step"], "the player back stops it between steps");
  ok(r.next > Date.now() + hours(0.9));
}
for (const throwAt of ["make", "send"] as const) {
  const r = await look({ throwAt });
  ok(!sent(r));
  same(r.entry, { share: "aaaaaaaa", edit: 100 }, `a failed ${throwAt} leaves the entry`);
  ok(r.next > Date.now() + hours(0.9));
}

setDaily("h", { share: "cccccccc", edit: 1 });
dropShare("aaaaaaaa");
ok(!dailyOn("g", "aaaaaaaa") && dailyOn("h", "cccccccc"), "a share taken down takes its tick");

console.log("dailyShare: ok");
