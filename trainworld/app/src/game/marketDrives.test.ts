// docs/demand-market.md "Routed drives": the table is searched in its own bytes, whatever order a list came in
import "./testBrowser";
const { CITIES } = await import("./cities");
const { driveOf, leastDriveRatio, loadMarketRows, RULE_DRIVE, setMarketDrives } = await import("./marketRule");

function check(ok: boolean, message: string) {
  if (!ok) throw new Error(message);
}

const zones = CITIES.slice(0, 4), [a, b, c, d] = zones.map((z) => z.place);
const text = new TextEncoder(), out = [...text.encode("TWD1"), zones.length, 0, 0, 0];
for (const { id } of zones) out.push(id.length, ...text.encode(id));
out.push(3, 0, 0, 0, 0, 0, 0, 0);
// the first zone's list, its later zones out of order: [other zone, rt, rk], each ratio e^(byte/64)
out.push(3, 0, 64, 0, 1, 0, -64 & 255, 32, 2, 0, 0, 64);
// one ferry, on the pair written second (the first zone with the second)
out.push(1, 0, 0, 0, 1, 0, 0, 0, 80, 0, 2);
const bytes = Uint8Array.from(out), asGiven = bytes.slice();
setMarketDrives(bytes);

const ratio = (q: number) => Math.fround(Math.exp(q / 64));
const is = (x: number, y: number, rt: number, rk: number, ferryKm = 0, ferries = 0) => {
  for (const got of [driveOf(x, y), driveOf(y, x)])
    check(got.rt === ratio(rt) && got.rk === ratio(rk) && got.ferryKm === ferryKm && got.ferries === ferries,
      `drive ${x}-${y}: ${JSON.stringify(got)}`);
};
is(a, b, -64, 32, 80, 2);
is(a, c, 0, 64);
is(a, d, 64, 0);
check(driveOf(b, c) === RULE_DRIVE && driveOf(a, a) === RULE_DRIVE, "a pair the table doesn't hold is the rule's");
check(leastDriveRatio(a) === ratio(-64) && leastDriveRatio(c) === 1, "the least ratio of a place's drives");
check(bytes.every((x, i) => x === asGiven[i]), "the caller's bytes are left as they were");
setMarketDrives(null);
check(driveOf(a, b) === RULE_DRIVE, "no table: the rule's drive");

// a list naming an earlier zone: the load answers false, and the next one fetches again
const tail = new Array(4 + 8 * zones.length + 36).fill(0);
const head = out.slice(0, out.length - 11 - 12 - 8);
const table = (other: number) => Uint8Array.from([...head, 0, 0, 1, 0, 0, 0, 0, 0, other, 0, 0, 0, 0, 0, 0, 0, ...tail]);
let served = table(0);
globalThis.fetch = async (url) => new Response(String(url).endsWith("market-drives.bin") ? served : "{}");
check((await loadMarketRows()) === false, "a bad table fails the load");
served = table(2);
check((await loadMarketRows()) === true, "the load is tried again");
