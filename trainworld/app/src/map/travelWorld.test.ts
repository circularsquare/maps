// docs/ui-demand-views.md "Isochrone map", the world behind a pin
import "../game/testBrowser";
const { CITIES, isCity } = await import("../game/cities");
const { carBetween, corridorOf, marketRow, setMarketDrives, setMarketRows } = await import("../game/marketRule");
const { parentIndex } = await import("../workers/commutersProtocol");
const { h3Outline } = await import("./h3Outline");
const { cellId, children, minutesBy, readCells, resolutionFor, unit, waysNear, worldStops } = await import("./travelWorld");

function check(ok: boolean, message: string) {
  if (!ok) throw new Error(message);
}

// 50 places over Europe, every seventh across the sea, half of them with an airport, and a few drives of their own.
let seed = 1;
const random = () => (seed = seed * 48271 % 2147483647) / 2147483647;
const ids = CITIES.slice(0, 50).map(c => c.id), places = CITIES.slice(0, 50).map(c => c.place);
setMarketRows(Object.fromEntries(ids.map((id, i) => [id, {
  place: places[i], lon: -5 + 30 * random(), lat: 40 + 15 * random(), country: i % 5 ? "FR" : "GB", road: i % 7 ? 1 : 2,
  air: i % 2 ? [[i === 7 ? 160.5 : 20 + 60 * random(), places.filter(() => random() < 0.3)]] : [], near: [],
}])) as unknown as Parameters<typeof setMarketRows>[0]);
const text = new TextEncoder(), out: number[] = [...text.encode("TWD1"), 50, 0, 0, 0];
for (const id of ids) out.push(id.length, ...text.encode(id));
for (let i = 0; i < 50; i++) out.push(i < 49 ? 1 : 0, 0);
for (let i = 0; i < 49; i++) out.push(i + 1, 0, Math.round(-20 + 60 * random()) & 255, 0);
out.push(0, 0, 0, 0);
setMarketDrives(Uint8Array.from(out));

function drain<T>(steps: Generator<void, T>) {
  for (;;) {
    const s = steps.next();
    if (s.done) return s.value;
  }
}
const rows = places.map(p => marketRow(p)!), home = rows[1], pin = unit(home.lon, home.lat);
const stops = drain(worldStops(pin, home, rows));
check([...stops.values()].flat().length > 15, "Cities with flights are ways to the pin");
let kept = 0, all = 0;
for (const row of rows) {
  const mid = unit(row.lon, row.lat), lands = stops.get(row.road)!, reach = 60;
  const near = waysNear(row, mid, reach, lands), parking = waysNear(row, mid, reach, lands, 30);
  const own = lands.some(s => s.flies && s.row === row);
  const every = lands.filter(s => !own || !s.flies || s.row === row).flatMap(s => waysNear(row, mid, reach, [s]));
  kept += near.length;
  all += every.length;
  for (let i = 0; i < 40; i++) {
    const angle = 2 * Math.PI * random(), d = reach / 111.3 * random();
    const at = unit(row.lon + d * Math.cos(angle) / Math.cos(row.lat * Math.PI / 180) * 0.99, row.lat + d * Math.sin(angle) * 0.99);
    check(minutesBy(near, at) === minutesBy(every, at), "The short list has the quickest way from anywhere in the city");
    check(minutesBy(parking, at, 30) === minutesBy(every, at, 30), "And with parking at the pin");
  }
}
check(kept < all / 2, "The short lists are short");
check(waysNear(rows[2], pin, 50, []).length === 0 && minutesBy([], pin) === Infinity, "Land with no way to the pin has no time");

const from = rows[3], car = carBetween(from.place, home.place)!;
const [drive] = waysNear(from, unit(from.lon, from.lat), 0, [{ row: home, at: pin, then: 0, flies: false }]);
check(Math.abs(minutesBy([drive], unit(from.lon, from.lat)) - car.driveMin - car.crossings.reduce((s, x) => s + x.min, 0)) < 1e-6,
  "The drive is the trip explorer's");
// Whole pairs, from a city's middle to another's, against the trip explorer's two times for them.
type Row = typeof home;
const middle = (r: Row) => unit(r.lon, r.lat), least = (times: number[]) => times.reduce((a, b) => Math.min(a, b), Infinity);
const byCar = (a: Row, b: Row) => { const c = carBetween(a.place, b.place); return c ? c.driveMin + c.crossings.reduce((s, x) => s + x.min, 0) : Infinity; };
const byPlane = (a: Row, b: Row) => corridorOf(a.place, b.place)?.flight?.min ?? Infinity;
const mapTime = (a: Row, b: Row, all: Row[]) => minutesBy(waysNear(a, middle(a), 0, drain(worldStops(middle(b), b, all)).get(a.road) ?? []), middle(a));
const same = (a: number, b: number) => a === b || Math.abs(a - b) < 1e-6;
/** every pair of `all` where both cities have airports and a flight */
function flown(all: Row[]) {
  const pairs = all.flatMap(a => all.filter(b => a !== b && byPlane(a, b) < Infinity).map(b => ({ a, b })));
  for (const { a, b } of pairs) check(same(mapTime(a, b, all), Math.min(byCar(a, b), byPlane(a, b))), `${a.place} to ${b.place} takes what the trip explorer says`);
  return pairs;
}
const pairs = flown(rows);
check(pairs.some(({ a, b }) => byCar(a, b) < byPlane(a, b)) && pairs.some(({ a, b }) => byCar(a, b) > byPlane(a, b)), "Some pairs drive and some fly");
check(pairs.some(({ a }) => a === rows[7]), "One of them starts 160 minutes from its airport");
// A city without airports drives to or from the middle of one that has them, whose own airport drive comes on top.
const bare = rows[28], beyond = rows[7];
check(!bare.air.length && bare.road !== home.road && bare.road === beyond.road && !rows[14].air.length, "28 is bare, with 7 to fly from and 14 not");
const others = rows.filter(r => r.road === bare.road && r.air.length);
check(same(mapTime(bare, home, rows), least(others.map(o => byCar(bare, o) + byPlane(o, home)))) && mapTime(bare, home, rows) < Infinity, "It flies from another city");
check(same(mapTime(home, bare, rows), least(others.map(o => byPlane(home, o) + byCar(o, bare)))) && mapTime(home, bare, rows) < Infinity, "And to another city");

const fs = "node:fs";
const { readFileSync } = await import(/* @vite-ignore */ fs);
const cells = readCells(readFileSync(new URL("../game/world-cells.bin", import.meta.url)));
const count = [...cells.values()].reduce((n, c) => n + c.length, 0);
check(cells.size > 4000 && count > 250_000 && [...cells.keys()].every(isCity), "The file has the world's cities");
for (const list of cells.values()) for (let i = 0; i < list.length; i++) {
  check(i === 0 || list[i] > list[i - 1], "A city's cells are in order, each once");
  // the only cells that can be pentagons
  if (list[i] % 8 ** 5 === 0) check(children(list[i], 5).every(n => h3Outline(cellId(n, 6)).length > 4), "Every child has an outline");
}
check(children(0, 5).length === 7, "A hexagon has seven children");
check(children(24 * 8 ** 5, 5).length === 6, "The pentagon off Dalian, which the file has, has six");
check(resolutionFor(3) === 9 && resolutionFor(100) === 8 && resolutionFor(2000) === 5 && resolutionFor(20_000) === 3, "Cells grow with the view");

// Real cities: Inverness is 160 minutes from its airport, as are two in China; Kyiv and Alexandria have none.
const real = JSON.parse(readFileSync(new URL("../game/market-rows.json", import.meta.url), "utf8")) as Parameters<typeof setMarketRows>[0];
setMarketRows(real);
setMarketDrives(null);
const named = (id: string) => marketRow(real[id].place)!, inverness = named("hih"), kyiv = named("kyi"), nagoya = named("ngo");
const world = CITIES.flatMap(c => marketRow(c.place) ?? []);
check(inverness.air.every(a => a[0] > 160) && !kyiv.air.length, "The rows still have the cases this tests");
const far = world.filter(r => r.air.length && r.air.every(a => a[0] > 150)).slice(0, 4);
check(flown([inverness, nagoya, ...far]).some(({ a, b }) => far.includes(a) && b === inverness), "Two cities far from their airports");
const hubs = world.filter(r => r.road === kyiv.road && r.air.length);
check(same(mapTime(kyiv, nagoya, world), least(hubs.map(o => byCar(kyiv, o) + byPlane(o, nagoya)))), "Kyiv flies from another city");
check(same(mapTime(nagoya, kyiv, world), least(hubs.map(o => byPlane(nagoya, o) + byCar(o, kyiv)))), "And is flown to by one");
const cairo = 0x853e628ffffffffn, number = Number(cairo >> 30n & 0x3fffffn);
check(cellId(number, 5) === cairo, "A number is its H3 index");
check(cellId(Math.floor(number / 8), 4) === parentIndex(4)(cairo), "Its parent drops a digit");
