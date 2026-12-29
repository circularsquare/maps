// docs/ui-map.md "Trains" (Cable cars and How full): displayed loads vary within their band, independently of the account.
import { profileOf } from "../map/profiles";
import { loadShare, shownLoads, vehicleRoom } from "./boarding";

function assert(ok: boolean, message: string) {
  if (!ok) throw new Error(message);
}

const cabin = { type: "cabin", cars: 1 } as const;
const { seats, rated, crush } = vehicleRoom(cabin);
assert(seats === 10 && rated === 10 && crush === 10, "ten seated riders");

for (const [mean, share] of [[7, 0.7], [9, 0.9], [10, 1], [11, 1]]) {
  assert(loadShare(mean * 300, 300, vehicleRoom(cabin)) === share, "cabin average " + mean);
}
assert(loadShare(900, 2, vehicleRoom({ type: "train", cars: 2 })) === 1.5, "train at crush");
assert(loadShare(240, 2, vehicleRoom({ type: undefined, bus: { size: 1 }, cars: 1 })) === 1.5, "articulated bus at crush");
assert(loadShare(0, 0, vehicleRoom(cabin)) === null, "no trips");

function check(st: typeof cabin | { type: "train"; cars: number }, row: number[]) {
  const count = 300, trips = new Float32Array(count * 2), offs = new Float32Array(count * 2);
  const stops = Array.from({ length: row.length + 1 }, (_, i) => String(i));
  const loads = new Float32Array(count * row.length);
  for (let i = 0; i < count; i++) {
    trips.set([profileOf(0, 0, 0), i * 12], 2 * i);
    offs[2 * i] = i * row.length;
    loads.set(row, offs[2 * i]);
  }
  const hour = { epoch: 0, offs, loads };
  const show = () => shownLoads(hour, trips, () => ({ st, stops }));
  const first = show(), again = show();
  const { rated, crush } = vehicleRoom(st);
  const full = crush - 0.5;
  let sum = 0;
  first.forEach((n, i) => {
    const original = Math.fround(row[i % row.length]);
    assert(loads[i] === original && n === again[i], "unchanged account and stable display");
    assert(n >= 0 && (n > rated) === (original > rated) && (n >= full) === (original >= full), "band");
    assert((n > rated + 0.5) === (original > rated + 0.5), "crowded state");
    if (original > rated + 0.5 && original < rated + 1) {
      assert(n <= Math.fround(original + (original - rated - 0.5)), "symmetric variation above crowded");
    }
    if (original === 0 || original >= full) assert(n === original, "empty or full");
    if (i % row.length === 0) sum += n;
  });
  assert(first.some((n, i) => n !== loads[i]), "variation");
  assert(Math.abs(sum / count / row[0] - 1) < 0.01, "average");
}
check(cabin, [3, 0, 9, 9.5, 10]);
check({ type: "train", cars: 3 }, [400, 0, 479, 480, 480.00003, 480.01, 480.5, 480.6, 481, 719, 719.5, 720]);
const slice = (epoch: number) => shownLoads({ epoch, offs: Float32Array.of(0, 0), loads: Float32Array.of(3) },
  Float32Array.of(profileOf(0, 0, 0), 3599.995 - epoch), () => ({ st: cabin, stops: ["a", "b"] }));
assert(slice(0)[0] === slice(3600)[0], "a departure across two hour slices");
console.log("boarding.test: ok");
