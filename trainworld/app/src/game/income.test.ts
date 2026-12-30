// What a dollar weighs with riders by country and income group. docs/demand-rules.md "Mode choice" (M66), "Between cities" (M189–M191)
import { fareWeight, incomeGroups, incomeScale, marketFareWeight } from "./income";
import table from "./countryIncome.json";

function near(got: number, want: number, what: string) {
  if (!(Math.abs(got - want) <= 1e-9 * want)) throw new Error(`${what}: ${got}, not ${want}`);
}

for (const c of ["US", "IN"] as const) {
  near(fareWeight(c), 4.4 / Math.sqrt(table.usd[c] / 90000), `${c} minutes a dollar`);
  const q = table.quint[c], sum = q.reduce((a, b) => a + b);
  const thirds = [q[0] + q[1] * 2 / 3, q[1] / 3 + q[2] + q[3] / 3, q[3] * 2 / 3 + q[4]].map((y) => 3 * y / sum);
  const trips = thirds.map((y) => y ** 0.7), all = trips.reduce((a, b) => a + b), groups = incomeGroups(c, 0.7);
  thirds.forEach((y, i) => {
    near(groups[i].share, trips[i] / all, `${c} group ${i} trips`);
    near(groups[i].factor, 0.4 / Math.sqrt(y), `${c} group ${i} dollars`);
  });
}
near(marketFareWeight({}), 0.4 * fareWeight("IN") * incomeScale("IN"), "the market's route search");
