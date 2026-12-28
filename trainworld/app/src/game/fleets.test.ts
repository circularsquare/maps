// T-7991: each pool of vehicles has its own count and price. Rule: docs/track-and-service.md "Trains and lines".

import type { MoneyState } from "../workers/protocol";
import { FLEET_FIELDS } from "../workers/saveFile";
import { FLEETS, fleetMode, fleetStock, trainFleet } from "./fleets";

const check = (what: string, got: unknown, want: unknown) => {
  if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`${what}: ${JSON.stringify(got)}, not ${JSON.stringify(want)}`);
};
const state = (fleets: number[]) => ({ fleets, fleetsNeeded: FLEET_FIELDS.map(() => 0) }) as unknown as MoneyState;

check("cabin mode", fleetMode(trainFleet("cabin")), "cable");
const spareCars = state(FLEET_FIELDS.map((_, i) => (i === 0 ? 5 : 0)));
check("a monorail line beside spare ordinary cars", fleetStock(spareCars, trainFleet("monorail")), { owned: 0, needed: 0, price: 3 });

// each pool reads its own fleet number, so counting every number's place finds a missed or doubled one
const numbers = FLEET_FIELDS.map((_, i) => i);
check("fleet numbers with a row", FLEETS.map((f) => fleetStock(state(numbers), f).owned).sort((a, b) => a - b), numbers);
console.log("fleets ok");
