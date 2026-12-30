import type { FirstId, TieredId } from "./achievements";
import type { GameMode } from "../workers/saveFile";
import type { MoneyState } from "../workers/protocol";
import { GOAL_POINTS, GOAL_SHARES } from "./goalRules";
import type { drawings } from "../map/riderHats";

// docs/ui-windows.md "Achievements". Thresholds are integer keys, in ascending order.
export const tiers = {
  cities: { 2: 3, 10: 10, 25: 15, 100: 25 },
  trips: { 1000000: 3, 10000000: 10, 100000000: 20, 300000000: 25, 1000000000: 30 },
  station: { 500000: 5, 1000000: 15, 2000000: 20, 5000000: 25 },
  line: { 500000: 3, 1000000: 5, 3000000: 15, 10000000: 25 },
} satisfies Record<TieredId, Record<number, number>>;
export const tierKey = (id: string, tier: number) => `${id}:${tier}`;

const firsts: Record<FirstId, number> = {
  border: 3, bullet: 3, circle: 3, continents: 5, sea: 5, city: 10, intercity: 10,
  money: 15, busCity: 15, tramCity: 15, waterCity: 15, sleeper: 15, long: 15,
  pearls: 15, change: 15, yacht: 15, trainsfan: 15, city50: 20,
  moneyPit: 3, scenic: 5, tourist: 10, equator: 5, town: 10, oneSeat: 15, everything: 15,
  octuple: 15, cableCity: 15, stairs: 10, oneLine: 15, stationsWorld: 15, grandCentral: 10,
  andean: 10, allJapan: 15, orient: 15, ghan: 15, transcon: 20, siberian: 20, cape: 20, silk: 20,
  "nation:ES": 15, "nation:IT": 15, "nation:TW": 15, "nation:AU": 15,
  "nation:TR": 15, "nation:SG": 15, "nation:AR": 15, "nation:MY": 15,
  "nation:GB": 15, "nation:DE": 15, "nation:KR": 15, "nation:ID": 15,
  "nation:MX": 15, "nation:BR": 15, "nation:RU": 15, "nation:VN": 15, "nation:PH": 15,
  "nation:JP": 20, "nation:US": 20, "nation:CN": 25, "nation:IN": 25, europe: 25,
  "crossing:fehmarn": 3, "crossing:oresund": 3, "crossing:gotthard": 3, "crossing:brenner": 3,
  "crossing:messina": 3, "crossing:bosporus": 3, "crossing:kanmon": 3, "crossing:seto": 3,
  "crossing:dover": 5, "crossing:helsinkiTallinn": 5, "crossing:irishSea": 5, "crossing:gibraltar": 5,
  "crossing:hormuz": 5, "crossing:babElMandeb": 5, "crossing:tsugaru": 5, "crossing:qiongzhou": 5,
  "crossing:sunda": 5, "crossing:malacca": 5, "crossing:palk": 5, "crossing:cookStrait": 5,
  "crossing:koreaStrait": 10, "crossing:bohai": 10, "crossing:taiwanStrait": 10,
  "crossing:bassStrait": 10, "crossing:floridaStrait": 10, "crossing:darienGap": 10,
};

export const awards = new Map(Object.entries(firsts));
for (const [id, steps] of Object.entries(tiers)) {
  for (const [threshold, value] of Object.entries(steps)) awards.set(tierKey(id, Number(threshold)), value);
}

export type Hat = keyof typeof drawings;
export const hats = [
  { id: "cat", price: 10, share: 3, hair: true },
  { id: "flower", price: 15, share: 2.5, hair: true },
  { id: "bunny", price: 15, share: 2.5, hair: true },
  { id: "conductor", price: 20, share: 2, hair: false },
  { id: "cowboy", price: 25, share: 1.5, hair: false },
  { id: "frog", price: 30, share: 1.25, hair: false },
  { id: "wizard", price: 40, share: 0.75, hair: false },
  { id: "crown", price: 50, share: 0.5, hair: true },
] as const satisfies readonly { id: Hat; price: number; share: number; hair: boolean }[];

export function knownPurchases(keys?: string[]): Set<string> {
  const saved = new Set(keys);
  return new Set(hats.filter(h => saved.has(h.id)).map(h => h.id));
}

type Progress = Partial<Pick<MoneyState, "achievements" | "stars" | "goals">>;

export function points(earned: Progress | null | undefined, bought: ReadonlySet<string>) {
  let total = Object.keys(earned?.stars ?? {}).length * GOAL_POINTS[0], spent = 0;
  for (const key in earned?.achievements) total += awards.get(key) ?? 0;
  for (const goals of Object.values(earned?.goals ?? {})) {
    for (let i = 1; i < GOAL_SHARES.length; i++) {
      if (goals[GOAL_SHARES[i]] !== undefined) total += GOAL_POINTS[i];
    }
  }
  for (const h of hats) if (bought.has(h.id)) spent += h.price;
  return { total, unspent: Math.max(0, total - spent) };
}

export function changePurchase(mode: GameMode, earned: Progress, bought: Set<string>,
  action: "buy" | "return", item: string): boolean {
  if (mode === "sandbox") return false;
  if (action === "return") return bought.delete(item);
  const hat = hats.find(h => h.id === item);
  if (!hat || bought.has(item) || points(earned, bought).unspent < hat.price) return false;
  bought.add(item);
  return true;
}

// docs/ui-map.md "Faces". An unowned hat leaves its part of the roll unused.
export function hatAt(percent: number, bought: readonly string[]) {
  for (const hat of hats) {
    if (percent < hat.share) return bought.includes(hat.id) ? hat : undefined;
    percent -= hat.share;
  }
  return undefined;
}
