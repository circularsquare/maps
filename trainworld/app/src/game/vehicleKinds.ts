// The kinds of vehicle, and which of them a message has to word. No imports: checks/i18n.mjs loads this file.
// In a text worded by {vehicle, select, ...}, `other` stands for exactly one kind, so a kind nobody worded is
// a fault in the check and never reads as "train" (docs/localization.md).

export const VEHICLES = ["train", "tram", "bus", "boat", "cabin"] as const;

/** The sets of kinds a text may be written for, besides all of them. */
export const VEHICLE_GROUPS = {
  rail: ["train", "tram"],
  track: ["train", "tram", "cabin"],
  busPanel: ["bus", "boat"],
} as const satisfies Record<string, readonly (typeof VEHICLES)[number][]>;

/** The kinds a select naming `named` is written for: the first group holding them all, else every kind. */
export const kindsFor = (named: readonly string[]): readonly (typeof VEHICLES)[number][] =>
  Object.values(VEHICLE_GROUPS).find((g: readonly string[]) => named.every((n) => g.includes(n))) ?? VEHICLES;

/** An element of a parsed ICU message, as far as `selects` reads it. */
type Element = { type: number; value?: unknown; options?: Record<string, { value: readonly Element[] }> };
const SELECT = 5; // @formatjs/icu-messageformat-parser's element type

/** Every select in a parsed message, nested ones too: its placeholder and the options it names besides `other`. */
export function* selects(ast: readonly Element[]): Generator<{ name: string; named: string[] }> {
  for (const el of ast) {
    if (!el.options) continue;
    if (el.type === SELECT) yield { name: String(el.value), named: Object.keys(el.options).filter((o) => o !== "other") };
    for (const option of Object.values(el.options)) yield* selects(option.value);
  }
}
