import { t } from "../i18n";
import { NEW_HEADWAY_KINDS, type NewHeadways } from "../workers/saveFile";
import { HSR_FARE_MAX, KIND_FARE_KEYS, kindFares } from "./fareCurve";

export interface ModSettings {
  name: string;
  newHeadway: NewHeadways;
  fares: ReturnType<typeof kindFares>;
}

export const MAX_MOD_NAME = 40;
const MAX_KB = 4, MAX_MINUTES = 240;
const PERIOD_KEYS = ["day", "evening", "night"];
const object = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

function unknownKey(row: Record<string, unknown>, keys: readonly string[], prefix = "") {
  const key = Object.keys(row).find(k => !keys.includes(k));
  return key === undefined ? undefined : t("newGame.modSetting", { setting: prefix + key.slice(0, 60) });
}

export async function readMod(file: Blob): Promise<ModSettings | string> {
  if (file.size > MAX_KB * 1024) return t("newGame.modSize", { size: MAX_KB + " KB" });
  let data: unknown;
  try {
    data = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer()));
  } catch {
    return t("newGame.modRead");
  }
  if (!object(data)) return t("newGame.modRead");
  const { name, version, minutes = {}, fares = {} } = data;
  if (version !== 1) return t("newGame.modValue", { setting: "version", value: "1" });
  if (typeof name !== "string" || !name.trim() || [...name.trim()].length > MAX_MOD_NAME || /[\p{Cc}\p{Cs}\p{Zl}\p{Zp}]/u.test(name))
    return t("newGame.modName", { max: String(MAX_MOD_NAME) });
  if (!object(minutes) || !object(fares)) return t("newGame.modRead");
  const unknown = unknownKey(data, ["version", "name", "minutes", "fares"])
    ?? unknownKey(minutes, NEW_HEADWAY_KINDS, "minutes.") ?? unknownKey(fares, KIND_FARE_KEYS, "fares.");
  if (unknown) return unknown;
  if (!Object.keys(minutes).length && !Object.keys(fares).length) return t("newGame.modEmpty");

  const newHeadway: NewHeadways = {};
  for (const kind of NEW_HEADWAY_KINDS) {
    const row = minutes[kind];
    if (row === undefined) continue;
    const prefix = "minutes." + kind;
    if (!object(row)) return t("newGame.modValue", { setting: prefix, value: PERIOD_KEYS.join(", ") });
    const extra = unknownKey(row, PERIOD_KEYS, prefix + ".");
    if (extra) return extra;
    const seconds = [];
    for (const period of PERIOD_KEYS) {
      const n = row[period];
      if (typeof n !== "number" || !Number.isInteger(n) || n < 0 || n > MAX_MINUTES)
        return t("newGame.modMinutes", { setting: prefix + "." + period, max: String(MAX_MINUTES) });
      seconds.push(n * 60);
    }
    newHeadway[kind] = seconds;
  }
  const cleaned = kindFares(fares);
  for (const key of KIND_FARE_KEYS) {
    if (cleaned[key] !== fares[key]) return t("newGame.modFare", { setting: "fares." + key, max: String(HSR_FARE_MAX) });
  }
  return { name: name.trim(), newHeadway, fares: cleaned };
}

export function modEntries(mod: ModSettings): string[] {
  return [
    ...Object.entries(mod.newHeadway).map(([kind, row]) =>
      "minutes." + kind + " · " + row.map((s, i) => PERIOD_KEYS[i] + " " + s / 60).join(", ")),
    ...Object.entries(mod.fares).map(([key, value]) => "fares." + key + " × " + value),
  ];
}
