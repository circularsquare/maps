// A refused edit gives its reason (docs/ui-windows.md "Schedule panel").
import "./testBrowser";
import { TRACK_SPECS } from "./trackSpecs";
await import("./today"); // Initialise the clock before world and listScope read each other.
const { describeIssue, routeRefusal } = await import("./issues");
const { t } = await import("../i18n");
const fs = "node:fs";
const { readFileSync, readdirSync } = await import(/* @vite-ignore */ fs);
const track = new URL("../../../sim/src/track/", import.meta.url);
function rust(file: string): string {
  return readFileSync(new URL(file, track), "utf8");
}
function variants(file: string, name: string) {
  const body = rust(file + ".rs").split("pub enum " + name + " {")[1].split("\n}")[0];
  const names = Array.from(body.matchAll(/^    ([A-Z]\w*)/gm), m => m[1]);
  if (!names.length) throw new Error("No variants for " + name);
  return names;
}

const kinds = variants("params", "TrackKind").filter((_, id) =>
  Object.values(TRACK_SPECS).find(spec => spec.id === id)!.joinGroup !== 0);
const files: string[] = readdirSync(track, { recursive: true });
const details: Record<string, string[]> = {
  Geom: variants("geom", "GeomIssue"),
  JoinsOwnOnly: kinds, KeepsKind: kinds,
  Cable: [], AddTrack: [],
};
for (const file of files.filter(f => f.endsWith(".rs") && !f.endsWith("tests.rs"))) {
  for (const [, kind, why] of rust(file).matchAll(/Issue::(Cable|AddTrack)\s*\{[^}]*why:\s*"(\w+)"/g)) details[kind].push(why);
}

// wasm.rs issue_kind splits NoTrackStop and adds figures to some codes.
const codes = ["BrtStop", "PortStop", "CrossingOverlap", "NoRoomToSpread:Split"];
for (const kind of variants("net", "Issue")) {
  if (kind === "NoTrackStop") continue;
  // T-6660's plan: a leftover CutRoom shows "That cannot be placed here." (issues.fallback) on purpose.
  if (kind === "CutRoom") continue;
  if (details[kind]) {
    if (!details[kind].length) throw new Error("No sub-kinds for " + kind);
    for (const part of details[kind]) codes.push(kind + ":" + part);
  } else codes.push(kind);
}
for (const code of codes) {
  const text = describeIssue(code);
  if (text === t("issues.fallback") && describeIssue(code + ":1:2:3") === text) throw new Error("Missing refusal for " + code);
}

const general = t("busDraw.changeFailed");
const money = "Money:5:1";
if (describeIssue(money) === t("issues.fallback")) throw new Error("Missing money refusal");
for (const issues of [[], ["LinePath"], [money], ["LinePath", money]]) {
  const expected = issues.includes(money) ? describeIssue(money) : general;
  if (routeRefusal(issues, general) !== expected) throw new Error("Wrong route refusal for " + issues);
}
