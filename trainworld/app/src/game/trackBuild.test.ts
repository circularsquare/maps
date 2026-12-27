// docs/code-map.md "URL switches"
import { channelFor, otherSaveDbs, saveDb, setChannel } from "./trackBuild";
import { TRACK_SPECS } from "./trackSpecs";
import { isNewerSave, SAVE_FORMAT, SAVE_LEVEL, type SaveHeader } from "../workers/saveFile";

function check(ok: boolean, message: string): void {
  if (!ok) throw new Error(message);
}

for (const [host, dev, preview] of [
  ["anita.garden", false, false],
  ["localhost", false, true],
  ["127.0.0.1", false, true],
  ["dev.example", true, true],
] as const) {
  const choose = (query: string, beta = false) => channelFor(host, query, dev, beta);
  check(choose("") === "live", host);
  check(choose("", true) === "beta", host);
  check(choose("?channel=next") === (preview ? "next" : "live"), host);
  check(choose("?channel=beta") === (preview ? "beta" : "live"), host);
  check(choose("?beta") === (preview ? "beta" : "live"), host);
}
check(channelFor("anita.garden", "?channel=next", false, true) === "beta", "published beta");

const header = { format: SAVE_FORMAT, level: SAVE_LEVEL, rules: "next" } as SaveHeader;
const track = new TextEncoder().encode("TWT7");
const tram = TRACK_SPECS.tram;
check(tram.minRadius === 18 && isNewerSave(header, track), "live");
setChannel("next");
check(!isNewerSave(header, track) && !isNewerSave({ ...header, rules: undefined }, track), "next");
check(saveDb() === "anitabuilder-next" && otherSaveDbs().length === 0, "isolated saves");
check(TRACK_SPECS.tram === tram && Number(tram.minRadius) === 15 && Number(TRACK_SPECS.streetTram.minRadius) === 15, "tram curves");
