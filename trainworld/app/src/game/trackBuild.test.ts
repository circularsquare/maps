// docs/code-map.md "URL switches"
import { channelFor } from "./trackBuild";
import { newerKey, isNewerSave, SAVE_FORMAT, SAVE_LEVEL, type SaveHeader } from "../workers/saveFile";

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
  check(choose("?channel=next") === "live", host);
  check(choose("?channel=beta") === (preview ? "beta" : "live"), host);
  check(choose("?beta") === (preview ? "beta" : "live"), host);
}
check(channelFor("anita.garden", "?channel=next", false, true) === "beta", "published beta");

check(newerKey("save", "app:") === "clockWorker.newerApp" && newerKey("save", "https:") === "clockWorker.newer", "newer save");
check(newerKey("clip", "app:") === "clips.newerApp" && newerKey("clip", "https:") === "clips.newer", "newer blueprint");

// a save made on the 0.6 preview page
const header = { format: SAVE_FORMAT, level: SAVE_LEVEL, rules: "next" } as SaveHeader;
check(!isNewerSave(header, new TextEncoder().encode("TWT7")), "a preview save opens");
