// docs/modding.md "Mods that are a web page" and docs/ui-windows.md "Modded games".
import { can, install, mods, refusal, setMod, writeFailed } from "./mods";

function check(ok: unknown, message: string): asserts ok {
  if (!ok) throw new Error(message);
}

const file = { name: "Names", page: "<script>game.renameLines()</script>" };
check(!refusal(can(file.page), "renameLines"), "named change");
check(refusal(can(file.page), "renameGroups"), "no group permission from lines");
check(refusal(can("<script>game['rename'+'Lines']()</script>"), "renameLines"), "unnamed change");
check(!refusal(can(""), "status"), "reads always allowed");

let stored: string | null = null, full = false;
Object.defineProperty(globalThis, "localStorage", { value: {
  getItem: () => stored,
  setItem: (_key: string, value: string) => {
    if (full) throw new Error("full");
    stored = value;
  },
} });
const first = () => mods.peek().list[0];
install(file);
const old = first();
check(old && !old.on, "opens off");
setMod(old, true);
const newer = { ...file, page: "<p>New</p>" };
check(install(newer) && first().on && first().page === old.page, "ask before replacing");
install(newer, true);
check(!first().on && first().id === old.id && first().page === newer.page && mods.peek().list.length === 1, "replace off in place");
full = true;
setMod(first(), true);
check(!first().on && writeFailed.peek(), "failed switch leaves list unchanged");
