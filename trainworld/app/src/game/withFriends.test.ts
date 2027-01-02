// docs/ui-windows.md "Community"
// Which account games a card's copies are (`gameIds`): the sharing button, Stop sharing and the delete question go by it.
// Run with npm run test:ts --prefix trainworld/app src/game/withFriends.test.ts
import { computed, effect, signal } from "@preact/signals";
import { rolldown } from "rolldown";
import { tieOf, type Copy } from "../workers/versions";
import type { SyncRecord } from "../workers/saveFile";

// Every import is replaced, so no worker or account connection starts.
const bundle = await rolldown({ input: "src/game/withFriends.ts", external: (_, importer) => !!importer });
const { output } = await bundle.generate({ format: "cjs" });
await bundle.close();
let ctx: { acct: string } | null = { acct: "ann" };
const mocks = {
  signal, effect, computed, tieOf, cloudContext: () => ctx, accountId: signal(""), friendsState: signal(null), choosing: signal(false),
  accountConfig: signal(null), accountList: signal(null), localServer: false, friendsOn: () => false,
};
const exports = {};
new Function("require", "exports", "module", "localStorage", output[0].code)(() => mocks, exports, { exports }, { getItem: () => null, setItem: () => {} });
const { gameIds } = exports as typeof import("./withFriends");

const shared = { map: "map1", acct: "ann", write: "w", sent: [] };
const slot = (cloud?: Partial<SyncRecord>) => ({ kind: "slot", slot: { key: "slot-a", name: "A", at: 1, day: 1, cloud } }) as Copy;
const rec = { id: "game1", rev: 3, syncedAt: 1 };
function expect(what: string, copies: Copy[], ids: string) {
  const got = gameIds(copies).join();
  if (got !== ids) throw new Error(`${what}: expected "${ids}", got "${got}"`);
}
expect("the owner's slot", [slot({ ...rec, acct: "ann" })], "game1");
expect("the owner's slot, shared", [slot({ ...rec, acct: "ann", shared })], "game1");
expect("a friend's slot", [slot({ ...rec, local: true, shared: { ...shared, acct: "ann" } })], "");
expect("another account's", [slot({ ...rec, acct: "bob", shared: { ...shared, acct: "bob" } })], "");
expect("a game on no account", [slot()], "");
ctx = null;
expect("signed out", [slot({ ...rec, acct: "ann" }), { kind: "account", game: { id: "game2" } } as Copy], "game2");
