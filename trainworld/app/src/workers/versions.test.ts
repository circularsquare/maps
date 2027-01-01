// docs/architecture.md "Backups and versions": which old copies join which game
import { assignOrigins, type OriginEntry } from "./versions";

const old: OriginEntry[] = ["1:41 PM", "2:30 PM", "9:16 PM"].map((t, i) => ({ id: `old${i}`, name: `Tokyo at ${t}` }));
const cards = (name: string, entries: OriginEntry[], want: string[][]) => {
  const origins = assignOrigins(entries);
  const got = [...new Set(origins.values())].map((o) => [...origins].filter(([, v]) => v === o).map(([id]) => id).sort()).sort();
  const wanted = want.map((c) => c.slice().sort()).sort();
  if (JSON.stringify(got) !== JSON.stringify(wanted)) throw new Error(`${name}: ${JSON.stringify(got)}, not ${JSON.stringify(wanted)}`);
};
const ids = old.map((e) => e.id);

cards("a new game of their name", [{ id: "new", name: "Tokyo", origin: "ea3rfhn5z5x6" }, ...old], [["new"], ids]);
for (const origin of ["parent", "autosave", "slot-abc"]) cards(`their parent, stamped ${origin}`, [{ id: "parent", name: "Tokyo", origin }, ...old], [["parent", ...ids]]);
cards("no parent", old, [ids]);
cards("a parent whose account id changed", [{ id: "now", name: "Tokyo", origin: "before" }, ...old], [["now"], ids]);
