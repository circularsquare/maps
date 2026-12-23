// T-6290: a rename drops the symbol the game made up for a copy, and only that one (docs/ui-inspectors.md "New line and the line editor").
// Run with: npx vite-node src/game/cloneNames.test.ts
import { editedSymbol } from "./cloneNames";

function same(got: unknown, want: unknown, msg: string) {
  if (got !== want) throw new Error(`${msg}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);
}

const copy = { name: "Central clone 1", symbol: "C2" };
same(editedSymbol({ name: "Harbor" }, copy, "C2"), "", "a made-up symbol goes with a rename");
same(editedSymbol({ name: "Harbor" }, copy, undefined), undefined, "a typed symbol, or an older save's, stays");
same(editedSymbol({ name: "Harbor" }, copy, "C1"), undefined, "a symbol that differs from the made-up one stays");
same(editedSymbol({ name: copy.name }, copy, "C2"), undefined, "the same name is no rename");
same(editedSymbol({}, copy, "C2"), undefined, "a colour alone leaves the symbol");
same(editedSymbol({ name: "Harbor", letter: " H2 " }, copy, "C2"), "H2", "a symbol given with the name is the player's");
same(editedSymbol({ name: "Harbor" }, { name: "Central", symbol: "" }, "C2"), undefined, "no symbol, nothing to drop");
// a symbol typed on the copy, the typing undone, then a rename; the record is the same throughout
const typed = editedSymbol({ letter: "C7" }, copy, "C2")!;
same(typed, "C7", "a typed symbol is set");
same(editedSymbol({ name: "Harbor" }, { ...copy, symbol: typed }, "C2"), undefined, "the typed symbol stays through a rename");
same(editedSymbol({ name: "Harbor" }, copy, "C2"), "", "with the typing undone, a rename drops the made-up symbol");
console.log("cloneNames: ok");
