import { clearInvariants, dismissInvariants, invariantBreaks, invariantRows, noteInvariants } from "./runtimeInvariants";
import type { InvariantBreak } from "../workers/protocolState";

function check(ok: boolean, message: string) {
  if (!ok) throw new Error(message);
}

const rows = () => invariantBreaks.peek();
const gap = (i: number): InvariantBreak => ({
  inv: "I5", cause: "drawn gap", line: 1, name: "", node: null, detail: String(i),
  opening: true, at: [-74, 40 + i / 10000], size: { value: i, unit: "px" },
});
noteInvariants(Array.from({ length: 300 }, (_, i) => gap(i + 1)));
check(rows().length === 1 && rows()[0].count === 300, "one row for all places");
const examples = rows()[0].examples;
check(examples.length === 20 && examples[0].size?.value === 300 && examples[19].size?.value === 281, "largest 20");
noteInvariants([{ ...gap(1), cause: "stroke missing" }]);
check(rows().length === 2, "later cause");
noteInvariants([gap(2), { ...gap(1), opening: false, detail: "split", node: 3 }]);
check(rows().length === 2 && rows()[0].count === 300, "opening place stays reported once");
noteInvariants([{ ...gap(301), opening: false }]);
check(rows().length === 3 && !rows()[0].opening && rows()[0].count === 1, "edit first");
dismissInvariants();
noteInvariants([gap(1), gap(301)]);
check(!rows().length, "dismissed places stay away");
noteInvariants([gap(302)]);
check(rows().length === 1 && rows()[0].count === 1, "only new places after dismiss");
clearInvariants();
check(!rows().length, "clean load");
noteInvariants([gap(1)]);
check(rows().length === 1, "places reset");
clearInvariants();
noteInvariants([gap(2), gap(5)]);
const summary = invariantRows();
check(summary.length === 1 && summary[0].count === 2 && summary[0].worst?.size?.value === 5 && !("examples" in summary[0]), "invariantRows count and worst");
console.log("runtimeInvariants.test: ok");
