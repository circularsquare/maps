// docs/architecture.md "Workers"
import { callOffFor, callOffPointer, PriceRetry, signFor } from "./stopSign";
import { hasRebuildQuote } from "./protocolEdits";

const price = () => signFor({ what: "blueprintQuote" });
const url = price();
if (!url || signFor({ what: "constructCost", target: { kind: "line", id: 1 } }) !== url) throw new Error("Prices need one sign");
callOffPointer();
if (price() !== url) throw new Error("Pointer movement cancelled a price");
callOffFor({ kind: "edit", seq: 1, op: { op: "undo" } });
const next = price();
if (next === url) throw new Error("Edit left the sign up");
callOffFor({ kind: "flush" });
if (price() === next) throw new Error("Save left the sign up");

const rebuild = (kind: number) => signFor({ what: "rebuildQuote", edges: [7], stations: [], level: null, kind });
const revoked = new Set<string>(), revoke = URL.revokeObjectURL;
URL.revokeObjectURL = (url) => { revoked.add(url); revoke.call(URL, url); };
try {
  const ordinary = price(), first = rebuild(6), second = rebuild(8);
  if (!first || !second || !revoked.has(first) || revoked.has(second) || ordinary !== price()) throw new Error("A choice must cancel only the previous rebuild");
  callOffFor({ kind: "edit", seq: 2, op: { op: "undo" } });
  if (!revoked.has(second)) throw new Error("Edit left the rebuild running");
} finally {
  URL.revokeObjectURL = revoke;
}
for (const answer of [[], [0, 0], [5, 0, 1, 0, 0, 7, 0], [5, 0, 0, 1, 1, 7, 0]]) {
  if (hasRebuildQuote(new Float64Array(answer))) throw new Error("Skipped or called-off rebuild shown");
}
if (!hasRebuildQuote(new Float64Array([5, 20, 1, 0, 0, 7, 0]))) throw new Error("Lost the price");
if (!hasRebuildQuote(new Float64Array([5, 0, 0, 0, 1, 7, 0]))) throw new Error("Lost the refusal");

const retry = new PriceRetry();
const asked: number[] = [];
const refresh = () => asked.push(1);
retry.skipped(1, refresh);
retry.skipped(1, refresh);
if (asked.length) throw new Error("Asked before refusal");
retry.answered(0);
retry.answered(0);
if (asked.length !== 1) throw new Error("Expected one refresh after refusal");
retry.skipped(0, refresh);
if (Number(asked.length) !== 2) throw new Error("Save stranded the quote");

retry.skipped(1, refresh);
retry.versionComing();
retry.answered(0);
if (Number(asked.length) !== 2) throw new Error("Early answer asked again before the state");
retry.skipped(0, refresh);
if (Number(asked.length) !== 2) throw new Error("Deferred skip asked before the state");
retry.versionChanged();
retry.skipped(2, refresh);
retry.answered(1);
retry.versionChanged();
retry.answered(0);
if (Number(asked.length) !== 2) throw new Error("A new version already asks for both prices");
retry.skipped(1, refresh);
retry.answered(0);
if (Number(asked.length) !== 3) throw new Error("A later no-op still needs its retry");
