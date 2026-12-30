// Pure TS tests for `ChargeShareTracker` covering rapid back-to-back paid constructs,
// gen-guarded `early` draining (never draining against a stale earlier state), failed patch fallback, and entry pruning.
// Run with: npx vite-node src/workers/clockShares.test.ts
import { ChargeShareTracker } from "./clockShares";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// 1. Two rapid paid constructs answered via MapPatch before `state` -> exact per-edit before/after pairs (not combined!)
{
  const tr = new ChargeShareTracker<string>();
  tr.noteApplied(1, 10, "W0", "W1");
  const r1 = tr.onEdited({ seq: 1, ok: true, charge: 12.5, line: 4 }, 11, "W0", "W0");
  assert(r1 !== null && r1.seq === 1 && r1.before === "W0" && r1.after === "W1" && r1.line === 4, `construct 1: ${JSON.stringify(r1)}`);

  tr.noteApplied(2, 12, "W1", "W2");
  const r2 = tr.onEdited({ seq: 2, ok: true, charge: 8.0, paid: { edges: [99] } }, 13, "W0", "W0");
  assert(r2 !== null && r2.seq === 2 && r2.before === "W1" && r2.after === "W2" && r2.paid?.edges?.[0] === 99, `construct 2: ${JSON.stringify(r2)}`);

  // When full state eventually lands, nothing is double-counted
  const onSt = tr.onState(14, "W0", "W2-full");
  assert(onSt.length === 0, `expected no duplicate shares at state, got ${JSON.stringify(onSt)}`);
}

// 2. Stale earlier state does NOT drain a later queued early edit; only a covering state drains it
{
  const tr = new ChargeShareTracker<string>();
  assert(tr.onEdited({ seq: 10, ok: true, charge: 5.0, early: true, line: 1 }, 20, "W0", "W0") === null, "early 1 queues at gen 20");
  assert(tr.onEdited({ seq: 11, ok: true, charge: 3.0, early: true, line: 2 }, 25, "W0", "W0") === null, "early 2 queues at gen 25");

  // Stale state from gen 15 (< 20) drains nothing
  assert(tr.onState(15, "W-1", "W0").length === 0, "stale state gen 15 must not drain gen 20 or 25");

  // State from gen 22 covers edit 10 (20 < 22) but NOT edit 11 (25 >= 22)
  const drained1 = tr.onState(22, "W0", "W1");
  assert(drained1.length === 1 && drained1[0].seq === 10 && drained1[0].line === 1 && drained1[0].before === "W0" && drained1[0].after === "W1", `gen 22 drains only seq 10: ${JSON.stringify(drained1)}`);

  // State from gen 30 covers edit 11 (25 < 30)
  const drained2 = tr.onState(30, "W1", "W2");
  assert(drained2.length === 1 && drained2[0].seq === 11 && drained2[0].line === 2 && drained2[0].before === "W1" && drained2[0].after === "W2", `gen 30 drains seq 11: ${JSON.stringify(drained2)}`);
  assert(tr.onState(31, "W2", "W3").length === 0, "queue empty after drain");
}

// 3. Paid `click` edit whose `takePatch` failed (after === before -> pair = null) queues for covering state
{
  const tr = new ChargeShareTracker<string>();
  tr.noteApplied(20, 30, "W0", "W0");
  assert(tr.onEdited({ seq: 20, ok: true, charge: 15.0, line: 7 }, 31, "W0", "W0") === null, "unlaid patch queues for state");
  assert(tr.onState(30, "W-1", "W0").length === 0, "earlier state gen 30 does not drain gen 31");
  const drained = tr.onState(35, "W0", "W1");
  assert(drained.length === 1 && drained[0].seq === 20 && drained[0].line === 7 && drained[0].after === "W1", "unlaid patch drained at covering state");
}

// 4. Stale `patched` entries (including unanswered ones with non-null pair) are pruned cleanly when a newer state lands
{
  const tr = new ChargeShareTracker<string>();
  // Unanswered edit at gen 40 with a laid pair + newer edit at gen 45 with a laid pair
  tr.noteApplied(30, 40, "W0", "W1");
  tr.noteApplied(31, 45, "W1", "W2");

  // State at gen 42 prunes stale entry 30 (40 < 42) but keeps newer entry 31 (45 >= 42)
  assert(tr.onState(42, "W0", "W1-full").length === 0, "state prunes stale patched entry");
  const res30 = tr.onEdited({ seq: 30, ok: true, charge: 4.0 }, 43, "W0", "W1-full");
  assert(res30 !== null && res30.seq === 30 && res30.before === "W0" && res30.after === "W1-full", "pruned seq 30 answered after state uses state pair");
  const res31 = tr.onEdited({ seq: 31, ok: true, charge: 6.0 }, 46, "W0", "W1-full");
  assert(res31 !== null && res31.seq === 31 && res31.before === "W1" && res31.after === "W2", "newer seq 31 kept its exact patched pair across earlier state");
}

// 5. Refused edit, free edit, and clear() leave no leaked entries
{
  const tr = new ChargeShareTracker<string>();
  tr.noteApplied(40, 50, "W0", "W1");
  assert(tr.onEdited({ seq: 40, ok: false, charge: 10.0 }, 51, "W0", "W0") === null, "refused edit emits no shares");
  tr.noteApplied(41, 52, "W0", "W1");
  assert(tr.onEdited({ seq: 41, ok: true, charge: 0 }, 53, "W0", "W0") === null, "free edit emits no shares");
  assert(tr.onEdited({ seq: 42, ok: true, charge: 2.0, early: true }, 54, "W0", "W0") === null, "early queued");
  tr.clear();
  assert(tr.onState(60, "W0", "W1").length === 0, "clear drops queued early shares");
}

// 6. T-8352: money paid back is placed where it was spent, so its worlds change places, laid with a patch, at a state or with an early answer
{
  const tr = new ChargeShareTracker<string>();
  const swapped = (r: { before: string | null; after: string } | null | undefined, msg: string) => assert(r?.before === "W1" && r.after === "W0", `${msg}: ${JSON.stringify(r)}`);
  tr.noteApplied(50, 60, "W0", "W1");
  swapped(tr.onEdited({ seq: 50, ok: true, charge: -20.1 }, 61, "W0", "W0"), "laid with a patch");
  swapped(tr.onEdited({ seq: 51, ok: true, charge: -20.1 }, 62, "W0", "W1"), "at the state");
  assert(tr.onEdited({ seq: 52, ok: true, charge: -20.1, early: true }, 63, "W0", "W0") === null, "early refund queued");
  swapped(tr.onState(64, "W0", "W1")[0], "early");
}

console.log("clockShares.test.ts: all assertions passed");
