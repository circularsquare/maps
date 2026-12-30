// Pure helper tracking before/after worlds for paid edits answered ahead of `state`
// (via incremental `MapPatch` or `early` answers) so regional `chargeShares` stay exact with zero drift.

import type { PaidFor } from "./protocol";

export interface PendingShare {
  seq: number;
  gen: number;
  line?: number;
  paid?: PaidFor;
  /** money paid back (a charge below zero): its worlds change places, as it comes back where it was spent */
  back?: true;
}

export interface SharePair<W> {
  before: W | null;
  after: W;
}

export interface ResolvedShare<W> extends PendingShare, SharePair<W> {}

const resolved = <W>(s: PendingShare, { before, after }: SharePair<W>): ResolvedShare<W> =>
  s.back && before ? { ...s, before: after, after: before } : { ...s, before, after };

export interface EditedCharge {
  seq: number;
  ok: boolean;
  charge: number;
  early?: boolean;
  line?: number;
  paid?: PaidFor;
}

export class ChargeShareTracker<W> {
  private patched = new Map<number, { gen: number; pair: SharePair<W> | null }>();
  private early: PendingShare[] = [];

  /** Record a patch applied for `seq` at change number `gen` (null pair when unlaid or no-op). */
  noteApplied(seq: number, gen: number, before: W | null, after: W | null) {
    this.patched.set(seq, { gen, pair: after && after !== before ? { before, after } : null });
  }

  /** Resolve `chargeShares` inputs for an answered edit, or queue it for a covering `state` if answered early without a laid patch. */
  onEdited(msg: EditedCharge, gen: number, worldBefore: W | null, worldNow: W | null): ResolvedShare<W> | null {
    const entry = this.patched.get(msg.seq);
    this.patched.delete(msg.seq);
    if (!msg.ok || !msg.charge) return null;
    const share: PendingShare = { seq: msg.seq, gen, line: msg.line, paid: msg.paid, ...(msg.charge < 0 ? { back: true as const } : {}) };
    if (entry?.pair) return resolved(share, entry.pair);
    if (msg.early || entry) {
      this.early.push(share);
      return null;
    }
    return worldNow ? resolved(share, { before: worldBefore, after: worldNow }) : null;
  }

  /** Drain queued early paid edits covered by the arriving `state` (`e.gen <= gen`), and prune stale `patched` entries. */
  onState(gen: number, worldBefore: W | null, worldNow: W): ResolvedShare<W>[] {
    for (const [seq, e] of this.patched) if (e.gen <= gen) this.patched.delete(seq);
    const due = this.early.filter((e) => e.gen <= gen);
    this.early = this.early.filter((e) => e.gen > gen);
    return due.map((e) => resolved(e, { before: worldBefore, after: worldNow }));
  }

  clear() {
    this.patched.clear();
    this.early.length = 0;
  }
}
