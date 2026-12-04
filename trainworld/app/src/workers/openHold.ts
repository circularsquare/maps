/**
 * T-5453: a load whose kept result was found ahead of its network (`holdsAhead`) shows that result, so its demand workers
 * have nothing to show before the network is in: worker 0's packs wait as the others' do (`stateHold`), leaving the
 * cores to the clock worker. Its packs still download and hash meanwhile (the result's check needs the hashes). The
 * sends go at the clock worker's first state, its timer, or as soon as the result is not shown after all. Pure, so a
 * check loads it in Node (`checks/t5453-split-balance.mjs`).
 */
export class OpenHold {
  private q: (() => void)[] | null = null;
  get on(): boolean { return this.q !== null; }
  arm() { this.q ??= []; }
  /** false (send it now) while not armed */
  hold(send: () => void): boolean {
    if (!this.q) return false;
    this.q.push(send);
    return true;
  }
  /** every held send, in the order held; later ones go at once */
  release() {
    const q = this.q;
    this.q = null;
    q?.forEach((send) => send());
  }
}
