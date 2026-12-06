// Which solve versions a commute population's subzone layout is good for (T-4265, T-5382). No wasm import, so
// `checks/t5382-aux-invariants.mjs` runs these in Node.

/** what of `DemandApi` the span reads: whether the last `set_network` kept the subzone layout before it */
type Layout = { layout_kept(): boolean };
type Span = { from: number; to: number; at: number | null; extra?: Set<number> };

/** Per commute population, the versions whose subzone layout matches its current `set_network` state: `[from, to]`
 * plus any out-of-order `setupAuxCity` versions in `extra`. `at` is the version of the network set now, `null` after
 * an out-of-order setup. A newer solve may stretch `to` over the versions it skipped only from the network at `s.to`
 * (T-5382: after a swap back to an older layout, an undo can bring that layout back for a newer version while the
 * versions in between had another one). */
const layoutSpan = new WeakMap<Layout, Span>();
const fromTop = (s: Span, version: number) => s.at === s.to && version > s.to;

/** `a` was just given `version`'s network; `exact` for an out-of-order setup */
export function layoutAt(a: Layout, version: number, exact = false) {
  const s = layoutSpan.get(a);
  const at = exact ? null : version;
  if (s && a.layout_kept() && (exact || fromTop(s, version) || (s.from <= version && version <= s.to))) {
    if (version > s.to && !exact) s.to = version;
    else if (version < s.from || version > s.to) (s.extra ??= new Set()).add(version);
    s.at = at;
  } else layoutSpan.set(a, { from: version, to: version, at });
}
/** a solve of `version` that kept `a`'s network as it was (no `set_network`) */
export function layoutKeep(a: Layout, version: number) {
  const s = layoutSpan.get(a);
  if (s && fromTop(s, version)) s.to = s.at = version;
}
export function layoutMatches(a: Layout | undefined, version: number): boolean {
  const s = a ? layoutSpan.get(a) : undefined;
  return !!s && ((s.from <= version && version <= s.to) || !!s.extra?.has(version));
}
