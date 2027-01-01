**Byte-for-byte equivalence:** **Yes**, provided "the whole column" ([T-8626-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8626-plan.md#L31)) means `(by - r).max(0)..=(by + r).min(h - 1)` rather than `0..h`. Both [access.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/access.rs#L179-L196) and [market.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/market.rs#L325-L345) clamp `bx` to `0..w`, `by` to `0..h`, index `k = (gx * h + gy) as usize`, and break ties with strict `<` ([access.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/access.rs#L193), [market.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/market.rs#L340)). For `gx` ascending over `(bx - r).max(0)..=(bx + r).min(w - 1)`:
- When `|gx - bx| == r` (including `r == 0`, giving `(bx, by)` once), visiting `gy` in `(by - r).max(0)..=(by + r).min(h - 1)` matches today's inner loop identically.
- When `|gx - bx| < r` (`r >= 1`), `by - r < by + r` strictly, so emitting `by - r` (if `>= 0`) then `by + r` (if `< h`) visits the exact same buckets in the exact same order, ties included.
- At `r == w.max(h)` (the final iteration when no cell matches), neither condition fires in either loop (0 buckets visited).

**Wrong / ambiguous:**
- [T-8626-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8626-plan.md#L31): "Where `|gx - bx| = r`, the whole column" is loosely worded; using `0..h` instead of `(by - r).max(0)..=(by + r).min(h - 1)` would visit out-of-ring buckets and break order/results.

**Missing:**
- Visibility: [kernel.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel.rs#L1045) has `pub use access::*;` and [intercity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L14) imports `super::kernel::*`; the helper in `access.rs` must be `pub` (or `pub(crate)` with a `pub(crate) use` in `kernel.rs`) to be reachable from `market.rs`.
- [T-8626-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8626-plan.md#L37): "no cell at all" is short-circuited before the loop today ([access.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/access.rs#L145), [market.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/market.rs#L295)); only after T-8614 landing 1 (`(c as usize) < real`) can a non-empty grid have zero eligible cells and exhaust `r = w.max(h)` (still handled identically).

**More than needed:**
- [T-8626-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8626-plan.md#L41-L42): comparing `st_part` against a full scan only passes on dense/compact synthetic cities because the existing one-more-ring stop ([access.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/access.rs#L199-L204)) is not guaranteed to match a full scan when the first hit is near a corner of ring `f >= 3` (`sqrt(2)*f > f + 2`). The exhaustive helper-vs-old-loop test ([T-8626-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8626-plan.md#L40)) is what actually proves equivalence.

**Simpler sound way:** None. These are the only two ring loops in `sim/src/` (`git grep w.max(h)`), and one ~10-line perimeter helper is the simplest change that keeps every figure byte-for-byte identical.

**Player case the plan gets wrong:** None once "whole column" is clamped to `(by - r).max(0)..=(by + r).min(h - 1)` (the pre-existing one-more-ring corner inaccuracy for far off-grid stations is intentionally left unchanged).

VERDICT: simplest
