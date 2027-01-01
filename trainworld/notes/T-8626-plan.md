# T-8626: a city's network loads without walking the whole grid for every far station

Filed from T-8614's builder. For 0.6: a small change in the demand module, same figures. It lands after T-8614's landing 1, which changes one line in the same loop.
The task's names are wrong: `adk` is Dakhla Oasis in Egypt, and `dam` is Dammam in Saudi Arabia (Damascus is `daa`). Please correct the title.

**What a player sees.** On the big save, Dakhla's figures come late after opening, and again after each edit to stations or lines in Cairo or the Nile valley,
and its demand worker does nothing else meanwhile. The browser does wait: the app hands each city only the stations within 30 km of its box, but Dakhla's box is
691 by 1,043 km and holds 2,188 of the save's 5,855 stations. Most are hundreds of km from its nearest cell.

**The rule.** Finding a station's nearest cell costs about as much as the buckets it has to look at, however far the cell is.

**Cause.** `sim/src/demand/kernel/access.rs`, `build_access`, the `a.st_part` block (about lines 172-210). Only cities with land parts run it (34 of the save's 103).
It looks at 1 km buckets in growing rings around the station. For ring r it loops over the whole square, (2r+1)² buckets, and skips all but the edge. So a station
300 km out costs the sum of all those squares. `set_network` runs it once for commutes and again for everyday trips (`api/setup.rs`, `everyday.rs` about 1526-1538).

**Counted** (buckets looked at per `build_access`, big save, `artifacts/trainworld/scratch/t8292p/rings.py` and `rings.json`):

| | whole network (native tests) | as the app sends it | the ring's edge only, as the app sends it |
|---|---|---|---|
| Dakhla | 57.7 billion | 21.0 billion | 0.20 billion |
| Dammam | 13.7 billion | 0.67 billion | 0.02 billion |
| all 103 cities | 74.1 billion | 21.7 billion | 0.23 billion |

Not timed in the browser. From the native minute for 57.7 billion, Dakhla is roughly 20 s a layer, so 20 to 40 s of one worker. Dammam is a second or two: nobody
would notice that one. Every other city is under 8 million.

**Change.** One helper that visits only ring r's own buckets inside the grid, used in both places that have this loop:
- `access.rs`, as above;
- `sim/src/demand/intercity/market.rs`, about lines 326-347 (the market's site land parts; it stops early by distance, so it costs less today).

Order: gx ascending, then gy ascending. Where |gx - bx| = r, the whole column; otherwise only gy = by - r and gy = by + r, each only if inside the grid. At r = 0 it is one
bucket, once. That is today's order, and ties are settled by a strict `<`, so every station gets the same cell. **No figure changes.** Both stopping rules stay as they are.

**First read, before coding:** T-8614's landing 1 as it landed. It adds `&& (c as usize) < real` to the inner test in `access.rs`; keep it. Check that the two bucket indexes
(`gx * h + gy`) are still the same in both files, so one helper fits both.

**Cases:** station inside the grid; on its edge and in a corner; off the grid (clamped); a grid one bucket wide; a far station with one cell; two cells at equal distance; no cell at all.

**Tests:**
- the helper against the old double loop on small grids, every start bucket and every ring, same buckets in the same order;
- `st_part` against a full scan over all cells, on a city with land parts (beside `access_matches_a_full_scan` in `kernel/tests.rs`, which has none).
  If the one-more-ring stop ever differs from the full scan, keep today's answer and say so: this task changes no figure.
No changed expected results are approved.

**Checks:** module tests, `check`, WASM, gates. Run `rings.py` again only if the shape of the loop changed. Compare a big save's per-city figures before and after: they must be equal.
The full Rust run is the landing's. Docs: none. Changelog: one line for a player with a big save, if Anita's list takes it (the wording is hers to see).
Sonnet can build it; an Opus review before it lands.

**Not in this task:** whether Dakhla needs 2,188 stations at all. Its box reaches the Nile, and the app cuts by box (`cityReach`, `demandClusters.ts`). With the loop fixed this no longer matters.

## Production files
- trainworld/sim/src/demand/kernel/access.rs: small
- trainworld/sim/src/demand/intercity/market.rs: small

Safe for 0.6 by about 15:00 on January 1: yes, if T-8614's landing 1 is in first. Same figures by construction, two files. If T-8614 slips, land this alone and let T-8614 rebase its one line.

## After the plan check (Neon, January 1; notes/T-8626-check.md)

- "The whole column" is `(by - r).max(0)..=(by + r).min(h - 1)`, never `0..h`; between the two edge columns first `by - r`, then `by + r`, each where it is inside the grid.
- The helper must be reachable from `market.rs`: `pub(crate)` with `kernel.rs` passing it on.
- The proof is one test of the helper's buckets and order against the old loop, small grids and corners included; the comparison of `st_part` with a full scan is dropped.
