# T-6317 design round: what a station spread is worth and charges (12-13, read-only)

**Simplest model.** A spread re-lays some of a piece's tracks over the platforms and both S. Price those moved tracks the way the game prices any track: `tracks_share(k)` of double, where k is how many of *this piece's tracks the spread moves*, never the piece's own track count. The drift in both failures (T-3976 at planning, the re-review's finding 1 at Construct) comes from dividing by the piece's count n, which every plan and every Construct changes. k counts only moved tracks, so a track nobody moves never touches the price.

**Invariant.** Built value = the rule applied to the moved tracks that are built now. Quote = the rule applied to every moved track Construct will have, minus built value. After Construct those two sets are the same, so Construct charges exactly the quote. Planning adds nothing to the built set, so built value never moves.

**Options**
- (a) Fixed 0.5 per moved track. One line, no branches. But it is a second rule: a triple's spread 1.5 against the track's 1.4, a single 0.5 against 0.6, a quad 2.0 against 1.8. The rule players reason about changes, so it needs Anita. Rejected.
- (b) One function by count, called with the built count for built value and built+planned for the quote. Exact only if the count is the moved count. With the piece's count n (today's averaging), a third track that the spread doesn't move still lowers the double's value at Construct. Then the only way out is a recorded lie (Construct charges less than the quote by f(0.067K + X/3)).
- (c) = (b) with k = moved tracks per piece. This is the pick. Moved tracks can differ in length (outer S runs are longer), so the general form is tracks_share by length: the longest moved track pays the single share, each other one pays the 0.4 step, as a fraction of the piece times its double price. When every fraction is equal, that is exactly f x tracks_share(k).

**Cost in code (c).** `pushes_price` keeps per piece two (longest, total) fraction pairs, one over all pushes and one over built pushes. Each pair is priced by one helper. The tree's if/else goes, along with its reads of `edge_planned`, `built_edge_cost` and `built_tracks` (those functions stay: other readers). About +15/-8 lines in spread.rs and cost.rs. No signature changes; `spread_split` and `edge_add_price` are untouched.

**What a player sees.** No change wherever a spread moves every track of its piece (most spreads: single 0.6, double 1.0, triple 1.4, quad 1.8 of the double price over the moved length). Moving 1 track of a double or wider piece costs a single's 0.6 (master 0.5). Moving 2 of a triple costs 1.0 (tree 0.93). Road crossings leave the spread price, because they are paid once with the piece. Planning a track beside a station never changes built value, and Construct charges what the blueprint total showed.

**Old saves.** Spread value is computed at load and never stored, so cash doesn't move. Built value and upkeep shift only for partial spreads and pieces with crossings, the same kind of shift T-6317 already makes for 3+ track pieces.

**Needs Anita?** No new ask. It applies the rule she agreed to (a-2026-12-13-45) to the moved tracks. Mention the partial-spread figure (0.5 -> 0.6) in T-6317's existing ack and changelog item.

## Pick: (c)

Fix for the worker:
1. cost.rs, beside `tracks_share`: `pub fn tracks_share_by_len(longest: f64, total: f64) -> f64 { SINGLE_TRACK_COST * longest + TRACK_SHARE_PER * (total - longest) }`. Doc: tracks_share for tracks of different lengths, each length a fraction of the piece; equals `tracks_share(n)` when all n are 1.
2. spread.rs `pushes_price`: revert the tree's if/else. For each push work out `fraction` as now. Then add it to a small per-piece list of `[all: (max, sum), built: (max, sum)]`. Add to `all` unless the piece is off blueprint (today's skip). Add to `built` when the piece is built and this push's track is not planned (master's test).
3. Each piece then adds `D * tracks_share_by_len(max, sum)` to `all` and to `built`, where `D = cost::track_cost_s(len, vert, water, terrain, 1.0, kind)` (the price of double, as `planned_cost` in compile.rs gets it). No road crossings.
4. Tests: re-point T-3976's assertion so that planning a third track, moved or not, leaves the double's built value equal (1e-9) and Construct's charge equals the quote (1e-6). Add one new assert: a one-track push on a double is 0.6 x the double price over its fraction.

PLAN CHANGE: notes/T-6317-plan.md mid-build call: "a spread piece's built value is the price of its built tracks alone" becomes "a spread prices its moved tracks by the track rule over their own count (`tracks_share(k)`, k moved, not the piece's count), built ones for built value, all for the quote; road crossings stay with the piece".
PLAN CHANGE: DECISIONS.md 2026-11-30 (T-3976, T-4940) lie: "priced as their share of its price per metre" becomes "priced as laying that many tracks (0.2 + 0.4 per moved track) over the platforms and both S, without road crossings".
PLAN CHANGE: T-6317's ack and changelog item gain one line: moving one track of a double for a station now costs as a single track (0.6 of double, was 0.5).
