# T-7139 design: can a stop click search only near the new stop?

d7139, 12-19, master 852e4945a. Read and Node probe only (artifacts/trainworld/scratch/d7139/probe.mjs, probe.log).

## For Anita
- **Goal:** adding a stop should take time for the bit of line it changes, not for the whole line or the whole map.
- **Today:** the game tries the new stop in every gap of the line (up to 16 on Seoul L14) and plans the whole
  round trip again for each one. Like re-threading a whole necklace 16 times to see where one bead fits best.
- **Idea 1, fix only the two neighbours:** keep the old route, re-plan only "previous stop, new stop, next stop".
  Answers can change (the best plan may switch platform earlier), and on Seoul that stretch alone took 1-3 s: with
  no way through, the search wanders the whole map before it gives up.
- **Idea 2, a phone book** of the best way between neighbours, for every platform: exact, but any track change makes
  it stale, and building it costs more than one click does today.
- **Idea 3, a fence** around the stop: answers change when the right route goes outside it. **Idea 4, a progress
  bar:** the wait feels better but stays as long.
- **What I'd do:** keep today's answers. Finish the piece being built now, which spots gaps that can't be reached
  without searching them (10-30% off). Next, the same trick for the other "no way" questions a click asks (a
  guess: 10-25% more). Idea 1 only if you're happy for some stop placements to change.

## The simplest model, and what breaks it
Model: a line is a chain of hops. Inserting X between A and B replaces hop A-B by A-X-B, so price the slot as the
stored route minus A-B plus a search of A-X-B, the rest kept. Invariant it would need: each slot's price and route
are master's. Every break below was checked against cycle.rs `Pass::search` and platforms.rs `price_slots`:
1. **Two changed hops, not one.** On a two-way line `slot_cands` puts X in both runs, so A-X-B and B'-X'-A' change.
   The far end of the line joins them. Bound exactly: only with the middle's cost from every way of standing at B
   to every way of standing at B' (break 2's tables).
2. **The boundary is a choice the whole line makes.** A search state is (start, entry, layer, turn state). The best
   new cycle may stand at A or B on another platform or facing the other way, or move an Auto stop further off
   (it leans on its platform by only 0.05 s, `AUTO_MOVE_TIE_S`). The stored route fixes all of that, so the splice
   is an upper bound, not the price. Exact fix: per-hop tables from each stop state to each next-stop state, chained
   min-plus. Cost: one search per source state per hop (about 20-36 sources at Seoul's 9-13-platform stations,
   each searching until every target is reached or ruled out). That's more than a click today, and stale after any
   track edit, since a hop may wander anywhere. Storing it is worse than deriving it.
3. **Line-wide couplings in the search's own rules:** `shunt_m` is the train that fits every stop's platform
   (`cars_fit`), so a shorter new platform changes every shunt and turnback room test. `shunt_walk` and the `own`
   check read the run's whole stop list. `stubs_use_single` judges the whole path at close. A loop's lap 1 mirrors
   lap 0, and `simple_split` can re-split one-way stops line-wide. Bound exactly: each is a cheap test, and when it
   fires, fall back to master's search.
4. **End slots:** the first slot changes the start entries. Both end slots change the terminus stand, the run-end
   turn, the first-stop reverse rule and each stretch's lenders (`Lends`), so the old end hop is re-searched under
   new rules. They also run a turnback proposal over the whole line (Daebang slot 0: 280,495 states). Local only if
   the proposal is.
5. **Proposals lay crossovers anywhere** and count a crossover used twice once (`recount`, not additive). Geumjeong's
   winner is a proposal. Not bounded.
6. **Master's answer is its 200,000-state cap and its slot order.** Routable slots settle 20k-165k (L14 Yongsan slot
   0: 164,192). A capped search answers None and the click takes the proposal. A cut search skips its proposal
   (E34), and `best` comes from the slots before. A smaller search agrees only where it proves master's search had
   nothing more to find. Splicing a witness under the bound saves no settled state: A* already stops at the optimum.
7. **Ties:** among equal-cost routes, master's heap order (f, entry order, layer, label) picks one. A spliced search
   picks by its own order, so the route can differ even when the price matches.
Breaks 1-3 are exact only at a cost above today's; 6 and 7 can't be made exact by a smaller search at all.

## Measured (Node, master WASM, Seoul day 113, everything undone)
| Target | Master click | Neighbours A, B | 2-stop line A,B made | Click X onto it | 3-stop line A,X,B |
|---|---:|---|---:|---:|---:|
| L14 Yongsan | 7.41 s, NoRoomForCrossovers | Yeongdeungpo, Seoul | 6.26 s | 2.81 s, LinePath | 2.47 s, ok |
| L14 Geumjeong | 6.23 s, LinePath | Gunpo, Anyang | 2.46 s | 1.66 s, ok | 2.02 s, ok |
| L15 Yongsan | 8.12 s, LinePath | Yeongdeungpo, Seoul | 7.07 s | 3.24 s, LinePath | 2.75 s, ok |
| L14 Daebang | 6.61 s, ok (after Seoul) | Yeongdeungpo, Seoul | 6.50 s | 1.06 s, ok (before Yeongdeungpo) | 1.66 s, ok |
- The stretch alone costs 16-50% of the master click (1.06-3.24 s against 6.23-8.12 s), turnbacks and the click's
  own overhead included. Most is failing questions exploring the network: making a 2-stop Yeongdeungpo-Seoul line
  takes 6-7 s.
- The stretch's answers differ from master's on 2 of 4: Geumjeong is accepted locally but refused by master, and
  Daebang goes before Yeongdeungpo, where master puts it after Seoul. That's breaks 2 and 4 seen.
- **Not measured: states.** The WASM has no search counts, and helpers don't build. Guess, from master's routable
  whole-line searches (20k-165k states over about 30 hops): a splice of 2 of 30 hops settles about 1,500-11,000 per
  slot when it closes. When it doesn't close it explores up to the cap, which is the 1-3 s above.

## Other candidates
- **Precompute per line** (break 2's tables): exact, and the real "grows with the edit" model, but slower than
  today on the first click after any track edit, and it repairs derived state after every edit. Caching it per
  line, repaired after edits, is the same tables; the hover-to-click cache (T-6972) already covers the cheap case.
- **Smaller search area:** changes picks where the best route leaves the area (T-7103's fixture: the only
  express-to-local crossover past C). Not exact. **Showing progress** saves no work.
- **Prove "no" without exploring:** exact. T-7103 covers slots priced with no bound. What's left on the four clicks
  is 3 capped searches outside that: the commit's crossover search on L14 Yongsan, `check_detour_offer` on Daebang,
  and Geumjeong's winning slot 11. Those are the next design round, the same way.

## Relation to T-7103, files, size
- T-7103 stays and isn't replaced. A local model would still need it: its failing local questions are the 1-3 s.
- If she wants the non-exact local rule anyway (a big design: it changes where stops go): platforms.rs
  `price_slots`, a fixed-ends segment search in cycle.rs (`Pass` with one start and one target state), lines.rs
  `best_runs`, docs/track-rules.md stop-placement rows. About +150 lines, roughly 120 min (T-7103's own estimate is
  85 min for +80). Picks change, so it needs her yes and a Seoul and Asia pick diff.

VERDICT: not exact: master's prices hang on line-wide choices (platforms at the neighbours, both runs, train
length), its 200,000-state cap and slot order, and its tie order. A search of A-X-B alone can't reproduce them, and
the exact repair (per-hop tables) costs more than today.
