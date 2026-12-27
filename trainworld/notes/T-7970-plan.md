# T-7970: one search lays a trip's crossovers

Track lead, 12-26, from the code in tree t7969 and counts on its WASM. **Start when T-7969 is on master.** Two landings, one builder (Claude Opus): landing 1 about 100 min, landing 2 (landing 3 of `T-7935-plan.md`) after a new count. No rule row changes, no new text. `platforms.rs` and `stop_places.rs` belong to T-7973, which may be building: don't touch them.

## 1. Four questions, one trip

Boston, line 60 at 5515, platform 1:0, trial build (`artifacts/trainworld/scratch/shorelead/t7973/rounds.mjs`, output `rounds.txt`; billions of WASM instructions). One call of `lay_input`, 166 G:

| Round | Route on what's there | Search with new crossovers | Then |
|---|---|---|---|
| 1 | kept | 24.9 | lays one crossover |
| 2 | 0.9 | 24.9 | lays one |
| 3 | 9.7 | 24.8 | lays one |
| 4 | 9.7 | 24.8 | lays one |
| 5 | 4.2 | 14.2 | nothing more; `lay_far_end` lays one |
| 6 | kept | 14.0 | nothing more; `lay_far_end` tries one and takes it off |

Platform 0:3 is the same with three crossovers: 12.7, 12.7, 12.6, then 9.3 for "nothing more". Nothing was refused in either.

So they aren't one question asked four times, and a kept answer can't serve them: the map differs each time. But each search finds a **whole trip**, with every crossover it needs (`Proposal::laid`). `lay_input` lays the first and throws the rest away, because laying it cuts pieces and the other candidates name pieces by id.

That each round lays the next crossover of the *same* trip is read from the code and these counts, not seen. Step 0 checks it.

## 2. The rule

**A trip found is laid whole. The game searches again only where a crossover of it can't be laid, or where the trip as laid is slower than the search said.**

Why the last search can go too: the trip found was the cheapest of all, each new crossover charged 20 s (`XO_TIE_S`). A trip that beats it once it is laid would have had to beat it then, unless the laid one came out slower than its estimate, and then by no more than that difference.

## 3. Landing 1

Paths under `sim/src/track/`.

**Step 0, prints, before any change.** For 60:5515 both platforms, 50:4991, 52:12481, 245:4961, each round: `p.laid` (piece, part, keys, place), the trip's `cost_s`, what was laid (its spec), the laid trip's `laid_rank`, and whether it was refused. Then answer: is round n+1's first crossover round n's second, at the same spot? How far is a laid trip from its estimate, charges taken off? **If the rounds are of different trips, stop and send me the table.** Take the prints out before the last build.

**Step 1, `lay_input` (`wasm/turns.rs`).** With `p` in hand and more than one crossover in `p.laid`:
1. On the map as it is, lay each candidate of `p.laid` by itself with `lay_candidate`, read its `CrossoverSpec` from `out.specs`, and take it off (`unlay_to`). Specs are places on the ground, so a cut doesn't change them.
2. Lay them all with `lay_specs`, in the trip's order. Each goes into `laid_for` with its own `Asked`, worked out before the first is laid.
3. **Anything else goes today's way**, with nothing left over from the try: a candidate that is refused, lays nothing, lays more or less than one spec, or is on a spot the player removed (`on_dropped`), or a spec that no longer fits beside the others. Then only the first is laid, as now, and the refusal handling is untouched.

A trip with one crossover goes today's way.

**Step 2, the last search.** After a trip was laid whole, route once on what's there (`existing_cycle`, as each round does now). If that trip isn't `past` where `p` wasn't, and its `laid_rank` is at most 1 s over `p`'s cost without the charges, don't call `propose_cycle`: go straight to what an empty `p.laid` does now (`lay_far_end`, or done). Otherwise search as now.
- Not for `MidRun::LastTry`: it searches with other candidates and its own saving to beat.
- `UntilClosed` and `OwnTrack` offer fewer candidates once a cycle closes, so the reasoning holds for them too.
- After `lay_far_end` lays one, the search stays: that crossover was never offered to the first search.
- `Bound::Check` runs the skipped search and asserts it lays nothing, or gains no more than the 1 s.

Expected: 1:0's trial build 173 to about 60 G, 0:3's 68 to about 25. Pointing at 1:0: 298 to about 185, and to about 145 with T-7973's landing 1.

**Could an answer change?** Yes, in two ways, and both have to be looked at: a later crossover's spot was chosen beside the earlier ones and is now chosen on the clear map; and a near tie within 1 s. `clicks.mjs` (scratch `t7912lead`) prints a hash of stops, paths and plan per click: 20 stop clicks on Boston, the five of step 0 among them, and 10 on the big save, master against yours. **Any difference is a stop**: send me the case with both trips, their seconds and the spots.

## 4. Landing 2

Landing 3 of `T-7935-plan.md`, its three points as they stand (section "Landing 3"), about refusals. **Count again first**: the same five clicks on landing 1, with how many rounds end in a refusal. If refusals are under a tenth of what's left, don't build it; send me the count.

With that count, print for the dearest search of each click: labels held, `settled`, how many passes one search takes, and how many labels were settled before the first full trip. On 0:3 `Pass::search` itself is 64 of 157 G, and the room checks are small. So the search visits too much, and this says whether a better lower bound would help. **Don't change the search.**

## 5. What this doesn't reach

The goal is 2 s, about 10 G. After both landings and T-7973's first, 1:0 is still at about 145 G: 73 for pricing the platform's places, 25 for one search and the rest around it. Two things are left, both for T-7973's landing 2 or after it:
- The trial build's first search may be the one the winning place was priced with (24.7 and 24.9 G). If the inputs are equal, that trip can be handed on, from hover to trial build to click. T-7973's builder has `platforms.rs`, so it is looked at there.
- One search costs 25 G. That needs the numbers of section 4.

## 6. Tests and done

- In an existing test that lays two or more crossovers for one stop click (`reach_tests.rs`, `t6315_relay_cost_matches_the_charge_and_leaves_no_unused_blueprints` or a neighbour): the searches are counted (`SEARCH_COUNTS`), one for the trip; and the same line, spots and price as with the old way. One case where the second crossover has no room beside the first: it ends as on master. No new test name.
- Each landing: `agent_cargo.py test --full`, `track-rules.mjs`, `agent_cargo.py wasm`, `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step does more work. An expected result that changes is a stop.
- Loads lay crossovers through `lay_input` too, so `held-saves.mjs --landing` runs at the landing.
- Changelog: T-7935's item, if it isn't there yet: "clicking a stop is faster on big connected networks when it builds crossovers", `--area performance`.

## Production files

Landing 1:
- `trainworld/sim/src/track/wasm/turns.rs#lay_input`
- `trainworld/sim/src/track/wasm/crossovers.rs#lay_specs`
- `trainworld/sim/src/track/wasm/tests/reach_tests.rs`

Landing 2:
- `trainworld/sim/src/track/wasm/turns.rs#lay_input#Asked`
- `trainworld/sim/src/track/net/propose.rs#Candidates#cands#far_cand#into_cands#turn_fits`
- `trainworld/sim/src/track/net/xo_room.rs#turn_room`
- `trainworld/sim/src/track/wasm/crossovers.rs#spot_past_split`

Both: `trainworld/changelog/next.json`
