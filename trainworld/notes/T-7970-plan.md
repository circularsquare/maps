# T-7970: one search lays a trip's crossovers

**Accepted at the end of landing 1 (orchestrator, 12-27 03:19):** edit-work's `planned` step (a new two-stop line far from the others) does 3.6% more on the typical save (225 to 233M instructions) and 3.2% on the big one (1,360 to 1,403M). That is a few milliseconds, for judging a second crossover; the slowest click saves 84,000M. "No step does more work" holds for the other 92.

Track lead, 12-26, from the code in tree t7969 and counts on its WASM. Rewritten the same night after `T-7970-check1.md`: the trip is carried over each cut and laid by today's own code, no search is skipped at the end, and it is for clicks only. **Start when T-7969 is on master.** Two landings, one builder (Claude Opus): landing 1 about 100 min, landing 2 (landing 3 of `T-7935-plan.md`) after a new count. No rule row changes, no new text. `platforms.rs` and `stop_places.rs` belong to T-7973, which may be building: don't touch them.

## Answers to the second stop of 12-27 (track lead; they win over everything below)

I read `lay_rest` and `earns` in the tree: they do what the rule says.

1. **Hiding: yes, with `unlink_ops`, in the same batch after the `DeleteEdge`s.** Call it once with all the crossovers hidden for that question, not once for each: two that share a node are only seen as gone together that way. It can't join track that shouldn't be joined. It acts only where exactly two pieces are left at the node, on opposite sides, with every track of one already paired with its own track across, and it leaves the node's pairs as they are.
   - An older crossover at the same cut: three pieces are left, so it does nothing, and the node is as it was with the older one alone.
   - Two crossovers on one piece at different nodes: its one op for that piece covers both ends.
   - A crossover at a planned node: no link to undo, `DeleteEdge` takes the node out.
   - Where it does nothing and the line still can't get through, the crossover counts as needed. That is at worst one too many, never one too few. No extra code for it.
   - Don't join the pieces up again (`drop_turnback_ops`' second half): the route doesn't need it.
2. **Cost: accepted.** A trip that can't be followed or judged worth it costs its laying, and no new rule for giving up. The limit, for each of the five clicks: **the whole click at most 3% over master's, and 1:0's laying at most 110 G.** Over either is a stop.
3. **No test with three crossovers: fine.** The 30 clicks follow and judge trips of three and four at Boston 5515 and keep them, with master's result. The answer "no" is tested with two (`t6124_shared_crossover_only_while_quicker`, `t7112_her_day56_gets_an_auto_crossover`), and with three it takes the same way back. Say in the report that a "no" for a trip of three has never run.

Left to do: the three tests that failed, `t7112_her_day56_crossover_changes_no_way` and t6315 pass with their expected results as they were; the prints come out; the five clicks counted again; the 30 clicks again, with 52:12481's numbering still the one accepted difference; then the plan's own list (section 6).

## Answer to the first stop of 12-27 (track lead; it wins over what is below it)

You found it: the plan's "the whole trip was cheaper than stopping halfway" is wrong, and D1 and the three tests are right as they stand. Keep all three expected results. The rule you propose is a good first test but not enough for a trip of three or more: with the first laid, the third still needed and the second no longer, a route on the track there is doesn't close, or is far slower than the trip, so the second goes in, then the third, and nothing takes the second off. The same where the third is refused after the second went in.

**The rule: a trip is laid whole and then judged. It stays only if every crossover after its first still earns its 20 s with the others there. Otherwise all but the first comes off, and the game searches as master does.** The first needs no judging: it was laid straight after a search on the track as it was, which is master's own step. So a trip that goes gives master's answer, and a needed crossover can't be lost.

**How, in `lay_input`, for `MidRun::Lay`.** The trip no longer runs over the outer rounds: after the first is laid (`Ok(())`, `laid_for` pushed), one function follows it to its end inside the same round. `trip` and `rounds -= 1` go from the loop.

1. Remember `first = out.mark()` and the length of `laid_for`. Lay the rest one by one with `lay_next` and `after_first`, as now. `after_first` must tell "nothing left" from "can't be followed".
2. Any that isn't laid, for whatever reason: take off all but the first (step 5).
3. All laid: `existing_cycle` on the track there is, ranked with `laid_rank`: `all`. No round trip: step 5.
4. For each crossover after the first, by its own singles (from its index in `laid_for` to the next one's), and, where there are two or more, once more for all of them together: sketch `Op::DeleteEdge` for those singles and `unlink_ops` for all of them at once (a planned node goes with them, real cuts stay, nothing is joined up again), route on what is left, rank with `laid_rank`, and unsketch. With `n` hidden crossovers, `all` has to beat that route by more than `n * XO_TIE_S` (`RouteCost::better_than`; no route counts as beaten). If not: step 5. Nothing from these routes goes into `known`.
5. `unlay_to(first)`, `laid_for` cut back to its length, nothing disabled, `refused` not set. The next round routes and searches as today.

- **Bound those routes**: only one no slower than `all.secs + n * XO_TIE_S` matters, so use `route_cycle_under` with `search_ub` of that limit and `.next_up()`, as `CycleInput` does in `net/cycle.rs` (`search_ub` may become `pub(crate)`). No bound where `all.past`.
- Both sides are real routes ranked the same way. Your version compares one with the search's estimate, which has leans and guessed spots in it.
- Loops, balloons and stops that differ per direction need nothing of their own: `route_cycle_under` and `laid_rank` take the same `CycleInput`.
- This also replaces section 3's step 2 point 3 and "at worst one laying in vain": more can come off now, at about 1 G each. A following search finds what is left of the trip and follows it again, and each search still lays at least one for good, so it ends.
- Left open on purpose: with four or more, two in the middle that are needless only as a pair. Not worth more routes.

**Not letting a search turn both ends at one crossover still to lay.** That would be the truer fix, but the search would have to run trains on past each stop to every crossover it might lay, in the search that already costs 25 G, and every caller's prices would move. Section 4 says don't change the search.

**Cost, my estimate**: at 60:5515:1:0 four routes of at most about 4 G each on top of 71.9, so about 88 (yours: 92). Count the five clicks again. **Stop at the limits in the answers above.**

**Tests.** The three failing ones pass with their expected results unchanged, and so does your addition to t6315 with its counts of searches. New, in `t6124_shared_crossover_only_while_quicker`'s scene (A at 700 m, B at 1,450 m): a line that also needs a third crossover, for a lane change to a waypoint or a stop on the other track, so that the trip has three and only two are worth it. Expected: what a search after each one lays (print it once by never following a trip). If no such scene shows up within 20 minutes, leave the test out and say so in the report. Then the 30 clicks against master again: 52:12481's numbering stays the one accepted difference; any other is a stop.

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

**While a player's edit lays crossovers, the trip a search found is followed to its end: each of its crossovers is laid in turn, and the game searches again only once they are all laid or one of them can't be.**

The last search stays. It is what says that nothing better is left, and it catches a trip that came out slower than it was priced, so the answer rests on the same question as today.

## 3. Landing 1

Paths under `sim/src/track/`.

**Step 0, prints, before any change.** For 60:5515 both platforms, 50:4991, 52:12481, 245:4961, each round: `p.laid` (piece, part, keys, place), what was laid (its spec), and whether it was refused. Then answer: is round n+1's crossover round n's second one, at the same spot? **If the rounds are mostly of different trips, stop and send me the table.** Take the prints out before the last build.

**Step 1, a trip goes over a cut** (a small function on `Proposal`). `TrackRemap` (`world/remap.rs`) already carries stored paths over a cut: `path` for entries, `place` for a spot on a piece. The proposal gets the same for the cuts of what was just laid: `cycle.runs` through `path`; each candidate still to lay through `place`, with its part counted on the piece it is then on.
- For a turn at a stop (`reverses` at the crossing), piece and part are those of the carried entry that arrives at the stop.
- A lane change whose own part was cut can't be carried (`path` would run both tracks over both halves): None.
- Take the cuts from the sketch that made them. If the sketch doesn't hand them out, build them from the `Op::Split`s in `out.ops`, in the one place that builds a `TrackRemap::Split` today.

**Step 2, `lay_input` (`wasm/turns.rs`), only for `MidRun::Lay`.** After a round lays its crossover, it keeps the rest of the trip, carried. The next round, with a trip in hand:
1. does not route (`existing_cycle`) and does not search;
2. takes the trip's next candidate and does what a round does with one: the `laid_for` question (`Asked::of` on the carried trip), `lay_candidate` with the carried trip, `on_dropped`, `laid_for.push`;
3. **lets the trip go where anything but "laid" comes out** (can't be carried, asked for already, refused, laid nothing, a spot the player removed). What this one candidate laid comes off, what was laid before it stays, nothing is disabled and `refused` isn't set. The next round routes and searches as today, and finds and handles that refusal itself.

With the last candidate laid the trip is done, and the next round is today's.

What this keeps, against the check's points:
- **Built or blueprint** (R56): `lay_candidate` gets `built` as today, and `lay_specs` isn't used. No look over the whole network.
- **Spots, scissors, half a part each:** `lay_candidate` runs on the map with the earlier ones laid, as in today's next round, so it takes the spot today's round takes for the same trip.
- **Refusals:** at worst one laying tried in vain per search (about 1 G against 9 to 25), and never two in a row without a search between.
- **Loops:** the search after the trip still runs, so a second lap sees the first lap's crossovers as real.
- **Loads and repairs** (`UntilClosed`, `OwnTrack`, `LastTry`, `Never`) are as today: they offer other crossovers once a cycle closes, so a round in between matters there.

`mark_closed` is set by the first round that routes again. **One case to look at:** today a cycle that closes halfway through a trip is remembered, and with nothing better found later, what came after it is taken off. With the trip laid whole that middle is never priced. (Wrong here until 12-27: "the whole trip was cheaper than stopping halfway". See the answer at the top.) If step 0 shows a trip that master cut short like that, send it to me.

Expected: 1:0's trial build 173 to about 77 G, 0:3's 68 to about 32. Pointing at 1:0: 298 to about 200, and to about 160 with T-7973's landing 1.

**Same answers.** A copy of `clicks.mjs` in the builder's scratch, with two additions: a case can be a platform (`60:5515:1:0`, by `platform_stop`, as in `shorelead/t7973/tree.mjs`), and the hash also takes the saved track (as `scratch/t7757/compare-saves.mjs` does), which has each crossover's spot, and the money the click took. 20 clicks on Boston, the five of step 0 and both platforms among them, and 10 on the big save, master against yours. **Any difference is a stop**: send me the case with both trips, their seconds and the spots.

## 4. Landing 2

Landing 3 of `T-7935-plan.md`, its three points as they stand (section "Landing 3"), about refusals. Its point 3 (a refused crossover stays refused after a cut) uses step 1's function. **Count again first**: the same five clicks on landing 1, with how many rounds end in a refusal. If refusals are under a tenth of what's left, don't build it; send me the count.

With that count, print for the dearest search of each click: labels held, `settled`, how many passes one search takes, and how many labels were settled before the first full trip. On 0:3 `Pass::search` itself is 64 of 157 G, and the room checks are small. So the search visits too much, and this says whether a better lower bound would help. **Don't change the search.**

## 5. What this doesn't reach

The goal is 2 s, about 10 G. After both landings and T-7973's first, 1:0 is still at about 160 G: 73 for pricing the platform's places, 25 for the search that finds the trip, 28 for the two that say nothing more is left, and the rest around them. Two things are left, both for T-7973's landing 2 or after it:
- The trial build's first search may be the one the winning place was priced with (24.7 and 24.9 G). If the inputs are equal, that trip can be handed on, from hover to trial build to click. T-7973's builder has `platforms.rs`, so it is looked at there.
- One search costs 25 G. That needs the numbers of section 4.
- The two last searches could go only with a proof that nothing better is left. The check showed mine had holes (the 1.5 s for a stop at another platform, second laps), so not here.

## 6. Tests and done

- In an existing test that lays two or more crossovers for one stop click (`reach_tests.rs`, `t6315_relay_cost_matches_the_charge_and_leaves_no_unused_blueprints` or a neighbour): the searches are counted (`SEARCH_COUNTS`), one for the trip and one after it, with master's line, spots and price as the expected result. One case where the second crossover has no room beside the first: it ends as on master. No new test name.
- Each landing: `agent_cargo.py test --full`, `track-rules.mjs`, `agent_cargo.py wasm`, `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step does more work. An expected result that changes is a stop.
- Loads aren't touched, so no save check beyond the landing's own.
- Changelog: T-7935's item, if it isn't there yet: "clicking a stop is faster on big connected networks when it builds crossovers", `--area performance`.

## Production files

Landing 1:
- `trainworld/sim/src/track/wasm/turns.rs#lay_input#Laid`
- `trainworld/sim/src/track/net/propose.rs#Proposal`
- `trainworld/sim/src/track/net/cycle.rs#search_ub`
- `trainworld/sim/src/track/world/remap.rs#TrackRemap`
- `trainworld/sim/src/track/world/history.rs#sketch`
- `trainworld/sim/src/track/wasm/tests/reach_tests.rs`

Both: `trainworld/changelog/next.json`

## Landing 2's files (claimed when landing 2 starts, after T-7959 is on master: it holds crossovers.rs)

- `trainworld/sim/src/track/wasm/turns.rs#lay_input#Asked`
- `trainworld/sim/src/track/net/propose.rs#Candidates#cands#far_cand#into_cands#turn_fits`
- `trainworld/sim/src/track/net/xo_room.rs#turn_room`
- `trainworld/sim/src/track/wasm/crossovers.rs#spot_past_split`

## Fixes from the second check (T-7970-check.md, 12-26; they win over the text above)

1. **The cuts come from the sketch**: it already gets them back (`Touch.cuts`, the exact `TrackRemap::Split`) and drops them. `sketch` returns them; building them again from `Op::Split` is not possible, since the lengths are gone by then. Production files gains `trainworld/sim/src/track/world/history.rs#sketch`.
2. **What can't be carried ends the trip**, and the next round searches as today: a remaining crossover whose span lies across a cut (one at a node included), and any trip once `lay_join` has put a blueprint node into a built piece before its split.
3. A round whose carried crossover was dropped doesn't count against `LAY_ROUNDS`.
4. **Step 0 also prints a cycle that closes halfway** (`best_closed`, and whether `unlay_to(mark_closed)` fired): the check says skipping it can change an answer, when the second crossover makes the trip slower than the half-way one. One such case in the clicks: stop and tell the track lead.
5. **The comparison** calls `a.save()` and `a.cash()` itself (the script named in the text doesn't exist) and takes master's build by its full path. The carried trip can differ from what a fresh search would find after the first cut, so the comparison decides: **any difference in the clicks or in a test's expected result is a stop**, never an accepted change.
