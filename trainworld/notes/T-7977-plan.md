# T-7977: a hover the player has left stops working

Track lead, 12-26, from the code on master (the app's queue, `route_cycle_search`, `StopMemo`). Read, nothing run. **Start after T-7973's part B is on master** (`T-7973-plan-L2.md`): this grows the memory that part makes. Landing 1: Claude Opus, about 150 min. Landing 2 only if the count asks for it. No rule row, no new text.

## 1. Today

A hover's question (a stop, a waypoint, a platform, a loop's tiers) is one call into the track code. The worker hears nothing until it returns: 57 s for line 28 at 573, about a minute for waypoints on line 227 (T-7805).
- The page asks one pointer question at a time and keeps only the newest one waiting (`OneRead`). A hover the player has left still runs to its end.
- An edit made meanwhile waits behind it. `editWaitsBehind` is asked once, before the question starts.

A flag the page sets and the track code reads while it works would be the simplest, but it needs `SharedArrayBuffer`, and so headers that GitHub Pages can't send (`docs/architecture.md`, "Threads"). So the call has to come back by itself.

## 2. The rule

**A hover works for half a second at a time. Between two stretches the worker looks for a waiting edit or a pointer that has moved on, and either one ends the hover. What it had found stays, so asking again goes on from there.**

**Where it stops: between two searches** (landing 1), inside one only if landing 2 is needed. All the long work is in one function, `route_cycle_search`, so there is one place to stop.

**How it goes on: by asking the whole question again.** Every search already made is answered from memory, so the second time runs straight to the first search it hasn't made. Nothing of a half-done hover is kept but finished searches, each true by itself.

## 3. Landing 1, the track code

1. **The memory.** Part B keeps the last eight answers over new crossovers, and only with nothing sketched. It becomes: every search of the question being asked, over existing track too, kept in `route_cycle_search`.
   - The key gets **what is sketched or tried on the map since the last real edit** (those ops, compared as they are; the tried ones are `DryRun::ops`), since a trial build searches on a map with its crossovers laid.
   - Dropped where `StopMemo` is dropped today, and cut back to the last eight when a question ends or another line or target is asked for.
   - A search that was cut by its limit is kept with that limit, by part B's rule.
2. **The pause.** One wrapper for the four pointer questions that try a click (`click_path`, `via_path`, `platform_reach_at`, `exact_drop_at`), around their `dry` (`wasm/edits.rs`). It notes the time. The loop tiers (`loop_tiers`) take the track read-only and stay as they are: give me the longest one on the big save. Once half a second is over, `route_cycle_search` doesn't start a search that isn't in memory: it sets `paused` and answers none. **At least one new search is made per call**, so every call gets further.
   - Clicks, loads, repairs and every other caller never pause.
   - After `paused`, nothing long may start: the place loop in `price_slots`, the filling in `StopPlaces::new`, the rounds of `lay_input`, the waypoint loop in `vias.rs` and the commit in `plan_click` leave at once.
   - **"None" from a paused search is no answer.** The wrapper throws the call's result away. Go through what runs between the search and the wrapper for an `expect` or an assert that takes a none for a fact (`Bound::Check` where `cut_off` says no, `lay_back`), and leave before it.
3. **Nothing half kept** (landing 1 of T-7973's memory, and the rest). The wrapper copies `pick`, `via` and `outcome` at the start of the call and puts them back if it ends paused. So a station's place, a "goes nowhere" or a trial build is kept only by a call that ran to its end. `dry` takes the trial back and restores the issues, the offer, `last_click_tier` and the rest already, paused or not.
4. The wrapper's answer says "not done" in a way no real answer can (a getter `pointer_paused()`, or an answer of a length none has: pick one).

`cut_off` and the floors are asked again in each call. Count one repeat on 5515 and 573: **if what is repeated is over a tenth of a stretch, keep those answers in the same memory.**

## 4. Landing 1, the app

1. `handleQuery` (`workers/clockQueries.ts`): for a pointer question, call; while it says "not done", `await editWaitsBehind()`, and answer `skipped` if an edit waits or the page has let this question go. Otherwise call again.
2. The page lets a question go when `OneRead` gets a newer one for another target, or is told to drop it. It posts a small message with the question's `seq`. The worker's `onmessage` notes it at once, not through the `cs.messages` queue, which is behind the hover.
3. `SKIPPED_QUERY` already means the right thing: the page asks again only if the pointer is still there.
4. **A click on what is being pointed at loses nothing.** The hover ends, its searches stay (nothing has changed yet), and the click finds them. The click itself doesn't pause, so it still takes what the hover had left to do.
5. Between stretches the worker runs its other timers. Name what can run there (`guardedFollowUp`, the pieces of owed train work, the tick) and check that each either leaves the track alone or drops `StopMemo`.

What the player sees: pointing somewhere else, or clicking somewhere else, no longer waits for the last hover. The answer for a slow hover comes no sooner.

## 5. Expected, and landing 2

A click or newer hover waits half a second plus one search:

| Hover | Today, s | After landing 1, s |
|---|---|---|
| line 28 at 573 (big save) | 57 | about 1 |
| line 52 at 9506 (Boston) | 10 | under 1, and gone with T-7973's part A |
| line 60 at 5515 (Boston) | 60 | up to 5.5, since one search takes 5 |

**Landing 2, a search that pauses inside**, only if a search over 1.5 s is left on these hovers after T-7970's landing 2 has looked at what makes one dear. `Pass::search` keeps its labels, its queue and its best trip in locals. They would move into a struct that goes in the same memory under the same key, and the next call takes it out and goes on. Not to be built before I have that count.

## 6. Tests and done

- **The one test that matters:** a test switch pauses at every new search. With it on, each existing test that points at something (station, platform, waypoint, loop) asks until done and gets the answer it expects today, and `pick`, `via` and `outcome` are the same at the end as without pauses. Put the switch where `Bound::Check` is, so no new test name is needed.
- One case: pause a hover, make an edit elsewhere on the same line, ask again: same answer as asked fresh.
- One case: pause a hover, click its target: same line, price and undo as a click with nothing kept.
- `agent_cargo.py test --full`; an expected result that changes is a stop.
- `tree.mjs` on the four hovers of T-7973's table, asked until done: same answers, total work at most 10% over one call. `edit-work.mjs`, typical and big: no step over 5% more.
- Typecheck, and one game run on the big save: point at 573 with line 28 in hand, move away after 2 s and click a stop near the line. Give the seconds from click to line, on master and on yours.
- Memory: the most answers held on 573 and their bytes. Over 50 MB is a stop.
- Changelog: "the game no longer waits for a stop you pointed at before", `--area performance`.
- T-7805 stays open: its hovers still take as long, but hold up no click. Give its two cases' longest single search.

## Production files

- `trainworld/sim/src/track/net/cycle.rs#route_cycle_search`
- `trainworld/sim/src/track/world.rs#StopMemo`
- `trainworld/sim/src/track/wasm/lines.rs#click_path#dry_click`
- `trainworld/sim/src/track/wasm/edits.rs#dry`
- `trainworld/sim/src/track/wasm/platforms.rs#price_slots#plan_click#platform_reach_at`
- `trainworld/sim/src/track/wasm/stop_places.rs#StopPlaces`
- `trainworld/sim/src/track/wasm/turns.rs#lay_input`
- `trainworld/sim/src/track/wasm/vias.rs`
- `trainworld/app/src/workers/oneRead.ts`
- `trainworld/app/src/workers/clockQueries.ts`
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/app/src/workers/clockState.ts`
- `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/docs/architecture.md`, `trainworld/docs/track-and-service.md`, only where they say how hovers are asked
