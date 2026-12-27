# T-8006 and T-8003: a click calls off the question the worker is busy with

Planned 12-27 from master (db72c81cb), by reading. Step 0, the browser test, was run 12-27; the check's fixes (`T-8006-check.md`) are in. One task covers both ids. One landing, Claude Opus. No rule row, no new text, no save change. **[read]** = seen in the code or in a note's counts, **[tested]** = step 0, **[guess]** = not proved.

## 1. The rule

**A question that changes nothing can be called off at any moment, also in the middle of a search. A click calls off every one that is running, except the one that is working out that very click. What was called off leaves nothing behind and is asked again only if somebody still wants it.**

## 2. The questions

Seconds: the hovers were timed at 3.6 to 5.4 G a second (`T-7977.md`), so **2 s is about 7 G**. The 34 s of the loop buttons was converted at 8 G/s; at the timed speeds it is 50 to 75 s.

| Question | Asked by | Stops today | Longest known, for a click |
|---|---|---|---|
| `clickPath`, `platformReach`, `viaPath` | pointing at a stop, platform, track | every half second, between two places and before the trial build | 28 G (5515), 87 G (its platform 1:0), 71 G (227 at 5248), 142 G (line 94 at 5069, one search; T-7993 removes it) |
| `loopTiers` | 0.6 s still on a stop of the line, or a right click | only before it starts | 273 G (line 35), 204 (227), 185 (89) |
| `previewStation` | station tool | before it starts, behind an edit | 0.06 s |
| track previews | track tools | an outdated one is dropped before it starts | about 1.1 s (500 pieces, Asia) |
| `rebuildQuote` | the Rebuild button | no | 3.0 to 4.1 s from click to price (500 pieces, Asia) |
| `lineProfile`, trips, typical day | panels, timers | work in pieces | short |
| `removal`, `oneWays`, `trackWays`, `routeFaults` | delete tool, arrows, a line's panel | no | never counted. They can route a line, so a line with a waypoint no train reaches could cost up to 142 G **[guess]** |
| `lineDetours`, `markerTiers`, `droppableCrossovers`, prices, accounts | panels, map | no | no long wait in any note; the first two were timed in ms |

This landing covers the first two rows, the only ones known to be over 2 s because of a search. The `removal` row can join later with one word in a list (section 3, point 5), after a count. `rebuildQuote` is many trials and no long search: not this task.

## 3. The design

1. **How the worker hears it.** Today it comes back every half second and looks in its message queue (`messageWaitsBehind`). That can't be done from inside a search: messages only arrive once WASM has returned. Shared memory needs headers GitHub Pages can't send. What a worker can do while WASM runs is a synchronous read of an object URL: **the page makes a small one, sends its address with the question, and revokes it to call the question off; from then on the read fails.** The Content-Security-Policy in `index.html` doesn't limit such reads **[read]**. It works in Chrome, Firefox and Playwright's WebKit, also from an imported function while WASM runs **[tested]**. The blob needs a type (`text/plain`): without one Firefox writes an XML error to the console at every read.
2. **One owner: `Hover` (`sim/src/track/hover.rs`).** New: `called_off()`. Not armed: false. Armed: it calls the page's read through one imported function beside `performance.now` in `clock.rs`, 20 times the last read's length after that read, **at least 200 ms and at most 1 s**. The upper limit matters: in Firefox and WebKit a read waits for a busy page, and one held for 1 s would otherwise put the next look 20 s away. Once true it stays true until the question ends.
3. **Read in one place:** the top of the loop in `Pass::search`, when `settled & 1023 == 0`: return None if called off. `settled` is 0 on the first turn, so every later search of a called-off question ends at once and the rest of the trial falls through quickly. Cost per turn: one mask and one branch; every 1,024 turns a clock read; a real read 5 times a second. A label costs about 40,000 instructions (142 G for 3.6 M), so this can't be measured.
4. **Nobody takes that None for an answer.** `Hover::paused()` is also true when called off, so every place T-7977 guarded is guarded already. `step` returns None first thing when called off, and doesn't store a step that was called off while it worked. `leave()` reports it as a pause, so the places finished before stay for the next time.
5. **The worker:** `handleQuery` keeps a list of the questions that may be called off (the three hovers and `loopTiers`). For those it does `begin_question()`, then the call in a `try` with `end_question()` in its `finally` (true: called off), and answers `skipped`. An error can so never leave the owner armed for a real edit, undo, load or Construct. After a panic the model's borrow is still held and `end_question()` throws too: catch that one, so the panic's own error is the one reported (the repair's new model starts unarmed). Only this arms the owner, so a click, a load, a repair and owed train work can't be stopped. `loop_tiers` needs no change in Rust.
6. **The page:** a new small file `workers/stopSign.ts` with two signs, each an object URL made when first needed and again after it was revoked.
   - Pointer sign: carried by the hovers and by the loop question asked for a tag. Revoked when the pointer has left (where `postPointerMoved` is called now) and by a click.
   - Click sign: carried by the loop question of a right click. Pointer moves don't touch it, or a moving mouse would start that answer over for ever.
   - `ClockClient.post` revokes both when it posts an `edit`, `leave`, `saveSlot`, `import`, `newGame`, `flush`, `export` or `flipSide`. **Not when the edit is the click the running hover is working out**: same line and station (`toggleStop`), platform (`platformStop`), exact stop to drop (`dropExactStop`, for a `platformReach` with the same line and `drop: [run, index]`) or track spot (`lineVia`). Its answer is the click's own work (`StopMemo::outcome`); calling it off could cost 23 s of work twice.

**What a called-off question leaves behind**
- Trial builds: `dry` takes them back on every way out, a refusal included **[read]**. There is no clone of the network; trials are sketched on the real one and taken back.
- `StopMemo`: three writes must not happen: `outcome` in `commit_order_with` (**the dangerous one**: the trial "refuses" with no route, and the next click would replay that refusal), `pick` and its `retried` mark in `stop_places.rs`. `via` is behind `paused()` already. In `try_places` look at `called_off()` before the `if more && !self.place_stands(&res)` and at each turn of its loop (leaving it still puts the first answer's memo back). `put_stop` returns `HOVER_PAUSED` right after `try_places` when called off, before the `retried` mark and before `finish_line_edit` runs a throwaway `commit_unrouted`.
- `HopBounds`: its tables grow by finished steps and are right at any moment, so they stay. What a `Pass` holds goes with it. Other caches on the network hold shapes and lanes, no routes **[read, from their types]**.

**What the player sees.** The click goes ahead after at most about 2 s. Then, if the pointer is still there, the hover is asked again for the network as it now is, as today (`SKIPPED_QUERY`, `OneRead`). If it has left, it isn't. A right click for a loop asks again by itself (`loopAt`). Holding still gets its answer as soon as today.

## 4. Shorter instead?

Not instead. `loop_tiers` asks each end for a turn and the line for a closed circle. By reading **[read]**: **asked twice:** `close_way` routes the new loop only to see that it can, throws the route away, and `route_existing` routes the same stops again. The same in `turn_offers` for an open line. The two differ only in the view (planned or built), and not at all where the line doesn't run on built track only. **No limit:** a turn slower than the line's round trip is refused (`quicker`), but only after a full search. `route_under` could carry that limit unless the line's trip is `past`. Closing has no such limit: its rule is about doubling back.

At best that halves it **[guess]**: 273 to about 140 G, still 20 times the goal. **Calling off is worth more**: it is the only way to 2 s and covers every question. The shortening is worth it only for the player who right clicks and waits for the loop. Step 5 counts it, and it becomes its own small task (about 40 lines) if the count says a third or more.

## 5. Steps

0. **Done 12-27, it works in all three** (`artifacts/trainworld/scratch/t8006/`: `node probe.mjs chrome|firefox|webkit`, results in `<browser>.json`). The repo's checks use the installed Chrome (159), not a Chromium of Playwright's; Firefox (151) and WebKit (26.5) are Playwright's. Computer nearly full, so orders of size only. The worker looked every 20 ms and never yielded:

   | From the revoke to the worker seeing it | Chrome | Firefox | WebKit |
   |---|---|---|---|
   | page idle, from script or from WASM | 3-23 ms | 4-20 ms | 21-24 ms |
   | page busy 200 ms / 1 s after the revoke | 9-31 ms | 200 ms / 1 s | 225 ms / 1 s |
   | one read of 1,000, page idle: median, worst | 1, 2-17 ms | 1, 19-22 ms | under 1, 10 ms |
   | worst read with the page busy 1 s | 1-106 ms | 1 s | 1 s |
   | a failed read leaves | `requestfailed`, no console line | nothing | `requestfailed` and one console error |

   So Firefox and WebKit pass the read through the page's main thread and Chrome doesn't. A click can't happen while the page is busy, so the 2 s holds from the moment the page takes the click. Safari itself was not tested (WebKit's Windows build was). For it the worker reads an object URL of its own once when it starts; if that fails it never arms, or every hover would be called off for ever.
1. `clock.rs` (the import), `hover.rs` (owner), `cycle.rs#search` (the look), the three guarded writes, the looks in `try_places` and `put_stop`, `begin_question` and `end_question` in `wasm/edits.rs`.
2. `stopSign.ts`, `sign` on the query message, `ClockClient.post`, `handleQuery`, `askLoops` with who asks (tag or right click).
3. Remove what goes (section 6).
4. Tests and counts (section 8).
5. Count for later: `loops.mjs` with the searches of lines 35, 227 and 89 printed, each with its stops, view, G and labels. Take the prints out again.

## 6. What goes away

- The `pointerMoved` message (`protocolEdits.ts`, `clockFollowUpOrder.ts`, `clock.worker.ts`, two spots in `clockClient.ts`): the revoke does its work in all three browsers **[tested]**.
- The half-second pause stays. It lets the trains' new hour, demand results and panels in between places without losing work; the sign is only for what the player does. `editWaitsBehind` before the start stays too: it costs less than a read.

## 7. Traps

- `commit_order_with` stores `Refused` for anything that isn't `Ok(0)`: look at the owner after the trial, not before.
- `waits_before_trial` closes the steps (`Asking::default()`), so "called off" needs a cell of its own that `close`, `point` and `forget` don't clear. Only `begin_question` and `end_question` do.
- Test builds compare kept answers with fresh ones (`Bound::Check`); a fresh one that was called off would fail there. Use `Bound::On` in the new cases, as T-7977's do. `search` must leave `labelled` below the cap when it returns early, or `search_one` starts its second search (which then ends at once too).
- Revoke before posting the edit, in the same task. In Chrome the message can still overtake the revoke by a moment (1 of 200 **[tested]**), so nothing may rely on the order; the next look sees it. A called-off question is always answered `skipped`, also if no message is there yet.
- A failed read trips nothing of ours. Players' diagnostics listen to `error` and `unhandledrejection`, and neither fired **[tested]**. `collectErrors` (`play.mjs`, smoke) takes console errors, and Chrome writes none. `settings-matrix.mjs` lists failed requests only beside a real error, `bench_gate.mjs` skips addresses that aren't http **[read]**.
- `cycle.rs` has 1,991 of its 2,000 lines, `lines.rs` 1,988: nothing goes into `lines.rs`.

## 8. Tests and done

- A test switch beside `Pauses`: called off at the n-th look, with a look at every turn of the search. In `t6972_accepted_click_after_hover_replays_its_op`'s scenes, for the station, both platforms and the waypoint, with n growing until the hover finishes: no panic, the network as before (as `t5475_previews_leave_the_game_as_it_was` compares it), then the same question asked whole gives today's answer, and a click gives the line, price and undo of a click with nothing kept. The same for `loop_tiers` in `t6122_loop_closed_on_one_way_track_is_set_one_way` (`loop_way_tests.rs`), which asks it already. The never-armed case, a real click with the switch on isn't stopped, goes into the t6972 test. Both are extended; no new `#[test]`.
- `agent_cargo.py test --full`; a changed expected result is a stop.
- **The count that decides**: copy `stretch.mjs` and `loops.mjs` from `artifacts/trainworld/scratch/t7977/` to your own scratch folder (a worker may not run another tree's) and point their `wasm-count.mjs` import at your own tree's `trainworld/checks/lib/` (tree t7977 is gone). Then call the question off after every 8 G of its work and take the most work done from then to its return. Boston 5515, its platforms 0:3 and 1:0; big save 573, waypoint on 227 at 5248, loops of 35, 227 and 89. **At most 7 G each.** If `cut_off` (5.6 G on 5515) puts one over, its walk gets the same look: called off it says "may be", which is always safe. The answers and total work of a question nobody calls off are master's.
- `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step over 1% more.
- Typecheck, and one game run on Boston: point at 5515's platform 1:0 for 5 s, click another stop: the line changes at once. Point again, click that same platform: the hover isn't called off and the click takes its answer. Rest on a stop of line 35 of the big save, then click a stop.
- Docs: `docs/architecture.md` (the paragraph on `pointerRead`), `docs/ui-building.md` ("A stop click drops a question not yet sent" becomes untrue: it also calls off the one running), `docs/code-map.md` (the new file). `docs/track-rules.md`: no row's text becomes untrue; R36 and E25 hold as written. `GOALS.md`: none touched.
- Changelog: "a click no longer waits for what the game was working out for the pointer", `--area performance`; fold it into T-7977's item if that isn't published yet.

## Production files

- `trainworld/sim/src/clock.rs`
- `trainworld/sim/src/track/hover.rs`
- `trainworld/sim/src/track/net/cycle.rs#search`
- `trainworld/sim/src/track/net/cut_off.rs#cut_off`, only if the count needs it
- `trainworld/sim/src/track/wasm/edits.rs#pointed`
- `trainworld/sim/src/track/wasm/platforms.rs#commit_order_with`
- `trainworld/sim/src/track/wasm/stop_places.rs#stop_pick#try_places#put_stop`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs`
- `trainworld/sim/src/track/wasm/loop_way_tests.rs`
- `trainworld/app/src/workers/stopSign.ts` (new)
- `trainworld/app/src/workers/clockQueries.ts#handleQuery`
- `trainworld/app/src/workers/clockClient.ts#postPointerMoved#post#sendQuery`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/clockFollowUpOrder.ts`
- `trainworld/app/src/workers/clock.worker.ts#enqueue`
- `trainworld/app/src/map/stopMarkers.ts#askLoops#startRest#loopAt`
- `trainworld/docs/architecture.md`
- `trainworld/docs/ui-building.md`
- `trainworld/docs/code-map.md`
- `trainworld/changelog/next.json`

## Size and order

- About 130 lines of code in, 10 out, 70 lines of tests. About 110 minutes for the builder **[guess, from T-7977's 140]**. One landing: the sim half alone does nothing, and the app half needs it.
- **After T-7964** (it changes `clockClient.ts`, `protocolEdits.ts`, `edits.rs`, `clock.worker.ts`) and **after T-7993** (`platforms.rs`, `cycle.rs`). After T-7790 only for one line of `clock.worker.ts`. No overlap with T-7839 (`lines.rs`, `groups.rs`). T-7966 shares `edits.rs` and `clock.worker.ts` in other functions: either order. T-7970 landing 2 and T-7973 part B make the same searches shorter and don't replace this: either order. **Never beside T-7973 part B** (`platforms.rs`, `stop_edit_tests.rs`).
