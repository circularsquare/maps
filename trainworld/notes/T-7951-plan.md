# T-7951: the game only lays crossovers it can build

Track lead, 12-26, read in trees t7959 and t7970; nothing run. Takes the place of the T-7951 section in `T-7950-plan.md`. **Start when T-7959 and T-7970's landing 1 are both on master.** Not beside T-7970's landing 2: same function. Claude Opus, about 75 min. Keeps R36 and R80; no rule row changes, no new text.

## 1. Today

Anita at Broomhill, 12-26: the game wanted two crossovers. The one at The Shore pushed a ramp onto the platform, so the build refused the whole edit. The good one at Broomhill went with it, and the line had no route. With Auto-build off, the offer's price came out as 0 and accepting it failed.

- A crossover's spot comes from `spot_on_piece`, `spot_on_side`, `spot_past_split` or `slide_spot`. They keep clear of ramps, platforms and other track, but don't ask everything the build asks.
- `lay_plan` and `lay_alongside` (`wasm/turns.rs`) then put it on the map for a try with `sketch(op, false)`: no checks. So `lay_input` believes it is laid.
- The first real check is the commit of the whole batch, which refuses all or nothing.
- `price_laid` turns a refused dry run into a price of 0, and the offer is made anyway.

T-7959 stores ramps, so a cut no longer moves one. That was the only refusal we know of. **Which others are left isn't known; step 0 counts them.**

What happens after a refusal is there already. When `lay_candidate` answers Err, `lay_input` takes the crossover off, puts the candidate in `cands.disabled` and searches again: another spot, or the trip without it. Only the refusal comes too late to reach it.

## 2. The rule

**A crossover counts as laid only if the build would accept it there. If not, it is refused at once, like one with no room.**

## 3. The change

Paths under `sim/src/track/`.

1. **`sketch_laid` in `world/history.rs`**: puts the op on the map exactly as `sketch(op, false)` does today, then runs `net.validate` on the pieces and nodes it touched, **with no lines** (the line being edited may have no route yet at this point). Nothing found: done. Something found: take it off, drop what was wrong there before (`recheck_issues`, `same_issue`) and what `only_moving_blueprint` lets go, as `apply_checked_core` does. Anything left: Err with the issues. Nothing left: put it on again.
   Don't use `sketch(op, true)` as it is: it cuts host track another way (`split_hosts`) and checks lines too. If the two can share the part after the check, let them.
2. **`lay_plan` and `lay_alongside` use it**, so every way of laying one gets it: turns, lane changes, joins, far ends, scissors, `lay_specs`. On Err they release the ids and answer false, as now.
   **Not where `out.load_repair` is set**: loading a save and mending lines stay exactly as today.
3. **`price_laid` answers None when the dry run is refused**, and then there is no offer: `check_detour_offer` makes none, and `plan_crossovers_for_edit_inner` answers `Unreachable`. The dry run stays the last word on the batch as a whole.
4. Nothing changes in `lay_input`. With T-7970 a refusal in the middle of a trip drops the trip, and the next round searches and meets the refusal itself. That is one search more, only where something is refused.

What the player sees:
- An offered crossover can be built.
- If one spot is refused, the game takes another, or leaves out a crossover that was only there to save time, and the line runs.
- If nothing works, the line has no route, as today, and nothing is left on the map.

**The wrong name in the message isn't a fix of its own.** It named Broomhill because the good crossover there was thrown away with the bad one. With the rule above that one is laid and the line runs. In scene 3 below, write down which message shows and which station it names, and send me that; I decide then.

**Not here:** trying more spots along the same piece after a refusal, and the two small gaps from `T-7727.md` (Auto-build off), which stay noted there.

## 4. Step 0: count what is refused

Points 1 and 2 first, with a print in `sketch_laid`: how many crossovers were tried, how many refused, and for each refusal the issue, the piece and the spot. Run your copy of T-7970's 30 compared clicks (20 on Boston, 10 on the big save) and `edit-work.mjs`, typical and big.

- **None refused:** go on. The check stays: it costs little, and without it one refusal takes the whole line.
- **Some refused:** send me the table and go on. For each I want to know whether today's build refused that click, and whether a spot further along the same piece would have done.
- **A click that works on master and gets another answer: stop.** The new check then refuses something the build accepts.

Take the print out before the last build.

## 5. Tests and done

After T-7959 I know of no real map where the build refuses a spot. So: a test switch (a thread-local under `cfg(test)`, like `CHECK_REUSE`) that makes `sketch_laid` refuse any crossover within some metres of a given point. No invented geometry. If step 0 finds a real refusal, use that for scene 1.

Three scenes, with Auto-build on and off, in the tests that are there (`tests/reach_tests.rs` `t6932_short_crossover_room_refusal_names_stations`, `detour_tests.rs` `t5055_detour_1_5x_length_offer_accept_and_decline`); no new test names:

1. The quickest spot is refused and a second one fits: the line runs over the second. Off: the offer has the second, with its price, and accepting it builds.
2. Two crossovers wanted, one refused, and that end has a crossover already (Anita's case): the other one is laid and the line runs.
3. Every spot at one end refused: no route, no crossover and no cut left on the map, no offer.

In each, pointing gives the same answer as the click (`click_path`). Run scene 2 with a waypoint too (`PendingLineEdit::Via`): stops and waypoints share this code.

- `agent_cargo.py test --full`; an expected result that changes is a stop.
- `agent_cargo.py wasm`, then `edit-work.mjs`, typical and big: no step over 5% more. If one is, tell me before landing: it is one check per crossover laid, beside searches of 9 to 25 G.
- One game run on Anita's save (path in `T-7950-plan.md`): Lorne's offer builds, and Broomhill runs with Auto-build on. T-7959 should do that alone; this must not undo it.
- Changelog: "crossovers the game offers can always be built", unless T-7950's or T-7959's item says it already.

## Production files

- `trainworld/sim/src/track/world/history.rs#sketch_laid#sketch`
- `trainworld/sim/src/track/wasm/turns.rs#lay_plan#lay_alongside`
- `trainworld/sim/src/track/wasm/crossovers.rs#price_laid#plan_crossovers_for_edit_inner`
- `trainworld/sim/src/track/wasm/detour.rs#check_detour_offer`
- `trainworld/sim/src/track/wasm/detour_tests.rs`
- `trainworld/sim/src/track/wasm/tests/reach_tests.rs`
- `trainworld/changelog/next.json`
