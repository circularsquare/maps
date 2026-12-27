# T-7973, landing 2: a no is asked once, a trip is searched once

Track lead, 12-26, from the table in `notes/T-7973.md` and the code in tree t7973. Two parts that don't need each other. **Part A** can start when landing 1 is on master (the same builder has the context; Claude Opus, about 90 min). **Part B** starts when T-7970's landing 1 is on master (about 75 min). No rule row changes, no new text, same answers everywhere.

## 1. What the table says

- **9506 on line 52** (48 G for the station, 56 for each platform after it): every place fails at 9506 itself. Each is still searched four times, and each search looks at 20,000 states before it asks for a proof (`NO_WAY_AT`).
- **5515 on line 60, platform 1:0** (253 G): one search of about 25 G is made four times in the hover and five in the click, with equal inputs. Two of them have a limit that cuts nothing.
- **573 on line 28** (287 G for the station, 52 for each platform): a loop run both ways. Lap 0 is found, the long way round, in 96 of 100 places, and then lap 1 has no way that isn't lap 0's.

**573 isn't solved here.** "Lap 1 before lap 0" doesn't work: lap 1 is refused because of the track lap 0 took (`mirror_of`), so there is nothing to ask before lap 0 is known. A proof that every lap 0 must take the same track would have to deal with stems that both laps may share, and a wrong proof refuses a click that works. What helps there is T-7977 (a hover is priced in pieces and stops when the pointer leaves) and T-7811.

## 2. Part A: can a train come round?

**The rule: a stop can only go on a line if a train that has stopped there can get to another stop of the line and back to where it stood, the way it stood.**

`cut_off` asks the two halves apart: from any arrival at the station to some stop, and from some stop to any arrival. At 9506 both are yes, but not for the same train. The one question takes the place of the two, in the same function, so both callers (the station's in `StopPlaces::choose`, the platform's in `plan_click`) get it.

In `net/cut_off.rs`:
1. For an arrival `a` at the station (all of them for the station, only those at its stand for a pinned stop): walk on from `a` as `gets_to` does, and take every arrival at another stop. From all of those, as trains that stand there, walk on until `a` itself is reached. One `a` that comes round is enough: "maybe".
2. Every `a` failing is the proof. What was found to lead nowhere holds for the next `a` too, and `successors` is shared by all the walks.
3. **It must stay loose wherever `cut_off` is loose now**: any turn a run's end could lend, no waypoints, shunts past any station, the whole complex as "other stops". A train that crosses in behind the platform (`crossing_in`, `out_of_node`) has no arrival of its own: if one can cross in from a stop reached from the station, answer "maybe".
4. Ask over existing track first, and over new crossovers only when that says no, as the queue does now by distance.
5. **Which trips close?** A round trip is searched until it is back on its start, for open lines and for laps alike. If you find a kind of line whose trip needn't close, that kind keeps today's two questions; tell me which.

**Step 0, before the rest:** ask it for 9506 with every stop of line 52, over new crossovers. My runs of two-stop lines with 9506 found no route for 11 of the 22, so I expect "no". **If it says "maybe", stop and send me the walk that comes round** (its stops and where it turns).

What it costs where the answer is "maybe" matters more than the no, since every hover pays it: `cut_off` is 5.6 G on 5515 today. **It may not cost more than it does now on 5515, 573, or the station hovers of `many.mjs` (scratch `t7777`), by over 10%.** Two walks in place of two should come out even.

Expected: 9506 from 48 and 56 G to about 2 each.

`Bound::Check` already asserts that nothing is found where `cut_off` says no; both callers keep it.

## 3. Part B: a trip over new crossovers is searched once

**The rule: until something changes, the same search over new crossovers isn't made twice, whoever asks: pricing a place, the trial build, or the click.**

1. `StopMemo` gets the last eight answers of `propose_cycle_under`: the whole input (`CycleInput`, view, the line's own crossovers, the candidates), the limit it was asked with, the proposal or none, and what it disabled. It is dropped where `StopMemo` is dropped today, nowhere else.
2. **The limit.** A trip found answers any later limit it is within, and is "none" for one it isn't. "None" under a limit answers only the same limit or a tighter one.
3. Who asks it:
   - `price` in `price_slots`, both of its calls. `choose_slots` takes the memory as an argument, since it only has the network.
   - `lay_input`'s first round, **only while nothing is laid or sketched** (`out.mark()` as at the start). The trip then goes on as T-7970's "trip in hand".
   - `commit_line_in`'s `choose_slots`.
4. A sketch isn't an edit, so it doesn't drop the memory. Whoever asks with anything sketched searches as today and keeps nothing.
5. `Bound::Check`: a kept answer is compared with a fresh search, as `stop_pick` does.

Also: two pinned places that are the same line (a station that goes in at an end) are the same input, so the second one is answered from memory. Don't take one of them out: the pick depends on the order.

Expected: 1:0 from 253 to about 180 G, and to about 85 with T-7970's landing 1; the click saves one more 25.

## 4. Tests and done

- A: a case in the existing test that covers `cut_off`: a station trains can get into, and out of, but not both with one train. The old code prices it, the new one doesn't. Same refusal in both.
- B: in the test landing 1 extended (`t6972_...`): with `SEARCH_COUNTS`, pointing at a platform and clicking it makes one search where it made four and five.
- `agent_cargo.py test --full`; no expected result changes, one that does is a stop.
- `tree.mjs` on the hovers of landing 1's table, tree against master: same answers. `edit-work.mjs`, typical, then big: no step over 5% more.
- B: T-7970's compared clicks (platform cases, the saved track, the money), as in its plan. Any difference is a stop.
- Then T-7973's goal is met for 9506 only. Give me the new counts; what stays open is 573 (T-7977) and the cost of one 25 G search (T-7970's landing 2 counts it).
- Changelog: landing 1's item covers it.

## Production files

Part A:
- `trainworld/sim/src/track/net/cut_off.rs#cut_off#gets_to`
- `trainworld/sim/src/track/wasm/stop_places.rs#choose`, only if the call changes

Part B:
- `trainworld/sim/src/track/world.rs#StopMemo`
- `trainworld/sim/src/track/wasm/platforms.rs#choose_slots#price_slots#commit_line_in`
- `trainworld/sim/src/track/wasm/stop_places.rs#quickest`
- `trainworld/sim/src/track/wasm/turns.rs#lay_input`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs`
