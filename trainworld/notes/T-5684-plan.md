# T-5684 plan: a stop edit keeps the order it is given

Read-only round (Opus, 2026-12-09), written against master 0c75a4a46 (sim/ last changed by T-5875, b0faee859).

**Amended 12-09 by notes/T-5684-design-2.md** (design round after the Code-written review), which is part of this plan: a shift-click on a station on one-way track goes through `add_stop_with` -> `best_runs` like any click, and the filter that keeps new stand-in picks off exact lines is widened to "exact line or shift-click" (the tree's `no_pick` flag). That matches Anita's 12-09 answer that what she sets by hand on a normal line is treated as exact (T-6022 carries the rest). Also the fifth candidate (the passed station) in `best_runs`, the t4748 and t3672 restatements, and `on_track_resplit` deleted.
Landing 3 of notes/T-5537-reslice.md, with Carbon's fix 2 (artifacts/trainworld/review/t5537-reslice-carbon-2026-12-09.md)
weighed item by item below; T-5876 folds in. Paths are under `trainworld/sim/src/track/` unless they start with `app/`,
`docs/` or `notes/`. Line numbers are master's; T-5970 and T-5971 land first and shift lines.rs and platforms.rs, so the
worker re-greps every number.

## Context

- **Where the order is derived today.** Every simple-line stop edit goes through `edited_stops` (wasm/lines.rs:1291-1318).
  Unless the line keeps its order (`LineData::keeps_order` = `hand || exact`, net.rs:658), it:
  - puts one-way stations "where the track puts them" (`legs::ordered`, wasm/legs.rs:132), and
  - re-inserts every stop by metres when the route reverses partway (`straighten`, wasm/route_search.rs:796, T-1899's
    `order_cost` charge of twice the route length, at least 5 km, per reversal).
- **Who calls it:** `set_stops_data` (lines.rs:28), `set_line_with_trains` (:55), `order_stops` (:91, already
  `hand = true`), `one_way_stop`'s `keep_in` (:520), `refill` (:1422, every removal), and the commit itself through
  `simple_split` (platforms.rs:420), which `route_on_track_in` (:447) runs on every simple-line edit that changes the
  stops. `stop_passed` calls `legs::ordered` directly (lines.rs:287-290).
- **So clicks are re-sorted too.** `best_runs` (lines.rs:1054) prices each shortlisted candidate through `choose_runs`
  → `route_existing_in` → `route_on_track_in` → `simple_split`, so each candidate is straightened before it is priced,
  and the commit straightens again.
- **The load re-sort:** `legs::straighten_legs` (legs.rs:194, called at saves.rs:152) rewrites every open simple line
  with one-way stations to `legs::ordered`'s order. `set_line_exact` (lines.rs:168) marks a line hand-ordered when
  switching exact off, only so that load re-sort leaves it alone.
- **Fable's premise is out of date in one place.** The reslice says a click "charges each new reversal at least 300 s,
  so it won't write the order the repair exists to fix". T-5685 removed that charge (her 12-09). Clicks now rank by
  cycle time alone, so once the re-sort goes, a click can pick an order with a partway reversal when that is really
  quicker. On `detour_fixture` it does: reversing at B saves about 14 km of the 40 km way round. This is the rule
  change working as she asked (real time decides), but it is visible: see "What the player will see".

## 1. Simplest model and invariant

- **Model: a line's stop order is stored once, in its runs.** An edit changes only the stop it is about, and the commit
  routes the order it is given. The game picks an order only where the player asks it to: the clicked station's slot
  (`best_runs`, priced on the one router) and Sort stops.
- **Invariant:** after any stop edit, the stations that were stops before and still are keep their relative order,
  in both runs. Only `sort_stops` reorders them. Removing stops, adding stops at passes (T-3122) and opening a loop
  that only runs out and back (T-1273) drop or add stops without reordering any.
- **How this lands in one step:** every line does what a hand-ordered line already does today.
  - `edited_stops` loses its `hand` parameter, its `legs::ordered` branch and its `straighten` call. What is left is
    the stop-to-stop path it already gives hand-ordered lines: the split hint for `autofill`, plus the loop handling
    (T-1273 collapse, T-3122 `every_pass`), unchanged.
  - Hand-ordered lines run this path today (`t3565_hand_order_kept`, `a_hand_order_is_kept_until_sorted`), so the
    commit side is a proven path, not a new one.
- **Cost in landings: one rule landing (this one, about 115 minutes) plus one follow-up (about 75 minutes, new task,
  section 11).** The follow-up moves the last two old-router uses inside a stop edit onto the one router: the split
  hint and the loop check.
- **Why the follow-up is split off, not done here:**
  - Together they come to about 190 minutes, over the 150 limit.
  - The two halves are different kinds of work. This landing is a rule change on a path hand lines already prove.
    The follow-up is a refactor with one open design point: whether the one router's lap shows T-1273's out-and-back
    the way the old stop-to-stop path does. It needs its own plan.
  - The follow-up changes no rule a player reasons about. Splitting this way keeps the figure-moving change in one
    landing.
- **Why nothing simpler works:**
  - *Delete `edited_stops` outright and pass no hint.* Carbon fix 2a: `autofill_in` then routes the order with the old
    router anyway (`net.route`, runs.rs:433), so nothing is gained. Removing that fallback too puts new one-way stations
    in both runs, and `CycleInput::route` fails. That is the follow-up's work.
  - *Keep `straighten` for clicks only, inside the pricer.* That keeps a derive-and-repair step (and T-1899's metre
    charge) in the one place the reslice wants clean. It also contradicts her 12-09 call that real reversal time
    decides.
  - *Keep the load re-sort.* It exists only to repair orders an edit could no longer make. A save that has one
    loads as saved and still runs on its stored cycle. Sort stops puts it right.

### Carbon fix 2, item by item

- **2a (`autofill_in`'s no-hint `net.route`; `stopped_at` checking `d.back`):** goes to the follow-up. This
  landing keeps giving `autofill` the same stop-to-stop hint hand lines get today, so no split changes and nothing is
  newly left on both runs.
- **2b (keep `distinct_stops`, T-1273's collapse and T-3122's `every_pass`):** kept as they are, in the smaller
  `edited_stops`.
- **2c (`stand_in_tier_with` calls `edited_stops_memo`):** it keeps compiling. Its call only drops the `d.hand`
  argument.
- **2d (show Sort stops when a line reverses partway):** in this landing, step 5.

## 2. Steps (one landing)

**Step 1. wasm/lines.rs: `edited_stops` keeps the order**

1. `edited_stops(net, stops, rules)` and `edited_stops_memo(net, stops, rules, memo)`: drop the `hand: bool`
   parameter. In the body (:1295-1318):
   - delete the `if !hand { legs::ordered ... }` block (:1297-1302);
   - change :1305 to `return Some((stops, path));`.

   The closed-stops branch (:1306-1317) stays word for word.
2. Rewrite the doc (:1285-1290): "The stops a stop edit leaves, in the order given (a stop repeated straight after
   itself counts once, T-1242), and their stop-to-stop path, which `autofill` splits one-way stations by. Stops closed
   into a loop whose path only goes out and back the same way make no loop (T-1273) ... A loop stops at every pass of
   a station it stops at (T-3122, `every_pass`)."
3. Callers drop the `hand` argument; nothing else changes:
   - :28 `set_stops_data`: `edited_stops(net, stops, net.line_rules(id))`;
   - :55 `set_line_with_trains`: `edited_stops(&self.w.net, stops, StopRules::NONE)`;
   - :91 `order_stops`: `edited_stops(&self.w.net, stops, self.w.net.line_rules(id))`;
   - :520 `keep_in`: `edited_stops(net, &k.stops, k.rules(&rr, id))`;
   - :1422 `refill`: `edited_stops(net, order, net.line_rules(l))`. In both docs, `removal_runs` at :1408-1410 and
     `refill` at :1420, "ordered as a stop edit orders them" becomes "in the order they had".
4. `stop_passed` (:286-292): replace the `order` computation with
   `d.runs = crate::track::runs::autofill(&self.w.net, &d.runs, &stops, d.one_way, None);`.
   `stopped_at` already puts the station at its pass.
5. `set_line_exact` (:168-170): delete the `if !on && !d.hand && legs::straightened(..)` block. Doc at :145-146
   unchanged.
6. `order_stops` doc (:82-84): "the line's stops in the order the player gave, and the line keeps the Sort stops
   button showing (`hand`)". `sort_stops` is untouched (T-5686 moves it onto the pricer).

**Step 2. wasm/platforms.rs: `simple_split` splits, never reorders**

1. :420 becomes `super::lines::edited_stops_memo(net, &ld.stops, ld.rules(&rr, id), memo)`. The rest of the body is
   unchanged.
2. Doc :414-415: "Split a simple line's one-way stations into the run along their leg (`edited_stops_memo`'s
   stop-to-stop path, then `autofill`), its stops in the order given; returns the line and that path."
3. Doc :426 ("Simple lines split leg stops (`simple_split`) ...") is still true. The rest of `route_on_track_in` is
   not touched. The memo wrappers (`route_on_track_in`, `route_existing_in`, `choose_runs`' memo) stay: the stop-to-stop
   hint still runs on the old router's `HopMemo` until the follow-up.

**Step 3. wasm/legs.rs and wasm/route_search.rs: the re-sort goes**

1. legs.rs: delete `ordered` (:129-140), `straightened` (:183-189) and `straighten_legs` (:191-210). `split`,
   `flatten`, `place`, `insert` and `sorted` stay: Sort stops (T-5686) and the markers' estimate (T-5683) still
   read them.
2. Rewrite the module doc (:1-6): "T-3565: where Sort stops and the markers' estimate put a line's one-way stations.
   A one-way station is served once a round trip, by the run whose track passes it. Sort stops puts each in the gap
   of the other stops where the run passing it does (`flatten`). A stop edit keeps the place it was given (T-5684)."
3. route_search.rs: delete `straighten` (:793-807, with its doc). `order_cost` stays. Its readers after this are
   `sort_stops`, `one_way_insert`, `legs::flatten`, `best_slot_among` and vias.rs.
4. saves.rs:152: delete `legs::straighten_legs(&mut self.w.net, &mut changed);`. Remove `legs` from that file's
   imports if it becomes unused.
5. mend.rs:127: doc "(`reroute_against_ways`, `stop_every_pass`)".

**Step 4. Small readers**

- wasm/standin.rs:54: `edited_stops_memo(net, &d.stops, d.rules(&rr, line), memo)`.
- net.rs:601-602 (`hand` doc): "T-2895: the player set the stop order by dragging; the line view keeps Sort stops
  showing for it."
- net.rs:656-657 (`keeps_order` doc): "T-2895, T-3980: the markers' estimate (`best_insert`) leaves its one-way stations
  where they are: hand-ordered or exact."
- net/store.rs:965 doc to match. Leave `keeps_order` itself; T-5683 deletes it (Carbon fix 5).

**Step 5. app: Sort stops shows when a line reverses partway**

- app/src/ui/inspector/LineInspector.tsx:1008:
  `{editingStops && !st.exact && (st.hand || (!planLoop && (st.reversals?.length ?? 0) > 0)) && (`
  - A loop's Sort stops keeps its stops (`sort_stops`, lines.rs:101), so loops don't get the button.
  - The test is `planLoop` (LineInspector.tsx:615), not `st.loop`. Every stop edit is of the plan (the comment at :614).
    On a part-built loop whose running part is open, `st.loop` is null while the plan is closed, and `sort_stops`
    would do nothing.
- app/src/i18n/context.json:1414 (`lineInspector.sortStops`, translators' note, not player text): "Button in a line
  view's Stops heading while its stops are edited, on a line whose stop order the player set by dragging or whose
  trains reverse partway. It puts the stops in the game's own order."
- No string in en.json changes.

**Step 6. Tests**

1. **New, in wasm/stop_edit_tests.rs: `t5684_stop_edits_keep_the_order_given`.** Built from the scene library:
   `scenes::straight(2, 4000.0, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C"), (3500.0, "D")])` (wasm/tests/scenes.rs:413).
   Make a line on `[A, D]` with `set_line_with_trains`, and `construct_all` if `blueprint_cost() > 0`, as exact_tests
   does. Then:
   - `set_stops(l, &[B, A, C, D])` returns 0; the stops are `[B, A, C, D]`; `line_reversals(l)` is `[1.0]` (trains
     reverse at A). Today this comes out `[A, B, C, D]`.
   - `take_stop(l, C)` returns 0; the stops are `[B, A, D]`.
   - `add_stop(l, C)` returns 0; the stops without C are `[B, A, D]` (C goes where the pricer puts it; the others keep
     their order).
   - `sort_stops(l)` returns 0; the stops are `[A, B, C, D]` or reversed; `line_reversals(l)` is empty.
   - If the scene refuses `[B, A, C, D]` in 2 runs, stop and report the refusal. Don't add crossovers by hand.
2. **Restated on purpose (the rule they asserted is the one that goes).** Name each in notes/T-5684.md with its old
   and new stops:
   - stop_edit_tests.rs:118 `stops_along_a_way_round_run_straight` → rename
     `t5684_detour_keeps_order_and_sort_straightens`. Doc: "T-5684: stop edits on the detour keep the order given;
     Sort stops gives the straight one."
     - The six click orders: each click returns 0 and adds the station clicked, the line runs (`!line_broken`), and the
       stops already there keep their relative order after each click.
     - `set_stops(id, &[x2, x1, sa, sb])` keeps `[x2, x1, sa, sb]`, with `line_reversals` non-empty. Then `sort_stops`
       gives `[sa, x1, x2, sb]` either way round, with no reversals and no end turns.
     - `set_stops(id, &[x1, sa, sb])` keeps `[x1, sa, sb]`.
   - exact_tests.rs:151 `an_exact_line_keeps_its_order`: the simple line now keeps `[x1, sa, sb]` too.
     - `assert_ne!` at :165 becomes `assert_eq!(.., &[x1, sa, sb][..], "a simple line keeps it too")`.
     - Doc: "An exact line keeps the order it has, as a simple one does (T-5684); switched off, it is a simple line
       again." The comment at :159 goes.
   - exact_tests.rs:~199 `a_line_edited_while_exact_and_switched_back_survives_a_save`:
     - the `find` closure drops `&& super::legs::straightened(..).is_some()` and keeps "kept as given and not the
       straight one";
     - `assert!(p.line_hand(l), "its order is the player's now")` becomes `assert!(!p.line_hand(l))`, since
       switching exact off sets nothing now;
     - the save and load asserts stay as they are (stops still equal `order`);
     - doc: "... loaded as it is: no load reorders a line (T-5684)".
   - oneleg_tests.rs:369 `same_line_every_order`, used by :406 `t3565_click_order_never_matters`:
     - delete the `again` check (:387-388);
     - compare lines by their runs instead of the stop list: each run's `(serves, node)` in running order, equal to
       the first order's or to it with the two runs swapped. Two one-way stations in one gap, served by different
       runs, may now be listed in click order. The trains run the same, which the runs show. Keep the metres check
       and `assert_all_served`.
     - Doc: "every click order makes the same runs, up to the way round".
   - oneleg_tests.rs:432 `t3565_leg_end_straightened` → rename `t3565_leg_end_given_first_then_sorted`:
     - `set_stops(l, &[w, p, e, q])` keeps that order, and the line runs;
     - then `sort_stops(l)` gives the old asserts: ends P and Q, and `assert_served_once(.., &[n, s], ..)`.
   - oneleg_tests.rs:1033 `t5420_load_repair_leaves_unrelated_unjoined_line`: its repair came from `straighten_legs`,
     which goes.
     - Drop R's mis-ordering (the `wrong` runs) and the `straightened` assert.
     - R is saved as it is, and the test asserts R loads exactly as saved: stops, path, `line_back`.
     - U's asserts stay as they are (oneleg_tests.rs:1059, :1063-1064): it is saved with `line_back` None, keeps its
       saved run 0, and the load fill gives it a return (`line_back.is_some()`). The `assert_ne!(.., "R repaired")` at
       :1062 goes.
     - Doc: "a load leaves a line whose runs do not join as saved, beside a line on one-way legs". Rule 2's "only a
       moved line is joined again" is still covered by stop_pass_tests.rs:200
       `a_save_whose_loop_passes_its_stops_loads_stopping_there` (`stop_every_pass`).
   - oneway_tests.rs:~311 `a_terminus_past_a_one_way_loop_goes_as_its_stop_would`: after `remove_station(t)` the stops
     are `[s0, pa, pb]`, the order they had; it was `[s0, pb, pa]`. The `check_line` and running asserts stay. If the
     line no longer runs, stop and report (stop rules).
   - Comments only: stop_order_tests.rs:30 ("set_stops keeps this order too; order_stops also marks it the player's")
     and :35; stop_edit_tests.rs:159 ("the stops as given").
3. **Anything else that fails:**
   - A test that asserted the game reordered given stops (T-1899 straightening or T-3565 track placement) is restated
     to the order given, keeping every running, served-once and no-reversal assert. Name it in notes/T-5684.md.
   - Any other failure: stop and report.

**Step 7. Docs**

- **docs/track-rules.md:**
  - Part A "Line and stop list" (:31-34): after "...and the line stores it.", add "The stop order is the player's: an
    edit routes it as given, and only Sort stops reorders it."
  - New row after R46 (next free R number at landing; R47 on master today):
    `| R47 | A stop edit keeps the order it is given; the line's other stops are reordered only by Sort stops. | rule | `wasm/lines.rs` `edited_stops`; `wasm/platforms.rs` `simple_split` | `wasm/stop_edit_tests.rs` `t5684_stop_edits_keep_the_order_given` |`
- **docs/track-and-service.md:**
  - :1573-1590 (one-way stations): replace "A one-way station's place in the stop list comes from the track, never from
    click order: ... So the same stations make the same line whatever order they were clicked in, up to its
    direction. Every stop edit (...) and every line of a loaded save go through it; a line ordered by hand (T-2895)
    keeps the player's order and is still served once at each." with:

    "A one-way station keeps the place its click or the player's order gave it, served once at each wherever it is
    (T-5684). Sort stops puts the line's one-way stations in the gap of its other stops where the run passing each
    does (`flatten`): run 0's in its order, then run 1's reversed; those past the other stops' ends go where they
    cost least."
  - :1657: "the line keeps the order it has (`LineData::keeps_order`: ...)" becomes "the line keeps the order it has,
    as every line does (T-5684)".
  - :1757-1760: delete "on simple lines, `simple_split` → `straighten` still applies T-1899's metres charge ...
    until T-5684".
  - :1843-1846: replace "an open line whose edited route reverses is tried again stop by stop and takes a straighter
    order where one exists (`straighten`, T-1899), unless its order was set by hand (T-2895, ..." with "a stop edit
    keeps the order it is given (T-5684); the hand bit (T-2895, ..." and keep the rest of the `hand` sentence, ending
    "...; it keeps Sort stops showing".
- **docs/ui-building.md:**
  - :1210-1214: replace "Every stop edit of an open line whose route then reverses also tries its stops again ...
    unless the player set the line's order by hand (below); removing a stop otherwise leaves the others in order."
    with "No stop edit reorders the line's other stops (T-5684)."
  - :1226-1228: "no stop edit straightens it, and" goes.
  - :1229-1231: "While such a line's stops are edited the Stops heading has a **Sort stops** button" becomes "While a
    line set this way, or any open line whose trains reverse partway, has its stops edited, the Stops heading has a
    **Sort stops** button".
- **docs/code-map.md:106:** "`legs.rs`: where Sort stops and the markers' estimate put one-way stations".
- **SPEC.md:243:** "wherever in the line it was clicked [T-3565, T-3605]" becomes "wherever in the line it was
  clicked, a place no later edit moves [T-3565, T-3605, T-5684]".
- **notes/T-5684.md:** the worker's notes, the restated tests (old and new stops), and the scan counts before and
  after.

## 3. Readers, found by search (owner first)

| Thing | Owner | Readers |
|---|---|---|
| `edited_stops` / `edited_stops_memo` (lose `hand`, `legs::ordered`, `straighten`) | wasm/lines.rs:1291, :1295 | lines.rs:28 `set_stops_data` (→ `set_stops` :64; `close_offer` route_search.rs:264; stand_in_tests.rs:114); :55 `set_line_with_trains`; :91 `order_stops`; :520 `one_way_stop` `keep_in`; :1422 `refill` (→ `drop_stops` :310; `removal_runs` :1417 → `take_stop` :431, station delete links.rs:1261); platforms.rs:420 `simple_split` (→ `route_on_track_in` :447 → `route_existing_in`, `choose_runs`, the commit; crossovers.rs:2303 `relaxed_insert_stops`); standin.rs:5, :54 `stand_in_tier_with` (→ `tiers_in` lines.rs:864) |
| `legs::ordered` (goes) | wasm/legs.rs:132 | lines.rs:288 (`stop_passed`), lines.rs:1299 (`edited_stops_memo`), legs.rs:187 (`straightened`), oneleg_tests.rs:387 |
| `legs::straightened` (goes) | wasm/legs.rs:186 | lines.rs:168 (`set_line_exact`), legs.rs:203, exact_tests.rs:207, oneleg_tests.rs:1054 |
| `legs::straighten_legs` (goes) | wasm/legs.rs:194 | saves.rs:152 (load); docs mend.rs:127, oneleg_tests.rs:1030 |
| `straighten` (goes) | wasm/route_search.rs:796 | lines.rs:1305, legs.rs:136. Docs: net.rs:602, :656; lines.rs:1288; legs.rs:130 |
| `order_cost` and `REVERSAL_INSERT_M` (T-1899's metre charge; stays, loses one reader) | route_search.rs:457, params.rs:590 | loses route_search.rs:806 (`straighten`). Keeps lines.rs:121 (`sort_stops`), :1356 (`one_way_insert`), legs.rs:42 (`flatten`), route_search.rs:738, :771 (`best_slot_among`), vias.rs:317; and `REVERSAL_INSERT_M` read directly at route_search.rs:695 (`best_slot_among`'s per-slot score) |
| `LineData::keeps_order` / `Network::line_keeps_order` (loses six readers) | net.rs:658, net/store.rs:966 | loses lines.rs:28, :287, :520, :1422, platforms.rs:420, legs.rs:196. Keeps route_search.rs:480, :510 (`best_insert_with`, `best_insert_exact`: markers through `tiers_in`, and shift-click through `one_way_insert`); T-5683 deletes it |
| `LineData::hand` (now: whether Sort stops shows) | net.rs:602 | written by lines.rs:90 (`order_stops`), :100 (`sort_stops`); read by lines.rs:139 `line_hand` → app state `hand` (stateRowsParts.ts) → LineInspector.tsx:1008; net/edit.rs:410, :457; net/store.rs:625, :967; the `LHO1` save block. Loses lines.rs:168 and standin.rs:54 |
| Sort stops button | app/src/ui/inspector/LineInspector.tsx:1008 | reads `st.hand`, `st.exact`, `st.loop` (types.ts:356), `st.reversals` (types.ts:329, filled from `line_reversals` at stateRowsParts.ts:630) |
| `simple_split` (same signature, no reorder) | wasm/platforms.rs:416 | platforms.rs:447; crossovers.rs:2303 |

## Deletes

symbols: straighten_legs
net lines: <= -40

- **What goes:** `legs::ordered`, `legs::straightened`, `legs::straighten_legs`, `route_search::straighten`,
  `edited_stops`' `hand` parameter and its two reorder branches, `set_line_exact`'s hand marking, `stop_passed`'s
  re-sort, and the load call.
- `straighten` and `straightened` can't be listed as symbols: the words appear elsewhere (`move_plan_tests.rs:215`,
  world/join.rs:116, app/src/diagram). The worker greps `legs::ordered`, `straighten(` and `straightened(` and reports
  zero hits.
- **What each removed thing held up, and what holds it now:**
  - **`straighten` (T-1899's metre charge applied at every edit):** kept lines from reversing partway where some
    other order of the same stops didn't. Now the clicked station's slot is priced in real cycle time (R46). The
    player straightens on request with Sort stops, which shows whenever the line reverses partway (step 5). The
    metre charge itself stays in Sort stops, shift-click and the markers until T-5686, T-5683 and T-5687.
  - **`legs::ordered` at every edit:** made the same one-way stations give the same stop list whatever the click
    order. Now the click's pricer places each one-way station. The runs still come out the same: the restated
    `t3565_click_order_never_matters` compares runs, and only the listing of two one-way stations in one gap can
    differ.
  - **`straighten_legs` on load:** repaired saves from before T-3565 whose one-way stations were out of track order.
    Such a line loads as saved and runs on its stored cycle. Sort stops fixes its order.
  - **`set_line_exact` marking the line hand-ordered:** kept an order made while exact safe from that load repair.
    With no load repair, nothing needs it.
- **Gate kind:** `--change delete`.

## 5. What the player will see

Adding, removing or moving a stop no longer shuffles the line's other stops. Before, when an edit left a line whose
trains reverse partway, the game could quietly put all its stops in a straighter order; now they stay in the order the
player built them. Clicking a station onto a line still puts it where the round trip is quickest, and that can now be
a place where trains reverse at a stop, when reversing is quicker than going the long way round. Before, the game would
have re-sorted the stops to avoid the reversal. To get the straight order, the player presses Sort stops. The button
sits in the Stops heading while stops are edited, and it now shows on any open line whose trains reverse partway, not
only on lines whose order the player dragged. A station on one-way track stays where its click put it, also when other
stops are added or removed later, and when the save loads. A line saved with its one-way stations out of track order
loads as saved; Sort stops puts them in track order. Exact lines don't change. No new player text.

Changelog (raw item, area lines): "Adding or removing a stop no longer reorders a line's other stops. Sort stops shows
whenever a line's trains reverse partway."

## 6. Edit time

- **Commits:** each simple-line stop edit skips `legs::ordered` (several hop routes on a line with one-way stations)
  and `straighten`. On a line that reverses partway, `straighten` re-inserted every stop with `best_slot`: one route
  per slot per stop. The stop-to-stop route it already did for the hint stays.
- **Clicks and hovers:** each of the up to 4 priced candidates goes through `simple_split` without `straighten`.
  Faster on lines that reverse; the same elsewhere.
- **Load:** one `legs::ordered` less per open line with one-way stations.
- Nothing added: no whole-world scan, no loop over stops, pairs or lines, no cache skipped.
- **edit time ok.** Guarded by the scan counts below.

## 7. Derived state

One less. The stop order was derived again from the track at every edit and on load. It is now stored once, in the
runs, and only Sort stops writes a new one. Nothing new is derived.

## 8. Production files

- **Code:** wasm/lines.rs, wasm/platforms.rs (`simple_split` :414-423 and its doc only), wasm/legs.rs,
  wasm/route_search.rs (`straighten` only), wasm/standin.rs (one call), wasm/saves.rs (one line), wasm/mend.rs (doc),
  net.rs (docs), net/store.rs (doc); app/src/ui/inspector/LineInspector.tsx (one condition),
  app/src/i18n/context.json (one translators' note).
- **Tests:** wasm/stop_edit_tests.rs, wasm/exact_tests.rs, wasm/oneleg_tests.rs, wasm/oneway_tests.rs,
  wasm/stop_order_tests.rs (comments).
- **Docs and notes:** docs/track-rules.md, docs/track-and-service.md, docs/ui-building.md, docs/code-map.md, SPEC.md,
  notes/T-5684.md.
- **Untouched:** runs.rs (`autofill_in` and its fallback: the follow-up's), net/cycle.rs, wasm/crossovers.rs, wasm/vias.rs,
  world/, `best_runs`, `choose_runs`, `plan_click`, `pick_best_runs`.

## 9. Done commands, tests, fixtures, stop rules

- **Commands** (the standard worker set):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_scans_real_nyc -- --nocapture`: **once before the
    first edit and once at the end**. Copy the "order", "drop end stop", "stop hover" and "stop click" lines of both
    runs into notes/T-5684.md.
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` while working; `--full` once at the end (the change
    moves routes).
  - `npm run check --prefix trainworld/app` (typecheck, for the LineInspector condition).
  - `node trainworld/checks/track-rules.mjs --enforce`
  - `node trainworld/checks/gates.mjs --change delete --deletes trainworld/notes/T-5684-plan.md`
  - `venv/Scripts/python.exe trainworld/tools/changelog.py add ...` with the item in section 5 (flags in its help).
  - No WASM build, no game run, no benchmarks (budget row "Trip figures, sim", plus the typecheck). The orchestrator's
    NYC figure diff at landing may show lines move only where a saved line's order was re-sorted on load or by an
    edit. Load uses the stored cycle, so expect none.
- **Must hold as they are:**
  - stop_edit_tests.rs `t5685_click_path_is_the_commit`, `t5545_open_line_end_is_one_stop_on_removal_and_click`,
    `a_loop_that_only_goes_out_and_back_ends_where_it_turns` (T-1273);
  - stop_pass_tests.rs `a_loop_whose_way_back_runs_past_its_stops_stops_there_too`,
    `a_save_whose_loop_passes_its_stops_loads_stopping_there` (T-3122),
    `a_ring_clicked_once_each_stays_open_until_closed_and_then_stops_once_each`;
  - stop_order_tests.rs `a_hand_order_is_kept_until_sorted`;
  - oneleg_tests.rs `t3565_hand_order_kept`, `t3565_drop_and_end_beside_a_leg`,
    `t4748_leg_end_served_once_by_the_arriving_run`, `t3565_way_off_and_on`;
  - runs_tests.rs `t5416_can_equals_click_and_dry_is_clean`, `t5475_previews_leave_the_game_as_it_was`;
  - stand_in_tests.rs as a whole; world/impact_tests.rs as a whole.
- **Fixtures:**
  - wasm/tests/scenes.rs:413 `straight` (Scene 9; the new test);
  - stop_edit_tests.rs:88 `detour_fixture` (the restated T-1899 test);
  - oneleg_tests.rs `pair`, `pair_wide` (the one-way-station tests).
- **Stop rules:**
  - **Scan counts:** if any count in "order", "drop end stop", "stop hover" or "stop click" is higher at the end than
    in the run before the first edit, stop and report the scan and both counts. Don't raise `BUDGET`. Seconds are
    printed, not a stop rule.
  - **A removal or edit that ran before and no longer runs** (a line broken or `check_line` failing where it passed,
    with the order now kept): stop and report the test, the order and the issue. Don't put a reorder back.
  - **`t3565_click_order_never_matters` with runs that differ between click orders:** stop and report the two orders,
    both runs and both cycle costs, and whether the cheaper placement was in the 4-slot shortlist.
  - **The new test's `set_stops(&[B, A, C, D])` refused:** as in step 6.1.

## 10. Estimate and builder

- **Similar landings, launch to landing:**
  - T-5875 80 min (+112/-122, one run);
  - T-5682 111 (delete, +171/-180);
  - T-5661 63 (delete);
  - T-5667 128 (+297/-238);
  - T-5685 233 (+375/-105, two runs). That was the new pricer itself, a bigger change than this.
- **This task:** about +90/-160 lines, of which about 60 added and 40 removed are tests. **About 115 minutes**, one
  landing. The time is mostly the restated tests and the `--full` run, not the code.
- **Builder:** Gemini Neon, with the usual review at Code written. No design calls left: every restated test has its
  new assert above, and every other failure has a stop rule.
- **Launch order:**
  - After T-5970 and T-5971, as the chain says. Neither touches `edited_stops`, `simple_split`'s body, legs.rs or
    `straighten`. The overlaps are adjacent hunks only: lines.rs:520-527 (`keep_in` beside `pick_best_runs`), and
    platforms.rs imports.
  - **Not alongside** T-5916 (it rewrites `route_on_track_in`'s tail beside `simple_split`; one line apart), T-5978 (it
    strayed into route_search.rs, where `straighten` goes) or T-5686 (`sort_stops`, `one_way_insert`). The one that
    lands second re-greps.
  - T-5686 and T-5683 follow unchanged. T-5686's `sort_stops` reads `legs::sorted`, which stays.

## 11. The follow-up (a new task for the orchestrator to file)

**Title:** "Stop edits split one-way stations on the one router". Line: track-rework. After T-5684, before T-5687.
About 75 minutes. Needs its own plan round, because of the loop question in item 2.

1. `autofill_in`'s no-hint fallback (runs.rs:433, `net.route`) routes a skeleton instead: the order without its
   inner way-limited and player one-way stations, both ways, as one cycle through `Network::route_cycle` with a plain
   `CycleRuns`. Its run 0 is the `Run0` hint (Carbon fix 2a, first half).
2. `edited_stops` goes:
   - open orders pass no hint;
   - loops do T-1273's collapse and T-3122's `every_pass` on `CycleInput::route`'s lap 0. The open point: check that
     an out-and-back lap reads as a palindrome there, as the old stop-to-stop path does
     (`a_loop_that_only_goes_out_and_back_ends_where_it_turns`).
3. `stopped_at` also matches the station against the stored return (`d.back`), so a click on a one-way station the
   return run passes goes in at that pass (Carbon fix 2a, second half).
4. The T-5685 memo wrappers go: the `HopMemo` parameter of `route_on_track_in`, `route_existing_in`, `simple_split`
   and `choose_runs`. `stand_in_tier_with`'s tier 2/3 asks the one router.
5. Afterwards no stop edit touches the old router. T-5687's delete of `Network::route` then has no stop-edit caller
   left.

## For the orchestrator

- **Fable's premise, corrected.** The reslice expected clicks never to write a reversing order, because of a
  "300 s" reversal charge. T-5685 removed that charge on her 12-09 word. So after this landing a click can make a line
  reverse at a stop when that is quicker in real time. The detour test shows it: about 14 km saved against a stop
  reversal. That is her rule working, and Sort stops (now shown whenever a line reverses) gives the straight order
  back.
  - **An ack, not a question.** The two acks in the reslice still cover it. I'd add one line: "a click can now give an
    order where trains reverse at a stop, when that is quicker than going around; Sort stops straightens it".
  - **If she'd rather clicks never add a partway reversal on their own,** that is a new rule on the pricer (R46), not
    a reason to keep the re-sort here.
- **Odd old number** (her 12-09 rule): T-1899's `REVERSAL_INSERT_M` (each reversal counted as twice the route's
  length, at least 5 km) is the same kind of ranking trick as the 45-minute charge T-5685 removed. After this landing
  it is left only in Sort stops, shift-click, the markers' estimate and waypoint slots. T-5686, T-5683, T-5877 and
  T-5687 take those out. Worth naming to her as one.
- **TASKS.md T-5684 Context** says "T-1899's metre reversal charge ... go". True for every stop edit after this
  landing; the charge itself stays where the bullet above says. Reword at landing.
- **A copy for the code health review, not this landing.** `set_stops_data` and `order_stops` now compute the same
  order and hint. They differ only in how they treat exact lines' old runs and duplicate stops side by side.
- **Not dependent on the exact-line design round (T-5970/T-5971).** Exact lines already keep their order
  (`keeps_order`), skip `simple_split` (`routes_simply` is false) and skip the load re-sort (Pinned stops), so this
  landing changes nothing on them. Whatever notes/T-5970-design.md decides:
  - the leg act moves to the arrow circles, or T-5970 becomes the tie fix: no change here, rebase only;
  - an exact-mode exception row under R46: only this plan's row number moves (take the next free R);
  - exact-line platform clicks priced on the shortlist, or on every slot: `plan_click` and `pick_best_runs` aren't
    touched here, so no change;
  - **the one outcome that would matter:** the design gives exact lines a "re-sort after the click" of their own,
    reading `keeps_order` or `edited_stops`' `hand`. Then step 1.1's signature change must keep that reader. Unlikely,
    since the design is about naming the leg, not ordering.

VERDICT: simplest (with a follow-up)
edit time ok (stop edits, priced candidates and load each drop the re-sort; nothing added; scan counts compared with master's in the same tree before and after)
derived state: one less (the stop order is stored once; only Sort stops writes a new one)
visible: no stop edit reorders other stops; a click can give a partway reversal when it is quicker; Sort stops shows whenever an open line reverses partway; a one-way station keeps its clicked place through later edits and loads; saves with one-way stations out of order load as saved
limits: ok (removes T-1899's charge from every stop edit, the T-3565 re-sort and the load repair, each with what held it up; no test budget raised; no fixed speed or memory number)
gaps: the split hint and the loop check still use the old stop-to-stop router until the follow-up in section 11; T-1899's charge stays in Sort stops, shift-click, markers and waypoints until T-5686, T-5683, T-5877 and T-5687
