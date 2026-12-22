# T-7399 plan: storing the line layout by line, so an edit can redo only what it reached

**Status 12-22: not taken as it stands.** The second opinion (notes/T-7399-options.md) found reads this plan leaves unmarked, and showed that T-7374 and T-7375 will still change the rules it would cache. Chosen instead, by orchestrator 16: its pick 4. T-7373 lays everything out in a worker of its own after an edit, behind the switch; T-7399 makes an edit local after the rules have settled (T-7376) and before players get the new drawing (T-7302). This plan stays as the fuller model and for its counts.

**Fixes from its check, these win over the text below**
- `worker_copy.py`: give full main-tree paths. Destination `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7399/<name>`, source `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7398/her-warsaw-day382-2026-12-20.save`.
- `scratch/t7398/time.mjs` can't run after a plain `agent_cargo.py wasm`. Write a small script in scratch/t7399/ that loads master's and the tree's `sim_bg.wasm` with `countedWasm` (checks/lib/wasm-count.mjs) on New York, Asia and Warsaw, and compares hashes and counted work.

I couldn't write the plan file because this session has no Write tool, so the plan is only in this message. I ran nothing. Figures marked "measured" come from notes and logs, and the others are my guesses.

## Know first

- **This is four landings.** This plan covers the first, which keeps the id T-7399 and changes no result. The edit gets cheap in the third and fourth. T-7373 must wait for the fourth.
- **The 23 to 43 ms figure is from her Asia save.** `notes/T-4153.md` stage 9 timed stations on a three-line trunk there, and calls New York's bands "a few ms". It also counts `lines.bands` only, and today's drawing spends `lines.slots` on top. One New York sample (T-6807) had bands of 80, 0.7 and 27 ms, and slots of 331, 43 and 54 ms. The fair target is bands plus slots, for the same edit on the same save in the same run.
- **`checks/edit-work.mjs` can't judge this alone.** It counts WASM work, today's drawing is JavaScript, and its edits never call `line_places`.
- **Byte for byte replaces a line in `T-7302-build-plan.md`.** That plan says an edit "never follows on from there" and accepts differences after a reload.
- **No goal becomes less true.** There is no new refusal or rollback. It serves "The wait after an edit grows with what the edit touches, not with the size of the save."
- **Start after T-7421 lands**, and re-read the names then. Its tree has already moved lines in `bundle.rs`.

## 1. The model

**Invariant: after any change, the kept layout equals a full pass over the same rows, byte for byte.**

It holds by construction because a full pass is an update in which every line is new. There is one function. Each unit is made again exactly when something it read has changed. A unit that comes out the same marks nothing further.

Units, in order:
1. a line's tracks
2. a track's turn at bundling
3. a bundle's order and its own look
4. a group of pieces that open together
5. a line's rows

**What blocks this today is numbering.** Strokes, chains, ownership slots and row offsets are numbered across the whole network, so one new stroke renumbers everything after it. T-7399 stores each number by line, once. The order is already line by line, so results stay the same.

**How bundling follows an edit (third landing).** Bundling is greedy: tracks take turns in rank order and claim stretches.
- Each turn records the grid squares it read. Only the functions that read tracks or ownership do the recording.
- A changed track, label or claim marks its squares. Any turn that read a marked square runs again, in rank order.
- A turn sees only claims by earlier turns, plus its own. So a rerun can affect only later turns, each runs at most once, and it ends.

**Why nothing simpler works**

| Simpler model | Why not |
|---|---|
| Full pass in the background after each edit | 2.4 s New York, 6.2 s Asia, for every edit |
| Redo within a fixed distance | A margin. Claims pass along lines past any distance |
| Keep neighbors fixed (build plan) | The edited game and the reloaded game differ |
| Decide bundles place by place, with no turns | Removes the follow-on entirely, but changes which lines bundle, so it needs new pictures and her eye |

The last one is **on the edge**. Measured on New York at zoom 15, taking a whole line out really changes only 0 to 11 of 186 bundles, so the turns matter little to the result. I would not reopen accepted bundling now. If the third landing proves hard to get exact, do this instead of adding repairs.

**Track rules:** 0 rows added, 0 removed.

### What an edit can change, and how far it reaches

| Thing | Reach |
|---|---|
| Tracks, joints, meeting points, a double drawn beside | That line only |
| Which of its own strands a track is | Lines with track within 45 m |
| Which lines bundle | Turns that read a marked square, then later turns through claims |
| A bundle's order at zooms 14 and 13 | Bundles whose tracks are in a changed bundle one zoom closer |
| A neighbor's push | Its own bundle |
| Swap zoom | Every piece tied to it along the lines, then 100 m of smoothing and that line's joints |
| Easing length | Every line that jumps into that bundle |
| Metres along an edited line | Every bundle holding that line, since stored hits count metres from the chain's start |

The last row is a trap: a longer line shifts its stored metres far from the edit. The third landing counts a stored hit as a read. The fourth measures metres from each stroke's own start instead. That can move places by up to one 10 m slot, so its hashes will change.

### The count for a normal edit

| | New York | Asia |
|---|---|---|
| Lines whose rows change | usually 1, plus any sharing cut track | same |
| Turns run again, zoom 15, one whole line removed (measured) | 1 to 48 of 112, middle about 21 | not measured |
| Bundles those turns lead (measured) | 1 to 96 of 186, middle 52 | not measured |
| Bundles that really differ (measured) | 0 to 11 of 186 | not measured |
| Chains in all | 297 | 806 |
| Bundles at three zooms | 536 | 1,162 |
| Points out | 387,010 to 420,135 | 955,791 |
| Rows redone | not measured | not measured |

- **Always over the whole network:** placing edited tracks in the rank list (297 or 806 entries), and joining opening pieces (641 or 570). Both are small lists.
- **Whole turns are too slow.** The middle case is about 17% of New York's km, which I guess at 170 to 380 ms of bundling. Redoing only the changed stretches is about 3%, roughly 30 ms. That is why there is a fourth landing.
- T-7399 fills the gaps in this table (section 9).

### What is kept

- **Owner:** one Rust object around `Laid`, held by the clock worker once T-7373 calls it.
- **Dropped:** on a new load, or when the line size setting changes.
- **Kept:** tracks, one point list with three square tables, claims, bundles, orders, looks, opening pieces, jumps, and squares read.
- **Not kept:** moves, stored samples and rows.
- **Memory:** T-7399 keeps nothing between calls, so it adds none, and it drops two copies of the grid's points. From the third landing I guess about 100 MB or more on Asia, mostly bundles, plus 12 to 15 MB of squares. That landing must measure it beside the full pass's own growth in the same run.

### One path for every change (third landing)

`update(rows of changed or new lines, lines gone)`:
- **Load:** every line is new.
- **Add, delete, edit, undo, redo:** the lines whose rows differ, which `clockMain.ts#lineLists` already finds.
- **Color or list order:** no row changes, so no work. Neither is in the rows.
- **An edit shown ahead:** the app restyles the old places (T-7372). No layout runs.
- **A second edit before the first pass ends:** it adds marks. A mark clears only when its unit is made, so T-7373 can stop between units.

## The four landings

| | What lands | After | Guess |
|---|---|---|---|
| **T-7399** "Line layout numbers belong to their line" | Storage by line, one point list, the reach count. Same output | T-7421 | 150 min |
| **New A** "Each line has its own place table" | `places` and `write` work per line. Same places | T-7399 | 120 min |
| **New B** "An edit redoes only the turns it reached" | The kept object, `update`, marks, the equality test | A | 180 min |
| **New C** "An edit redoes only the stretches it reached" | Turns and lines redone between places where the track runs alone. The timing gate | B | 150 min |

- Move T-7373 to `{after: C}`.
- C is skipped only if B's timed edits already match today's bands plus slots in the same run.
- A, B and C each need a short plan. B's and C's should start from T-7399's count.

## 2. What changes in T-7399

- **`near.rs#Tracks#from_polylines`**: strokes, chains, meets and ties are stored under their line. A stroke or chain is named by its line and its place in that line. The sort stays.
- **`near.rs#Hit`**: names its stroke and chain that way.
- **`near.rs#Grid`**: one shared thinned point list, with a square table per zoom that can add or remove one line. Copy the shape of `track/cross.rs#Grid`.
- **`near.rs#Grid#crossing`, `test_seg`**: the nearest hit no longer depends on walking order. Ties go to the lower line, then stroke, then place.
- **`bundle.rs#strands`**: asks the zoom 15 square table. Its own grid and the whole-network `max_k` go, and a fixed bound pads the search.
- **`bundle.rs#OwnerMap`**: claims stored by track, not in one long list.
- **`bundle.rs#find_bundles`, `add_run`, `strays`**: "made this turn" is stored on the bundle, replacing the comparisons of bundle numbers.
- **`bundle.rs#chain_order`, `order.rs`, `slots.rs`, `table.rs`**: use the new names. Same arithmetic.
- **`mod.rs#Laid`**: `find` builds the point list before `strands`.

**Stop rule:** if any output hash differs from T-7421's build on the same save in the same run, find the cause before going on. Only the nearest-hit tie rule may change one. If it does, land that alone first, with its picture.

## 3. Readers (master file:line; re-grep after T-7421)

| Thing | Owner | Readers |
|---|---|---|
| `Tracks::from_polylines` | near.rs:412 | mod.rs:183; places_tests.rs:88-89, 206, 224, 263, 275, 289, 300, 313, 385, 409, 426, 444, 459, 473, 483, 493-494, 529, 643 |
| `Grid::new` | near.rs:758 | mod.rs:192; bundle.rs:239; places_tests.rs:120-121, 225, about 347 |
| `strands` | bundle.rs:191 | mod.rs:185; places_tests.rs:106-107, 290, 301, 314, 386, 410, 427, 445, 460, 474, 484, 495-496, 530, 644 |
| `chain_order` | bundle.rs:66 | mod.rs:16, 184; places_tests.rs:387, 411, 430, 446, 461, 476, 485, 497-498, 531, 645 |
| `find_bundles` | bundle.rs:1187 | mod.rs:16, 202; places_tests.rs:7, 348 |
| `order_bundles` | order.rs:472 | mod.rs:217; places_tests.rs:894 |
| `own_looks`, `opening_zooms` | slots.rs:202, 342 | mod.rs:224, 225 |
| `raw_swaps` | table.rs:295 | table.rs:585; places_tests.rs:1551 |
| `lay_out` | mod.rs:234 | mod.rs:243; places_tests.rs:142, 716-717, 728, 742, 809, 864, 888, 913, 1004, 1041, 1126, 1286, 1355, 1425, 1455 |
| `place_lines` | mod.rs:242 | bundles.rs:5, 47; places_tests.rs:1074 |
| `line_places` | bundles.rs:27-47 | code-map.md:100; scratch `t7398/time.mjs`, `steps.mjs`; no app caller |
| Whole-network indexes (`owners`, `runs`, `chains`, `strokes`, `meets`, `ties`) | their structs | uses per file: bundle.rs 85, table.rs 40, slots.rs 15, order.rs 11, near.rs 10, mod.rs 4, places_tests.rs 96 |

`find_bundles` in `legacy.rs` is unrelated.

## 4. Deletes

**T-7399**
- the grid `strands` builds for itself, and `max_k`
- whole-network stroke and chain numbers
- `OwnerMap`'s single list with its `base` and `len`
- two of the three copies of grid points

**Later**
- **A:** the whole-buffer `write`.
- **B:** the free function `line_places`, replaced by the kept object. No second full-pass route stays.
- **T-7373:** `constant_place`, `line_places_of` and its test.
- **T-7302:** the old drawing and `?places=1`.

Saves hold none of this, so none convert.

## 5. What the player will see

Nothing. The game does not call this layout yet. There is no new text and no changelog item.

**Not asked for:** nothing.

## 6. Edit time

T-7399 adds nothing to an edit, because no edit calls this code. The full pass should do less work, since one of its four grids goes. There is no whole-world scan in a loop, no skipped cache and no whole-save work per edit.

## 7. Derived state

- **T-7399:** none outlives the call.
- **From B:** the kept layout is derived from the lines' rows. It is synced only in `update`, and its test compares it with a fresh pass.

## 8. Production files

- `trainworld/sim/src/track/places/mod.rs#Laid#find#settle#lay_out#place_lines`
- `trainworld/sim/src/track/places/near.rs#Tracks#Stroke#Chain#Hit#Grid#from_polylines#find_joints#new#crossing#test_seg`
- `trainworld/sim/src/track/places/bundle.rs#chain_order#strands#OwnerMap#BundleResult#find_bundles#add_run#strays`
- `trainworld/sim/src/track/places/order.rs#order_bundles#order_one#leavings#NearerSides`
- `trainworld/sim/src/track/places/slots.rs#own_looks#own_look#opening_zooms`
- `trainworld/sim/src/track/places/table.rs#places#write#raw_swaps#Look`
- `trainworld/sim/src/track/wasm/places_tests.rs#*`
- `trainworld/docs/code-map.md`
- `trainworld/notes/T-7399.md` (new)

`wasm/bundles.rs` changes in A and B.

## 9. Tests and commands

Head each new test with `// docs/ui-map.md "High-speed track and lines sharing track"`. Copy the fixture `lay_curved_corridor`, which lays track and lines the game's way, and use `scramble_polylines` for shuffled rows.

**New tests in T-7399, and what each must show**
- **Numbers stay put:** with two corridors far apart, adding a line to one leaves the other's stored tracks, claims, bundles and orders identical.
- **Patched squares:** removing a line and putting it back gives the same answers as a fresh table, for every track.
- **Order free:** shuffled rows give identical output, including two tracks at equal distance.
- **Reach count (`#[ignore]`, New York and Asia):** load the save, make an edit through the game's API, run two full passes, and print the lines, turns, bundles and rows whose inputs changed and whose results differ. Edits: a station on shared track, a stop added, a line added, a line deleted, a piece of track moved.

If a shape doesn't reproduce in two runs, stop and report which shape is needed.

**The drift check (B):** after each of the edits above, plus undo, redo, a planned line and a far crossing line, the kept result equals a fresh pass byte for byte in rows, places, orders, opening zooms and claims. A planted fault that skips one mark must fail it. It runs on the small corridors in the normal suite, and on New York as `#[ignore]`.

**Commands for T-7399**
1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`
2. The same with `test places` while working, then `test` once.
3. The same with `test places_nyc_woodside_is_one_bundle_until_it_opens --ignored --nocapture`, plus the New York table test.
4. Copy the Warsaw save with `trainworld/tools/worker_copy.py` into `artifacts/trainworld/scratch/t7399/`, then `test places_warsaw_lone_line_stays_out_of_bundles --ignored --nocapture --save <copy>`.
5. `agent_cargo.py wasm`, then compare hashes for New York, Asia and Warsaw against T-7421's build, using a copy of `scratch/t7398/time.mjs`.
6. `node trainworld/checks/edit-work.mjs t7399`, to show that existing edits cost the same.
7. Done: `node trainworld/checks/gates.mjs --change refactor`

I read these forms in existing notes and did not run them against the worker allowlist. "Results on master" for plan-check question 6 are still to be taken: the builder runs steps 3 to 5 on T-7421's build first and writes them in the notes.

**Speed**
- **T-7399:** counted WASM instructions for the full pass (`checks/lib/wasm-count.mjs`) must not exceed T-7421's in the same run.
- **B and C:** count each edit as a share of the full pass in the same build.
- **C, at the end:** one timed Helium run of the same edits against today's `lines.bands` plus `lines.slots`.

## 10. Estimate

**About 150 minutes, one Opus builder.** The 110 in the brief looks low. The earlier redraw landings were guessed at 80 to 120 minutes and took 2 h 42 (T-7370), 3 h 05 (T-7368), 4 h 16 (T-7379) and about 4 h 29 (T-7398). This one adds less new code, but touches about 165 index uses in the six `places` files and about 96 in tests.

It is over the 90-minute limit, and I would not split it again: half-converted numbering would need both kinds of number at once.

VERDICT: simplest for byte-for-byte with today's bundling. On the edge: deciding bundles place by place would be simpler still, but it changes which lines bundle.
