# T-8607: some tracks of a bundle can become monorail, rubber-tired metro or maglev

Checked twice: the first failed (`T-8607-check.md`) and sections 2 to 6 were mended; the second passed with fixes (`T-8607-check2.md`), worked in.

Plan, 2026-12-31, by the track lead. [R] = read in the code on master, [T] = tried on master's WASM of 12-31 20:29 (`artifacts/trainworld/scratch/track-lead/t8607/hand2.mjs`, `lines.mjs`), [G] = guess. Rust paths are under `trainworld/sim/src/track/`.

Her words, 12-31: "oh it says select all tracks to change this? if i try to change 2 tracks to rebuild. is it cuz theres stations on this segment? would be nice if it just split the stations. tho that does seem liek a good bit of additional work. er actually yeah it just seems to say "select all tracks to change this" even if theres no stations. is this supposed to work...?"

**It wasn't supposed to work yet.** T-8494 let only regular and high speed mix within one piece, as they carry the same trains. My plan then said the rest would be removed and drawn beside. This is that, done by the button.

**The split is after 0.6** (about 1,100 lines, two days with its reviews [G]; it moves stations and lines). **For 0.6: the hover, section 1.**

## 1. For 0.6: the hover

A greyed type button says "Select all tracks to change this". It no longer names the type and doesn't say what does work.

| Where | Old | New |
|---|---|---|
| a greyed type button, regular or high-speed track partly selected | Select all tracks to change this | Rubber-tired metro (new line) Select all tracks to change to this type (new line) Some tracks can be regular or high speed |
| a greyed type button, any other track partly selected | Select all tracks to change this | Rubber-tired metro (new line) Select all tracks to change to this type |
| level, speed limit, Copy, Construct, Enable/Disable | Select all tracks to change this | the same |

The first line is the button's own name, as the other type buttons have it. The last line shows only where it is true: every kind selected passes `perTrack`, and High speed is offered (`kindOffered`). Two new strings, `blueprint.wholeOnly` stays for the last row.
App only, `ui/Blueprint.tsx#BlueprintBar` (`typeOptions`) and `en.json`, about 15 minutes, Sonnet or Neon: typecheck and one screenshot. Changelog: none.

**What works today by hand** [T]: remove the two tracks, pick Rubber-tired metro, draw it beside the rest, add stops on it: one bundle, one station at each place, and it constructs. The new pair stands 2 m further out than the old tracks, and a middle pair comes to lie outside the bundle.

## 2. What the player will see after 0.6

- With some tracks selected, the monorail, rubber-tired metro and maglev buttons work as with all of them: blueprint changes at once, built track shows a price and Rebuild.
- **The tracks change where they are.** No rail moves. Nothing else about the bundle changes.
- **A station on them stays one station** with one name. Its platforms at the changed tracks serve the new type, the others the old.
- **Lines on the changed tracks become lines of the new type**, with its trains, as when the whole track is rebuilt (T-8493). Lines on the others aren't touched.
- **Tracks joined to others that stay can't change alone**: a crossover between them, a branch, the same track going on past the selection, or a line that runs on both (out on one track of a double and back on the other). They are outlined red, with the text the game has: "Monorail track can only join other monorail track." Shift+click further along takes the whole length.
- From then on they are two bundles' worth of track side by side: a click selects one of them, as where the player drew two types beside each other.

Any count works: one of a double, two or three of a quad, the middle two.

## 3. Why it is much smaller than the old split

The six landings of 12-30 split a bundle for every type, level and limit (`git show 013de5da3:trainworld/notes/T-8494-plan.md`). Half of that was making the two halves work as one railway: crossovers between them, turning, joints with three ends. **These three types join only their own kind (R109), so the halves are two railways and need none of it.**

| | Old split | This |
|---|---|---|
| Ends of the two halves | shared, so every test of a joint had to learn it | each half its own [T: passes every check at the same spot] |
| Crossovers and turns between the halves | a landing of its own, the largest unknown | none can exist |
| A line on both halves | had to be carried | the tracks don't change alone while one runs there |
| A piece of 4 m spacing between two pieces | unknown | [T] accepted, also with the middle pair between the outer two, built and constructed |
| One station on both pieces | to build | exists (R14), and forms by itself [T] |

**Tram stays greyed on part of a train bundle.** It joins train track, so its halves would need the shared ends again. She named the three others. The hover covers it.

## 4. The model

One new step, **taking tracks out of a bundle**: the picked tracks get pieces of their own, same type, same place. After it the picked track is whole pieces, and the rebuild that exists does the rest (T-8493: type, lines, trains, station, price, refusal). Nothing new is saved, no old model stays.

`carve(net, picks: &TrackPicks) -> (Carve, Vec<Refusal>)`, new file `wasm/carve.rs`; `Carve { ops, piece: old -> new, node: old -> new }`. **The tracks that stay keep the old ids**, so only what is on picked tracks is renamed.

1. **Which track goes together.** From each picked track follow what it is joined to, track by track: across the joints at its ends (`joined_at`, which covers stored connections and the auto rule) and at planned junctions along it (`blueprint_nodes`, which `joined_ends` doesn't look at). **Two tracks also count as joined where one line runs on both**: a line that turns back at a Terminal or a bare end comes in on one track of a double and leaves on the other, with no crossover between them. Its way back is read by `back_path`, as `line_back` is empty for such a line.
   If a group reaches a track that stays, it is refused whole with `Issue::JoinsOwnOnly`, as `Joined::collect` does for whole pieces. So no edit here stops a line or moves one to other track. A piece with a move waiting is refused with `Issue::PendingMove`, which the game has.
   A crossover with both ends on picked tracks goes along whole, planned ones on built track too (`with_crossovers` leaves those out today: here they are in the group).
2. **Pieces.** `Tracks::without` gives both halves from one piece: surviving tracks keep their offset and the way they run [R]. Each half keeps only the planned junctions that still have a track on it (`without` copies all of them to both). The new piece has the same line and levels, the same bundle and a free slot. Built, planned, limit and enabled go along.
3. **Ends.** Each node of a picked piece gets a twin at the same place, height and heading, and the new pieces end there. Connections are named by track end ids (T-4826), which go along: each pair goes to the node both its ends are at now. A node that no staying track uses isn't doubled: it goes with the picked tracks and keeps its id. **Where the node is itself a station whose platforms are all on picked tracks, the picked pieces keep it and the staying ones get the twin**, as a platform at a piece's end must stand on that end.
4. **Stations.** Platforms are stored per track (`PlatformAt::On { piece, key, .. }`) [R].
   - All of a stop node's platforms on picked tracks: the node itself goes over and keeps its id. So everything that names it stays right: links and walks between stations, bus stops standing at it, rank, settings.
   - Some of them: those go to a twin stop node in the same station, which holds name, upgrades and fare for both [R: `Station`]. An island between the halves serves both, each from its own stop node (`t6318_tram_beside_train_joins_one_station_and_shared_strip`).
   - **Pushes** are stored at a station for every track it moves, also for tracks of other pieces farther along. One pass over the stored pushes of the edit's stations and of those whose spread names a picked piece renames them (`Op::Spread`). Nothing is solved again (R3, R7).
5. **Lines.** A line goes over if its way is on picked tracks (`entry_track`; step 1 saw to it that no line is on both). Renamed by one function: both ways (`path`, `back`), the stops' node, `serves`, platform and list, waypoints, and `only`.
   A line with no way, which no track shows: it goes over only where none of its stops has a platform left on the track that stays. Else it stays as it is, with its picked platforms on the changed track let go as when that track is removed. Such lines are found as `family_ops` finds them, by their stops.
6. **The change of type** runs as `plan_with_pre` does for a removal: `ops` on a sketch, then `plan_edges` with the new pieces whole. **The sketch stays until `rebuild_plan` has read all it needs**, as its price and lists read the pieces by id. Then it is taken back, and `ops` and the plan go in as one edit. Nothing taken: nothing was split. One undo in blueprint, none for built track, as today.
   - **Price:** only the new pieces are in `changed`, so the staying half is never charged, nor a station that only got a twin. `full_price` compares the new piece with the old one it came from (`Carve.piece`), crossings too: a crossing that was there before isn't charged again.
   - **What the app gets back names old pieces with their tracks**, never an id it doesn't have: refused and changed pieces and the new looks (`rebuild_quote_looks`) go through `Carve.piece` backwards. The app shows part of a piece already (`trackMasks`).
   - **Selection after the edit:** the new pieces whole, whose ids the edit returns. Today's match by piece and track would leave it on the tracks that stay.
   - Blueprint with a move waiting elsewhere goes through `change_blueprint`'s planned view: `carve` runs inside it, before `plan_edges`, and is handed the waiting moves that `change_blueprint` takes out first (`moves`), or step 1 couldn't see them.

**Who asks for it:** `plan_edges`, where `some` is set and the target's join group isn't the piece's own. What `kind_ok` then lets through, all of it: part of a regular, high-speed or tram piece to monorail, rubber-tired metro or maglev; part of a piece of one of those to another of them, or to regular, high speed or tram. Still refused: part of a train piece to tram and back (they join), busway and cable. In the app `typeFits` says the same. The mixed piece of T-8494 (regular and high speed) stays.

**Changing back.** The pair becomes train track again and stays its own piece. Blueprint: undo makes it one again. Two of a quad then work as two doubles beside each other do, which the game has; **one track of a double stays a single track with its own ends, and two such singles don't turn trains** (run on 12-30). So landing 2 puts them together again.

**Price.** What the whole-track rebuild of a piece with that many tracks costs, trains included. Upkeep: each piece pays a base share, so 2 and 2 costs 2.0 where 4 cost 1.8 (`tracks_share`) before the new type's own rate, as for track drawn beside. No new rule for it.

Rule rows: none added, removed or reworded. R1, R3, R7, R14, R109 are used. Save format: unchanged.

**Stops and waypoints:** both are renamed by step 5's one function.

## 5. Landings

1. **The step and the buttons** (sim about 700 lines, app about 80, tests about 220 [G]; Opus). First, alone and before the rest: one test that takes two tracks of a built quad with a station and a line on them out of the bundle, type unchanged, and finds every rail, height, platform, way and departure as before. Beside it a list, by grep, of every stored thing that names a piece, a track or a stop node, each with the step above that renames it or why it needn't. If the test can't be had without touching the route search or how pushes are solved, or the list finds a kind of thing not named here, stop and report.
2. **Together again** (about 100 lines [G]): an edit that leaves two pieces of one bundle with the same line, height, type, limit and built state, with both pairs of ends at one place and nothing else joined there, makes them one piece. Only pieces the edit touched are looked at; loading joins nothing. Not before landing 1 has been played.

Edit time: the joins are followed only from picked tracks. Lines with a way are found by piece (`lines_over`); those without one by one pass over the lines, which the change of type makes today too (`family_ops`). Both only on a click. Hovering a button does nothing new; choosing a type on built track runs the quote, which does the split on a sketch: `edit-work.mjs` shows it on typical, then big.

## 6. Tests of landing 1 (Rust)

Steps in `tracks_of_two_types_in_one_piece` (`wasm/edit_table_tests.rs`, R1) and `track_changes_type_with_all_it_joins` (`wasm/rebuild_tests.rs`, R109), on `scenes::four_track()` and a double. No new `#[test]`: section 5's first test is a step there too, beside `some_tracks_rebuilt`.

- The test of section 5, then the same with the type changed to each of the three: the other two tracks, their lines and stops as before; the taken line has its new trains and runs.
- Which tracks: 2+3, 0+1, the middle two, one of a double without a line, three of four. Each: rails within 1 mm, one station at each stop.
- Refused, nothing changed: a crossover between the halves, built and only planned; a selection that ends partway along; one track of a double with a line on both; part of a train piece to tram. Own crossovers of the taken pair go along.
- A station 200 m farther along whose platforms push the taken tracks: no rail moves.
- An island between the halves serves both. A Terminal and a picked platform keep working.
- A line with no way, with platforms on both halves: it stays, the edit goes through.
- One undo in blueprint gives the network as it was. Built: price quoted equals price charged, and equals what the same change costs on a piece that only ever had those tracks; a road crossing under the bundle isn't charged twice.
- Save and open after: the same.

**Expected results that change: none found by reading.** No test holds a partly picked piece refused for these types. If one does, name it: that change is approved. Any other: stop and report.
One game run on her shape (`four_track()`'s: quad, two stations), two tracks Shift+clicked, Rubber-tired metro, a picture before and after with the bar. If it doesn't come up in two runs, stop and report the shape you need.
Changelog, one item, area track: "rebuild some tracks of a bundle as rubber-tired metro, monorail or maglev".

## Production files

0.6 hover:
- `trainworld/app/src/ui/Blueprint.tsx#BlueprintBar`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`

Landing 1:
- `trainworld/sim/src/track/wasm/carve.rs` (new)
- `trainworld/sim/src/track/wasm/rebuild.rs#plan_edges#kind_ok#rebuild_plan#full_price#rebuild_quote#rebuild_pieces`
- `trainworld/sim/src/track/wasm/links.rs` (the blueprint change of type)
- `trainworld/sim/src/track/wasm/rebuild_tests.rs`, `trainworld/sim/src/track/wasm/edit_table_tests.rs`
- `trainworld/app/src/game/blueprintPick.ts#typeFits#kindPicked`, `trainworld/app/src/game/rebuild.ts`, `trainworld/app/src/map/blueprintBox.ts`, `trainworld/app/src/workers/clockEdits.ts`, `trainworld/app/src/ui/Blueprint.tsx`
- `trainworld/docs/ui-building.md`, `trainworld/docs/track-and-service.md`, `trainworld/docs/code-map.md`, `trainworld/changelog/next.json`

VERDICT: simplest

## Added while building (agreed by the orchestrator, 01-02)

- A stop node with planned platforms and no laid one has no station price yet. This holds for every station, and came from Opus's first review.
- New refusal, with new player text: "A crossover here runs over the tracks between."
- A rebuild prices every part of a piece that is cut at planned junctions, where before the parts with new ids were free (second changelog item).
- Left over: T-8771, a rare case where a built station's worth goes up by a whole station.
