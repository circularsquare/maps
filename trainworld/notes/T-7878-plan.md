# T-7878: platforms as narrow as 4 m, and less room needed past them

Anita 12-25: "yeah lets look into why we keep 20m clear. i think we could also potentially go with that 4m min width. i guess applied to all platforms, so also like side platforms in bundles." and "we dont have to
solve their exact case, just trying to generally get this to be a bit more forgivign." Her yes to this plan, told in plain words, 12-25 23:31: "ok soudns good. lets do it :)". Background and figures: `notes/T-7878.md`. After T-7863, T-7864, T-7868. One landing.

## Why 20 m

It has no recorded reason. It came in with the first draft of platforms that push tracks (T-4758 W1, "Refused where an S would come within 20 m of a node, platform or ramp", then `params.rs` in f8c4dbec0), the same number as
`BRANCH_CLEAR` for crossovers beside branches. T-4940 and T-5089 kept it while loosening everything else. What it could protect is checked elsewhere: `spread_clear` refuses a moved track that comes within
4 m of any other along the platforms and both bends, and `room_out` stops a bend before the junction, platform or end itself. The bend's own curves end straight and on the track's own line, so nothing has to follow it.
Automatic crossovers keep 5 m from a platform (`PLAT_TURNOUT_CLEAR`), so 5 m is the number the game already uses for "not touching".

## The rule

**A platform between two tracks takes 6 m where the tracks can make room, and never less than 4 m; tracks already far enough apart for 4 m stay where they are. A laid platform keeps the room it has.**

In numbers, centre to centre: a gap of 8 m or more is left alone. A smaller one goes to 10 m. If the station is refused with `NoRoomToSpread` at 10, the whole station is tried once more at 8. Nothing simpler: a flat 4 m would
make every new island on a normal double narrower, and one number can't tell a station laid at 8 m from one laid at 10.

## Changes

1. `params.rs`: `PLATFORM_STRIP_M` stays 6; new `PLATFORM_STRIP_MIN_M` 4; `SPREAD_CLEAR_M` 20 -> 5.
2. `net/spread/lanes.rs` `deficit`, `solve_shifts`: the need of a gap with a platform comes from one function of (gap, width being tried): 0 short from 8 m up, else 4 m + the width. Spare room above 10 m absorbs movement as now.
   `strips_clear`: the need is the least width.
3. `net/spread.rs` `compute_station_spread`: tries 6, then 4 only after `NoRoomToSpread`. The hover, the click, the price and the check share this function, so they agree. `Room::Own` (`init_legacy_spreads`, saves from before
   stored pushes) keeps today's rule exactly: 6 m, no gap left alone, 20 m clear, so those saves open with the tracks where they are now.
4. `spread_delta`: the shift subtracted for the old platforms is read from the stored pushes (a laid gap's need is the gap plus the difference of its two tracks' stored pushes), not worked out again at 6 m. A kept platform keeps that need
   in the new solve too. Without this, taking a platform off a narrow station pushes the tracks 1 m too far each, and off a station laid before this on tracks 8 to 10 m apart leaves them pushed.
5. `net/beside.rs` `beside`, `carry_platform_strip`: same function for the need, so a passing track beside a platform is left where the spacing is already 8 m. No second try there: it draws new track, which has no fixed place yet.
6. `net/spread/parting.rs` `Ahead::together`: its 20 m asks whether two loose ends are level with each other. It gets its own constant, value unchanged.
7. `wasm/wedge.rs`: `ISLAND_MIN_WIDTH_M` becomes the same least width, 4 m and over instead of over 5. Facing platforms on tracks 8 to 9 m apart in existing saves then read as one island (0 fixed minutes to change).
   The builder counts them on both saves in `checks/player-saves.json` and gives the number.

Readers of the two numbers (grep 12-25): beside.rs 80, 128; lanes.rs 336, 399; wedge.rs 15-21, 318, 432, 442, 473, 582; addtrack.rs 218; parting.rs 15, 116, 153, 211; way.rs 237, 243; spread.rs 197, 805, 1188, 1238, 1241, 1322-1327;
stations/shift.rs 158. `addtrack.rs` and `shift.rs` 158 measure the same clear length for a track drawn or a station moved, so they follow the new 5.

## Deletes

None as code. The 6 m re-solve of old platforms inside `spread_delta` goes, replaced by the stored gap.

## What the player will see

- Islands, and side platforms between tracks, fit in places that were refused. On a normal double about 19 m past the platform is enough at the tightest bend, 37 m today; on tracks 6 m apart about 15 m, 34 m today.
- Tracks drawn 8 m or more apart no longer move for a platform.
- New islands on ordinary double track with room look as they do now. Where 6 m doesn't fit, the platform is drawn narrower.
- Bends near a junction or another station can be up to 15 m longer, so trains there run a little faster. Existing stations change only when the player edits them.

## Not asked for

Nothing.

## Rules and goals

No track rule row is added or changed (R3, R8, R59, R85, R91 are the ones to keep). It takes away refusals and adds none.

## Saves, edit time, derived state

No save field: the pushes are stored (`Station::spread`). A refused hover works the station out twice; an accepted one once. Nothing new is derived.

## Tests

First run, 10 minutes: on master, the new cases below fail, and the full Rust tests with only `SPREAD_CLEAR_M` at 5 show what relied on 20. A failure there that isn't a changed number is a stop: report it.

- `spread_tests.rs`, one test per line: an island on a double with 25 m to the next station is laid at 8 m; with 100 m at 10 m; tracks 8 and 9 m apart don't move; side platforms on a quad's middle two do the same.
- Taking a platform off a station laid at 8 m, and one laid at 10 m from tracks 9 m apart with a stored push, puts the tracks back where they were drawn.
- Four singles 5 m apart that fan out 5 m past a 200 m station (`artifacts/trainworld/scratch/narrow/d.mjs`, "tight, fanning"): refused on master; the result goes in the report either way.
- A save with stored pushes, and one from before them, opens with every track where master puts it.
- Changed expected results are listed old -> new. `offset_tests.rs`, `edit_table_tests.rs`, `beside_tests.rs` and `spread_tests.rs` use the constants.

Screenshots for Anita: an island squeezed in at 8 m, beside a normal one.

## Production files

- trainworld/sim/src/track/params.rs#PLATFORM_STRIP_M#SPREAD_CLEAR_M#PLATFORM_STRIP_MIN_M
- trainworld/sim/src/track/net/spread.rs#compute_station_spread#init_legacy_spreads
- trainworld/sim/src/track/net/spread/lanes.rs#deficit#solve_shifts#strips_clear#spread_delta#beside_delta
- trainworld/sim/src/track/net/spread/parting.rs#together
- trainworld/sim/src/track/net/beside.rs#beside#carry_platform_strip
- trainworld/sim/src/track/wasm/wedge.rs#island_stretch#is_narrow_wedge
- trainworld/sim/src/track/wasm/spread_tests.rs
- trainworld/sim/src/track/wasm/offset_tests.rs
- trainworld/sim/src/track/wasm/edit_table_tests.rs
- trainworld/sim/src/track/wasm/beside_tests.rs
- trainworld/docs/track-and-service.md (Platforms take room; Joined island platforms)

## Estimate

About 120 minutes, Gemini Neon. T-3976 and T-4940 were the same functions at a larger size.

VERDICT: simplest
