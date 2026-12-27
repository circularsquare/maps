# T-7950 and T-7951: a crossover beside a ramp breaks the whole line

Track lead, 12-26, from Anita's report. Her save: `C:\Users\anita\Downloads\trainsworld-north-america-day-875.save`, line 258 ("Line 8"), The Shore 11893, Lorne 11891, Broomhill 11825. Counted with 8800's build, on her save, by calling the same functions as the clicks.

## What she sees

- The Shore and Lorne, Auto-build off: trains go 137 km between stops 1.6 km apart. The game offers 2 crossovers that save 54 min. She accepts: "The platform would be on a ramp", nothing is built, the detour stays.
- The Shore and Broomhill: no route, "Trains can't turn back near Broomhill". She knows Broomhill has room.

## Why

1. **A cut on a curve moves the ramp after it.** Piece 9492 is double, 1,057 m, ramp from 619 to 819 m, The Shore's platform from 854 m. A branch drawn from it and constructed alone: at 554 m it builds and the ramp stays; at 570, 580, 590, 600 and 612 m Construct is refused with `PlatformNotLevel`. So from about 50 m before the ramp's foot the ramp slides onto the platform. By reading: a cut in an arc gives each part a new PI, the ramp is centred between PIs, and `bridge::hold_ramps` is there to put it back (T-4112). `cut_vertices` keeps the slid ramp when `hold_ramps` returns None. That it returns None here is inferred, not printed.
2. **The offer is made without asking whether it can be built.** The placer puts The Shore's crossover at about 563 to 619 m, against the ramp's foot. `lay_plan` sketches it unchecked, so nobody notices. `price_laid`'s dry run is refused, and the refusal becomes a price of 0 (`unwrap_or(0.0)`): the offer in her save says 2 crossovers, price 0.
3. **One refused crossover takes the others with it.** For Broomhill the plan has a crossover 105 to 191 m from Broomhill, which is fine as far as the plan goes, and the same bad one at The Shore. Nothing is laid, so the fault names Broomhill, where the turn is missing.
4. The Shore doesn't need the second one. Her own crossover past the platform (9496) is used by the line that runs; with it deleted the line has no route at all. The game wants one before the platform because it is quicker.

## T-7950: cutting track never moves a ramp (Opus, 60 min; can start now)

Rules it keeps: R3 (a placed rail moves only in an edit of that rail). No rule changes, no new text.

- First print what `hold_ramps` meets for the cuts at 570 to 612 m, and write the cause here.
- Fix it in `hold_ramps` / `build` (`bridge.rs`), so that a ramp starting a few metres after a cut on a curve is held. No special case for stations or crossovers: every cut goes through `cut_vertices`.
- Then count, on the typical and the big player save, cuts every 10 m within 100 m of a ramp on a curve, both sides: how many still can't be held. None: `cut_vertices` returns an error where the hold fails, so a ramp can't slide unseen. Any left: stop and send me the count and one example, because an error there could refuse a Construct of something already drawn.
- Files: `sim/src/track/bridge.rs`, `sim/src/track/net/paths.rs` (`cut_vertices`), `sim/src/track/wasm/t4112_tests.rs`.
- Test: one case in `t4112_tests.rs`, the curve and ramp of piece 9492 copied from her save, cut at 554, 570, 590, 612 m and at 563 and 619 m together; the ramp stays within 1 m. It must fail on master at 570.
- Done on her save: The Shore + Lorne, accept the offer: it builds, no detour. The Shore + Broomhill with Auto-build on: the line runs.

## T-7951: a crossover plan is one the game can build (Opus, 75 min; after T-7727 landing 2 and T-7935 landing 3, same functions)

Rules it keeps: R36 (a preview and its edit agree), R80 (else the nearest fitting spot). No rule changes, no new text.

What a player sees: an offered crossover always builds when accepted. Where one spot doesn't work, the game uses the next one. Where a crossover is only there to save time and can't be built, the line gets the others and runs.

- The placer judges each crossover by the checks the build runs. A refused spot is out for the rest of that edit, and the search goes on with the next spot, then without that candidate. T-7935 landing 3 already carries refused candidates through one edit: use that list, don't add a second.
- `price_laid`: a refused dry run means no offer, never a price of 0.
- Cost: the check runs per laid crossover. Count the edits with `edit-work.mjs` as the brief's row says; over 5% on any click, tell me before landing.
- Files: `sim/src/track/wasm/turns.rs`, `wasm/crossovers.rs`, `wasm/detour.rs`.
- Test: a scene where the quickest spot is refused for a reason other than a ramp, with a second spot that fits, and one where no spot fits at the end that already has a crossover: the line runs, with the other end's crossover laid. Offers off and on (Auto-build).
- The hover (`click_path`) and the click give the same answer in both scenes.
- Waypoints use the same placer (`PendingLineEdit::Via`), so they get this too; one of the scenes is run with a waypoint.
