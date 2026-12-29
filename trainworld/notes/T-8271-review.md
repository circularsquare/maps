I found one real fault: the sim change is right, but the trip window that explains the car's cost was not updated for airport trips.

## Fault

**1. The "By car" equation no longer adds up for airport trips.** `app/src/ui/inspector/TripInspector.tsx:519-528` (helper at `:92`, doc at `docs/ui-trip-explorer.md:93`)

- `trip.rs:233` and `:729` send the road cost already multiplied by 1.5 (`h[12]`). The drive, parking and ownership parts (`h[10]`, `h[11]`, `h[32]`) are sent without the weight.
- The window adds the missing part only when `v!.purpose === "school"`, as "driven by a parent".
- **What a player sees:** open an airport trip whose drive, parking and ownership count as 30 minutes. The Effective time row says 45, but its hover lists the parts and totals them to 30. For an averaged trip, the hover lists parts worth 30 and prints 45 as their sum, because `equation` is given `t.roadPerceived` as the total.
- **On master** the weight was 1.0, so the sum was right. This diff causes the fault.
- **Fix:** add the extra term for any purpose whose road cost is more than its parts, with a label for airports, since "driven by a parent" would be wrong there. That needs a new player string, its `i18n/context.json` entry, and line 93 of the doc. `T-8271.md:21-23` lists the trip inspector as covered, which is true of `trip.rs` only.

## Checked, no fault

I read the code and ran nothing.

- **Applied once, both directions: PASS.** The number is only in `AIRPORT_ROW` (`purpose.rs:216`). Each choice multiplies the car once:
  - local trips, inside the direction loop: `everyday.rs:1027`
  - local walking without rail, both ways: `everyday.rs:746-751`
  - trips across a zone line: `costs.rs:134`, through `pass.rs:606-609`
  - the trip explorer: `trip.rs:226-233`
- **Who gets it: PASS.** It covers the airport purpose, meaning passengers' ground trips (M26). Airport staff are commutes and keep 1.0 (`pass.rs:548`, `trip.rs:172`).
- **Long trips: PASS.** Flights still use the plain drives to the airport (`air_cost`, `costs.rs:231`). The new assertion in the air test checks that.
- **Station choice and crowding: PASS.** The station choice's scale still uses the unweighted car (`costs.rs:128`). Crowding changes only through the extra riders.
- **Totals: PASS.** The weight changes shares and never trip counts. Riders taken from walking are subtracted using the same walking share.
- **Walking across zone lines: PASS, with a known gap.** The packs' stored shares still use the old weight until the next `cross_everyday` run. The note says so and puts it at 0.152% at most, under the agreed 1%. `setup.rs:222`'s comment is untrue for airports until then.
- **Other purposes and old saves: PASS.** The other rows still have their old weights, and multiplying by 1.0 changes no digit. The diff touches no save code. Old saves will show new airport shares when they recalculate, as intended.
- **Tests: PASS.** No existing expected value changed; the diff only adds assertions and renames `school_outings_weigh_the_car_twice`. The new airport and medical comparison uses the same cells, train and ferry fan share, so it does isolate the car's weight. The cross-zone test still checks school, and now checks that airport falls between errands and school.
- **Docs, wiki, changelog: PASS**, except the `ui-trip-explorer.md` line in fault 1. M84, the runtime doc, both wiki copies and the changelog item match the code.

The model is as simple as it can be: one number in one row.

VERDICT: FIX 1
