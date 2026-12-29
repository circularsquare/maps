# T-4248 landing 2: Opus's review (12-29)

## What to do (orchestrator), after T-8198

- Point 1: settled, `from_lonlat_near` came with landing 1's mends (384967910).
- Points 2 and 3 now, small: the trip explorer's clicked point and `StreetGrid::at` (with `lonlat_box`'s reader) go the short way too.
- Point 4: into landing 3's list; `docs/world.md`'s sentence says "every lookup" only once that is true.
- Point 5: name the Aleutians in the doc and the changelog item too.
- Point 7: use `wrap_lon` from `shared/frame.rs` instead of the private `gap`.
- At the landing here: one figure diff on the typical save.
- The zones themselves: T-8241.

## The review

I read the diff and master only. I ran nothing, and I couldn't check that the branch compiles.

1. **The sim half may not build: check this before landing.** Seven sim calls use `Frame::from_lonlat_near`: `demand/cross.rs`, `everyday.rs`, `pack.rs`, two in `intercity/market.rs` and two in `intercity/setup.rs`. The function isn't in this diff, in master's `sim/src/shared/frame.rs` (only `from_lonlat`, line 169), or in `t4248-sim.diff`.
   - Either `frame.rs` was left out of the export or the branch sits on something not landed.
   - I couldn't check that its 45 degree rule matches the app's `NEAR_LON` (`frame.ts`, diff line 215). If they differ, page and worker disagree.

2. **Page and worker still disagree in the trip explorer.** `demandQueries.ts:1161` sends the clicked point through `worldToMarket`, which uses plain `fromLonLat` (`cities.ts:88,102`) with a longitude of -180 to 180.
   - The market keeps a zone's position from a longitude that runs on past 180 (`intercity/build.rs:280-285`), and its frame is equirect, which never wraps. `zone_near` (`exports.rs:206`) then compares points 360 degrees apart.
   - Player: a trip from the far side of such a zone finds no 6 km area, so the explorer falls back to whole-place figures (`tripView.ts:585-593`).
   - Fix: fold the longitude in `build.rs:280-285`, or compare the short way in `zone_near`.

3. **Bus street speeds still go the long way round.** `sim/src/track/streets.rs:170` (`StreetGrid::at`) uses `pack.from_lonlat`, and the landing plan's table of places doesn't list the file.
   - Player: in a zone over 180, buses past the line run at the default town speed (`net/store.rs:680`), so their times are wrong.
   - Fix: use `from_lonlat_near` there. `lonlat_box` (line 162) also returns an east side past 180, so check how `rework_buses` compares it.

4. **Three page lookups still measure in world metres, cut at 180.** Each misses cells or centres just across the line:
   - `cellLegs.ts:113-115`: the station tool's nearby trips count only one side.
   - `attractionMarks.ts:797-803`: an attraction by the line can get no cell.
   - `tripView.ts:571`: the nearest place centre.

   These can wait for landing 3 if the notes list them. The new `docs/world.md` line "every lookup takes the copy of a place on the zone's side" is not true until then.

5. **Fares do change for some places today.** `cityNear` now looks across 180, and `stationFareCity` (`moneyRules.ts:427`), `countryAt` (`placeList.ts:79`) and the realm fallback (`realms.ts:128`) all use it.
   - Tonga and Samoa take New Zealand's fares. By my estimate Adak goes from Anchorage's to Petropavlovsk's, so a US island charges Russian fares.
   - A saved line there changes prices, and so riders, on load. The doc names only Tonga and Samoa: add the Aleutians and a changelog item.

6. **Away from 180 I found no change.**
   - **Same arithmetic:** `lonGap`, `lonNear`, `metresToBox` and `lonsMeet` do the old sums in the old order when the gap is under 180. `MoneyTab`'s nearest station can differ only by rounding.
   - **Zone order and signatures:** zone lists stay in registry order. The market grid only renames its keys, so clusters and what is hashed stay the same.
   - **Market rows and cached files:** none are touched.
   - **Pack frames:** they differ only for places over 315 degrees of longitude from the origin, far out of any reach.
   - No solve backs this up. One before-and-after figure diff on the typical save at landing would settle it.

7. **It is one shared helper, not many copies.** The app's versions are all in `frame.ts`, and the old `wrapLng` and three box-distance copies are gone. The exception is a private `gap` closure in `track/localtime.rs`, though `wrap_lon` is already in `shared/frame.rs:209`. Making that public would remove the copy. Not blocking.

8. **Cost is negligible.** Loading adds a few comparisons per station and zone box, and `worldToCity` makes one extra small array per call. A hover adds one cosine per candidate zone in `metresToBox`. `cityNear` keeps its early stop, and no new full scans appear.

No registered zone lies over 180 yet, so 2, 3 and 4 are dormant until one is added. 2 and 3 are small and belong in this landing, because it claims such zones work "the same there as anywhere".

VERDICT: FIX 1, 2, 3, 5
