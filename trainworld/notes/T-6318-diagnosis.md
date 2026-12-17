# T-6318 diagnosis: symmetric `whole` check vs the T-6315 bay test (12-17)

**What the T-6315 test protects.** A click on a bay track near its loose end, level with a station on the main line beside it,
places a station against the bay's buffer (E14, end pad 3 m) and draws the ghost there too, ahead of joining the main
station (`planned_mid` and `station_ops_with` check `bare_end_at` before `beside_level`; T-6315.md rerun 3: "End placement
takes precedence over joining a station beside the track"). `beside_level(...).is_some()` is the precondition that makes
both answers possible, so the order is what is tested. The NoRoomToSpread on the Side pick is incidental: rerun 4 kept the
refused ghost only to check the ghost sits at the end (1957), then placed the outside face.

**Observation** (one run, temporary prints, bay ending at 2100.5; s = 2040.5 is the 2060 setup's click, 60 m from the end):
`s=2040.5 bay_whole=false main_whole=true bay_sees=[1, 1] main_sees=[0, 0]`, `beside_level@2040.5=None bare_end@2040.5=Some((true, 3, 60.0))`;
`s=1997.5 bay_whole=true ... bay_sees=[0, 0, 1, 1] main_sees=[0, 0, 1, 1]`.
So under the symmetric check a piece whose loose end is within half a platform of the click never has a level neighbour:
`bare_end_at` (reach half + 1 m) and `beside_level` can both answer only when the end is 100-101 m away. At 2100.5 the main
station's read now takes in the bay too, so the spread fits (`blocked[0]` 1.0, not 0.0).

**(A) symmetric for all callers** changes every caller: spread.rs:599 `spread_covers_member`, :977 and :999 `expand_cluster`,
lanes.rs:57 `lane_shifts` (keep_own), and stations.rs:1204 `beside_level`, across.rs:124 `lanes_at`, layout.rs:56,
demand.rs:122, wedge.rs:472 570 687 832, upgrade.rs:88 (not keep_own). The test can only be rewritten inside that 1 m window,
where the refusal is gone; the end-before-beside order becomes all but dead code, and wedge reads at a Y (pieces end at the
junction) may lose neighbours they see on master (not run; read from the code).

**(B) far-side `whole` only when `keep_own`** changes the four keep_own sites above and nothing else; `beside_level`,
`lanes_at`, wedges and the rest read as on master (minus the family test). The plan's reason for change 1 was "the long
piece's tracks would sit in two groups", which only the spread readers (`lane_shifts` via `for_each_group`,
`station_track_shift`, `expand_cluster`) see. T-6318's goal holds: drawn bundles don't read `lanes_around`; a tram stop clicked
level with a train station joins through `beside_level`, unchanged; its spread groups read over the longest platform with the
symmetric check (t6318_short_piece_beside_long_no_duplicate_group asks the same of both options). In this test bay and main
are both 200 m rail, so every read under (B) equals master's and the test passes as it was.

Pick (B): four call sites, test unchanged, goal intact.

Next: in `lanes_around_in` gate the `corridor_span(e, s, half).1` check on `keep_own` (busway test stays for all), revert reach_tests.rs to master (bay end 2060, 60.0, 1957), drop the two t6315 entries from T-6318.md, and rerun the full suite.
