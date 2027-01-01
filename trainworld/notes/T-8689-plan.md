# T-8689 plan: boarding only is the line's alone (T-8690 second)

Plan, 2027-01-01, on master cac4eb52f and tree platclick (T-8688, landed since as 78e8e6aa7); checked by Neon twice (`T-8689-check1.md`, `T-8689-check.md`) and corrected. [R] = read in the code, [E] = estimate. From `notes/T-8677.md`.
**Two landings in the same update**, T-8689 then T-8690: together about 240 minutes, over the 150 a task may take. No track rule row changes, no goal is made less true.
## Rule
**Only a line's stop can be boarding only or disembarking only; on loading, a marked platform gives its mark to each line stopping there that has none of its own.**
Anita, 01-01: "lets juts have one setting the lines."
## What the player will see
Nothing on loading: trips stay as they were, and the line panel now shows the setting at those stops, where it can be changed. In the station panel a platform has no arrows and one click always removes it.
On the map a platform's arrows go with T-8689 and come back with T-8690, from the lines. Lines added to such a platform later have no limit.
## What the line setting becomes (`give_marks_to_lines`, new, `world/old_marks.rs`)
Per rail line (trams and cable cars too), stop and direction, from the platforms its trains stand at there. The walk is the one `service/build.rs` `rail_line` does today: `Run::stands`, `stop_platform`, and the other platforms an end uses. The setting is written under the stop the line lists (`served` in `rail_line`), not the node its train stands at: in a station of several nodes the two can differ.

| Case | Result |
|---|---|
| The line already has a setting for that direction | It stays, whatever the platform says |
| It has none | The platform's: what all platforms it stands at there forbid, as today. Two sides marked differently allow both, so nothing. One platform of an end with no mark allows both too: it counts as 0 and isn't skipped |
| Several lines on the platform | Each gets it, in its own setting |
| Only one direction uses the platform | Only that direction |
| Loop | Each way round on its own; a one way loop has one direction. The closing stop is the same stop, so one setting |
| A stop passed twice the same way, at platforms marked differently | Only what both forbid, in `line_only` and `LineSvc::only` alike. 0 in the saves read |
| Bus, ferry | Nothing: they never read a platform's mark [R: `build_bus`, `build_ferry`] |
| Line that can't run (broken) | Nothing: it stands nowhere. The builder counts them in the six saves |
| Platform no line uses | The mark is dropped |
| Waypoints | Nothing: nobody boards there |
## When and where
- **Reading**: `read_lfc1` takes `face_only(f)` first, then drops the use bits, then tests `face_saveable`, so a marked platform with no side keeps its mark. Marks go in a new `LoadTable::marks` by stop node, piece and track. The value doesn't depend on which side is which, so turning faces or upgrading old stations during the load can't lose it. Load repairs can cut or join the piece a platform is on and rename it (`TrackRemap::station_ops`, called from `ops.rs` and `remap.rs`): the entry is renamed with it there.
- **Writing it over**: in `rebuild_service_placing` (`world/load.rs`), right after `svc.update_all` and before anything is timed, when the table holds something. It takes the table, writes `line_only` and sets `LineSvc::only` from the same walk, with no second rebuild. `open_save` builds the service only after the last repair to a route, so every line stands where it will. Later than this would be wrong: `retime_with`, in the same function, spaces trains by `LineSvc::only` (`gap_pass.rs`), so trains would sit differently at the first opening and the next.
- **`write_lfc1` stays as it is.** `convert_frame` writes a save again before opening it and would lose marks, but only for saves from before the world frame (October 14). Marks came on November 30, and every network since is made in the world frame [R: `store.rs`], so no save has both.
- **Save level**: one up, `sim/save-levels/T-8689.level` (139 if nothing else lands first), no new bytes. The conversion runs when the table holds something, so it needs no level constant. The level is for `NetworkJoin::add`, which opens only saves below it, and so an older build doesn't open the new save.
- **Undo**: a save holds no undo steps [R: `TrackWorld::opened` starts with none, `saveFile.ts` writes none], and after loading no step can hold a mark.
- **Shared maps and friends' saves** open through `open_save`, and so do pasted pieces and starting networks. A friend on the version before can't open a save from the new one, as after every level.
## What goes
- Rust: `face_use`, `with_face_use`, the use tests in `face_valid`, the swap in `swap_face`, uses in `face_planned`; the platform half of the fold in `rail_line`; states 2 and 3 in `set_platform_edges`, `move_platform`, `add_station_platform` (an edge is there or not); uses in `narrow_platforms`, `station_faces_as`, `legacy_upgrade_data`; the `face & 0x3c` masks in `platpic.rs` (`drawn_face`'s caller) and `stations.rs`. `face_only` moves beside `read_lfc1` as the old format's reader.
- App: `UseMark`, `USE_TIP`, `marked` and the first click that clears a mark (`PlatformPicture.tsx`), `.pp-use`. The map's `use0`, `use1` and arrow shader stay for T-8690; until it lands they are always 0.
- Strings, removed in all languages: `stationInspector.useBoard` "Boarding only", `stationInspector.useAlight` "Disembarking only"; and `useBoard` in the "boardings" entry of `glossary.json` (T-8688 removed `useBoth`). None new.
- Docs: `track-and-service.md` "What an edge is for" and the last clause of the stop setting; `ui-inspectors.md` "Platforms with edges"; `demand-runtime.md` line 241 (`ui-map.md` line 656 changes with T-8690); wiki `waiting-and-changing.md`, the sentences on platform edges and older saves, then `wiki_build.py` for its copy in `wiki/read/`.
- Changelog, one item: "boarding only and disembarking only are set on a line's stop only, and platforms set that way in older saves pass it to their lines".
## The six saves
In `artifacts/trainworld/feedback/discord/bug-reports/`: `1581669589178388552-2` (Sao Paulo, 12 marked sides), `1584176287570731219-1` (Pearl River, 4), `1585459668912832625-1` (Boston, 13), `1586993979713519668-1` (game-day-9, 37). In `.../screenshots/`: `1586298363647758446-1` (6). In `artifacts/trainworld/saves/`: `t7253-sao-paulo-day-925` (6).
**Showing that trips stay the same**, two comparisons (one-off, scratch folder, no game):
- **Every line, stopped and blueprint ones too**: `LineSvc::only`, stop by stop, with the platforms' marks still read and then with the line settings instead. Step 1 has both in one build, so a throwaway Rust test does it. Trips, the shared gaps and the spacing of trains read the setting from there only [R: `span.rs`, `gaps.rs`, `gap_pass.rs`]. `line_stop_only`, what the line panel reads, is meant to change, so it is printed and not compared.
- **Running lines**: `line_span` with master's WASM and the tree's, all periods, and each line's departures, to the bit (empty for a line that isn't running). Then save, open again and compare once more. Print per save: marks read, settings written, lines skipped.
- **One difference is expected**: game-day-9, line 5 at Xinzhuang, where line and platform disagree. Today nobody may board or disembark there. After, the line's own stays: boarding only arriving at its last stop, disembarking only leaving its first. Nobody can use either, so trips should stay the same [R]. Any other difference: stop and report.
- Boston has 4 stations with boarding on one side and disembarking on the other. Trips don't change; their arrows don't come back, since riders may do both on that track.
## Steps (T-8689, about 150 minutes)
1. Reader, table, conversion, level; both comparisons on the six saves while the old fold is still there. 60 minutes.
2. Delete the old code and strings, move the tests. 60 minutes.
3. `agent_cargo.py test --full`, typecheck, script again, one screenshot of a station panel, docs, wiki. 30 minutes.
## Tests
- `service/edge_use_tests.rs` becomes the conversion's tests, each from a save written with the bits: one line; two lines, one with its own setting; one direction only; one way loop; a return-only stop of an Exact line; two sides marked differently; two end platforms (T-8157's case); one of two end platforms with no mark; a stop whose train stands at another node of its station; a stopped line; a platform with a mark and no side; a marked platform whose piece a load repair cuts; trains spaced the same at the first opening and the second; a bus at the same station; an unused platform.
- After opening, no face has a bit outside sides, plan and blueprint, and saving and opening again changes nothing.
- t7120 (`platpic_tests.rs`) goes with its rule. t3977 and uses in the spread, kept and exact tests keep their checks on sides. The builder lists every changed expected result.
- `held-saves.mjs --landing` runs at the landing (save level).
## Done when
No platform holds a setting of its own; the six saves give every line, running or not, the same limits except line 5 at Xinzhuang; they save and open again the same; no reader of the old bits is left but `read_lfc1`.
## T-8690, second landing (about 90 minutes)
**A platform on the map shows arrows when every line and direction stopping at it is boarding only, or every one is disembarking only; otherwise none.** "Lines stopping there" are those the station panel lists beside it.
- One walk over the lines (`platform_marks`, new, beside `station_rows`, which shares its "which platform" part). With no line setting anywhere it ends after one look at each line. Kept as one list, compared after each service update; stations whose mark changed are named through `Touched::note_nodes`, so only their rows are read again. `station_faces` fills bits 2 to 5 from it, on every side the platform has, and the map code stays as it is.
- At a last stop where trains arrive and leave at one platform, arriving disembarking only and leaving boarding only differ, so nothing shows.
- Strings: none. Changelog: "a platform shows arrows when all its lines only board or only disembark there".
- Tests: one line, two alike, two that differ, setting cleared, stop removed, undo. One screenshot; `edit-work.mjs` typical, then big.
- Done when: a stop set through the line shows its arrows at the next redraw, and a second line without the setting takes them away.
- Start it with `--files`: `trainworld/sim/src/track/wasm/platpic.rs`, `.../wasm/stations.rs`, `.../wasm/touched.rs`, `.../wasm/service.rs`, `trainworld/app/src/workers/stateRowsParts.ts`, `trainworld/docs/ui-map.md`, `trainworld/changelog/next.json`.

## Production files
trainworld/sim/save-levels/T-8689.level (new)
trainworld/sim/src/track/world/old_marks.rs (new)
trainworld/sim/src/track/world.rs
trainworld/sim/src/track/world/load.rs
trainworld/sim/src/track/world/ops.rs
trainworld/sim/src/track/world/remap.rs
trainworld/sim/src/track/net.rs
trainworld/sim/src/track/net/append.rs
trainworld/sim/src/track/net/spread.rs
trainworld/sim/src/track/net/spread/upgrade.rs
trainworld/sim/src/track/save/blocks/mid.rs
trainworld/sim/src/track/save.rs
trainworld/sim/src/track/service/build.rs
trainworld/sim/src/track/service.rs
trainworld/sim/src/track/service/edge_use_tests.rs
trainworld/sim/src/track/wasm/saves.rs
trainworld/sim/src/track/wasm/platpic.rs
trainworld/sim/src/track/wasm/platpic_tests.rs
trainworld/sim/src/track/wasm/spread_tests.rs
trainworld/sim/src/track/wasm/links.rs
trainworld/sim/src/track/wasm/stations.rs
trainworld/app/src/ui/inspector/PlatformPicture.tsx
trainworld/app/src/ui/style-inspector.css
trainworld/app/src/i18n/context.json
trainworld/app/src/i18n/glossary.json
trainworld/app/src/i18n/messages/en.json
trainworld/app/src/i18n/messages/ar.json
trainworld/app/src/i18n/messages/ca.json
trainworld/app/src/i18n/messages/de.json
trainworld/app/src/i18n/messages/es.json
trainworld/app/src/i18n/messages/fr.json
trainworld/app/src/i18n/messages/id.json
trainworld/app/src/i18n/messages/it.json
trainworld/app/src/i18n/messages/ja.json
trainworld/app/src/i18n/messages/ko.json
trainworld/app/src/i18n/messages/pl.json
trainworld/app/src/i18n/messages/pt.json
trainworld/app/src/i18n/messages/ru.json
trainworld/app/src/i18n/messages/tr.json
trainworld/app/src/i18n/messages/zh-Hans.json
trainworld/app/src/i18n/messages/zh-TW.json
trainworld/docs/track-and-service.md
trainworld/docs/ui-inspectors.md
trainworld/docs/demand-runtime.md
trainworld/wiki/waiting-and-changing.md
trainworld/wiki/read/waiting-and-changing.md
trainworld/changelog/next.json
