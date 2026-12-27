# T-7869: why a stop's other platform is offered as passed

12-27, tree t7869 at b9221fe27, which has T-7960, T-7973 part A and T-7977. `passed_stations` is the same on master 5b5ee1218 and aac3fdada.

**When (proved).** One stop, two platforms: the list has E, the way out stops at E and the way back at W beside it (`RunStop { serves: E, node: W }`). `passed_stations` leaves out a gap's two stops and the platforms *that way* uses at them, never the platform the *other* way uses. The train going the other way runs past W in the next gap, on the track without W's platform, and W is offered. It isn't in `d.stops`, so nothing compares it with the stop it belongs to. Adding W turns it into a stop of its own (`stand_in_to_stop`): two one-way stops, as the player says.

**On a save, in the game (proved).** Player's Boston save, day 1287 (`artifacts/trainworld/feedback/discord/bug-reports/1585459668912832625-1-...`), line 141 Green Line: "1 station passed", hover "Add Exchange Place", right after the stop Exchange Place (out at 6692, back at 6691). Add gives Exchange Place twice, one way each. Also lines 138, 191, 193. Coolidge Corner itself is one two-way station (640) in this save, so the player's own line is not here; the shape is the same. The pictures are not on this computer.
**How common (read of the lists, 20 files, 19 different saves).** 45 offers of a stop's other platform. In 33 the passing train can't stop there, the fault: 29 in Saint Petersburg day 5592, 4 in Boston. In the other 12 it could (6 on exact lines, 6 on Melbourne's line 8), a real second pass.

**Who can get it today.** Since T-7764 (12-25) a click adds one platform only, so new lines get it from the track button in the stop list (`set_stop_pick`). Older lines keep it on load.

**Line 12, world sandbox day 73, is a different case and right as it is** (read from its lists). It runs the same stretch twice. The way back passes Calle Calcografia going the way its platform serves, without stopping: a real second pass (T-2920). `T-7863.md` calls it this complaint; it isn't. The first plan's rule would have hidden it.

**Two one-way stops both in the list** are neighbors and never offered (the Neon run). A listed one-way stop is offered only where the path passes it again.

**Rule.** *A station the line already stops at is offered only where the train passing it could stop there.* `path_stands` (`runs.rs`) already answers that. "Never offer a station already a stop" would break T-2920.
The first plan's `tapped_stop` doesn't find W: it looks only inside one station, and W is a linked one. Tried, the new test still failed.

**Other copies.** `stopped_at` / `pass_slots` (`lines.rs`) check the platform themselves and are right; `tiers_in` asks them. The app has no copy: panel, G and group diagrams read the list.

**Smallest scene (proved, both running sides, both platforms).** `scenes::double_line()`, one-way E (900) and W (1050) linked and built, line [west, E, east], then `set_stop_pick(l, E, PI, W)`.

**Second fault, same function (read).** The list is not in path order: stations found on the way back come last. `addPassedStops` (`lineActions.ts`) walks the gaps in order and drops them, so G can skip a station. Seen on Boston line 108: 14 offered, 13 added; harmless there, the one left out is the other platform of one added.

**After the fix, same saves:** 3,825 offers become 3,789, none added. Gone: the 33, and 3 on Saint Petersburg's line 61, one-way stops passed on the track without their platform. Line 12 keeps its offers. 15 of 374 lists change order, all inside a gap; Line 12's now has Calle Calcografia between Estrella and Calle Reyes Magos, as its stops do. Where the two ways share no station in a gap, the way back's come first. Lists and scripts: `artifacts/trainworld/scratch/t7869/` (`before.json`, `after2.json`, `diff.mjs`, `order.mjs`).

**T-7993, T-8011:** neither removes it. A stop with a second platform stays (`T-7993-places-audit.md`, "Stand-ins"), and `passed_stations` is in neither. Don't wait; T-7993 changes other functions of `lines.rs`.
