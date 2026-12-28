# T-8132 plan

**From the check (12-28, notes/T-8132-check.md, PASS WITH FIXES); these count over the text below:**
- **Landing 1: the search tests the diagonal that will be laid.** `lay_turn` and `lay_on_part` choose [lo, hi] or [hi, lo] only after `spot_on_piece` returns. In a bend one diagonal can be legal and the other not, so the wrong one would refuse a place that is legal on master, or accept one that fails. The callers know the direction already (`facing`, `path_dir`): it goes into `spot_on_piece`, `spot_at_step`, `spot_on_side` and `spot_on_any_way`, and the choice is made in one place, before the search. A test row has a bend where only one diagonal fits.
- **Landing 1: no new test function.** R80 names five tests already (the cap): extend `t7404_a_turn_past_the_platform_costs_what_it_was_quoted`.
- **Landing 1: cost.** The radius check comes last in `valid_in`, reads the host's existing `edge_pieces`, and is skipped where the host is straight there.
- **Landing 1, the two unexplained lines:** two leads. `add_edge` in realshared.py drops vertices turning more than 45 degrees off a lead, and realsave's smoothing shortens a sharp corner (about 11 m at 60 degrees; San Francisco's L has 13.7 m to spare). The probe decides.
- **Landing 2 (T-8135): no bend threshold.** Section 3's points 2 and 3 go: a single corner's angle misses curves of several corners (Munich's two of 39 and 40 degrees) and catches ones the smoothing makes harmless. First lift the half-platform limit only, on top of landing 1, and build the 11 cities. Lines still left out are listed with their check's name before anything more is added.
- **Landing 2: long moves are looked at.** An end moved more than 100 m can stand in water or on another station, which the pipeline doesn't check: read `print_moved_ends` and the city's corridors picture for each (Higashi-Maizuru, San Jose, Manchester Piccadilly).

**From the track lead (12-28 07:54), who agrees with the rule; these count over the text below:**
- **Built on T-8116**, which changes other functions in `net/xo_room.rs` and `wasm/crossovers.rs`: start once it is on master. Its "No room to fit a crossover" asks the same search, so a Terminal before a sharp bend then gives the right reason.
- **A Terminal's second crossover** can go beside the first: `turn_has_spot` finds that place with `parallel_host_slot_free`, not `spot_on_piece`. Say in the report whether, in a bend, the second can be too tight while the first is fine (it would count as room and then fail to lay). Report it like `spot_between`; no second fix unless one of the counted lines needs it.
- `lay_on_part` uses `spot_on_piece` too, so crossovers partway along a line get the check: right as it is.

**Two landings, so two tasks.** Landing 1 changes the sim (where a crossover may go). Landing 2 changes the pipeline (how far a line end runs on). Landing 2 is measured on landing 1, so it goes second.

**Read this first**
- **What I did:** read master, the finder's notes, the build logs and the saved first-pass corridor files. I ran read-only scripts over those files. I built nothing and laid no crossover.
- **Two lines are not explained:** San Francisco's L and one of Milan's two 3s. By length they have room, and the log still says there is none. Landing 1 starts by finding out why, with a stop rule.
- **Difference from the ask:** three line ends run 170 to 272 m past their real stop, because the map data has the same place there twice. Today they run on 100 m. Joining the two places is under "Not asked for".
- **Goals:** none becomes less true, and there is no new refusal. Track goal 3 ("turn back only where that track lets them") still holds.

## Why each line is left out

"Free" is the track from the stop to the next junction, or to the next station's platform, as built today (after the run-on). "Needed" is the shortest that fits:
- **To a junction:** platform + 26.1 m for train and light rail, platform + 21.5 m for tram.
- **To a station:** the same, plus that station's platform reach, less 3.5 m. Lengths in those rows are stop to stop.

Lengths are along the model's line, before realsave smooths it.

| City | Line | Stop (platform m) | Run on today | Free | Needed | Cause |
|---|---|---|---|---|---|---|
| Osaka | Kinosaki, L | Higashi-Maizuru (200) | 100, capped | 157.6 to a nameless station | 322.6 | short; same place twice |
| San Francisco | Capitol Corridor, ACE | San Jose/Diridon (200) | 100, capped | 259.5 to "San Jose Diridon" | 322.6 | short; same place, two spellings |
| Manchester | Glossop | nameless (200) | 100, capped | 189.1 to Manchester Piccadilly | 322.6 | short; same place twice |
| Hong Kong | Tramways 22 | Western Market Terminus (40) | 20, capped | 58.5 | 61.5 | short |
| San Francisco | PM, PM | Taylor & Bay (40) | 20, capped | 57.3 | 61.5 | short |
| Amsterdam | 4 | Drentepark (40) | 20, capped | 62.3 to Station RAI | 78 | short |
| Boston | Green-E | Heath Street (60) | 30, capped | 78.0 to Back of the Hill | 112.6 | short |
| Dalian | 202 | Xinggong Street (40) | 20, capped | 74.6 to "Xinggongjie" | 78 | short; probably same place, two spellings |
| Milan | 3 (index 17) | Gratosoglio #434 (40) | 20, capped | 57.2 | 61.5 | short, plus a 63° bend |
| Milan | 14 (index 12) | P.le Cimitero Maggiore #294 (40) | 20, capped | 64.0 | 61.5 | 81° bend at 50 m |
| Milan | 14 (index 11) | P.le Cimitero Maggiore #1048 (40) | 0 | 95.8 to a station | 78 | 102° bend at 51 m |
| Moscow | 43 | 2-y Polevoy pereulok (40) | 20, capped | 84.2 (T-8128 says 62.0) | 61.5 | 109° bend at 69 m; end inferred |
| Munich | E7, E7 | MVG Museum (40) | 0 | 559.5 | 61.5 | 39° and 40° bends at 80 and 90 m; end inferred, the only one both lines share |
| Vienna | 37 | Döblinger Bad (40) | 0 | 483.4 | 78 | 60° bend at 44 m; end inferred |
| San Francisco | L | SF Zoo (60) | 0 | 126.3 to a station | 112.6 | **not explained**; 60° bend at 51 m, 27° at 65 m |
| Milan | 3 (index 18) | Gratosoglio #1049 (40) | 0 | 164.0 | 61.5 | **not explained**; 95° bend at 48 m, 109° at 86 m |
| Manchester | Crewe, Buxton | Manchester Piccadilly | not kept | not kept | - | ran in the first build; refused only in the second, after Glossop was dropped |

That is 22 lines. The finder counted SF L and Milan 3 (index 18) as the half-platform cap, but neither end was moved.

**Evidence for the bends.** Moscow, Munich, Vienna and Milan 14 (index 11) log `Geom RadiusTooSmall(1)` or `(2)`. `crossover_s_along` (`crossovers.rs`) draws a crossover with four corners, and 1 and 2 are its two curves. So I read the fault as the crossover's own. That also fits the refused piece numbers (945, 193, 614, 207) not being on those lines' paths in the corridor files.

**A third cause:** one place mapped as two stations (Osaka, San Jose, Manchester, probably Dalian). It makes the shortage larger, and the length rule below still covers it.

## 1. The rule

**Every line end has one clear stretch where a crossover fits, and the game takes the nearest place where the crossover it would draw is legal.**

**What a player would do, and why the builder doesn't:**
- **One platform:** allowed today (E30, test `t7000_a_terminal_missing_a_leg_turns_on_one_platform`). It still needs one crossover, and these ends have none.
  - A turn holds the platform 4 min for a train and 3 min for a tram (`TURN_S`, `TRAM_TURN_S`, `MARGIN_S`). That is 15 trains or 20 trams an hour on one platform, twice that on two.
  - The busiest of these ends needs 10.8 an hour (Higashi-Maizuru, two lines), so one platform is enough.
- **A crossover further along:** the game already looks up to 450 m (R80). It stops at the next station's platform. It also gives up when the nearest place makes an illegal crossover (`lay_turn` returns false), though a shorter one before the bend, or one after it, may fit.
- **A loop:** the builder lays none. That would be new work.

**Why nothing simpler works:**
- Lifting the half-platform cap alone leaves the bend lines.
- The sim change alone leaves the short ends.
- Pipeline only: it would need about 65 m of straight, because the game tries a crossover of up to about 58 m first. That moves ends that already have room.

**Track rules:** 0 rows added, 0 removed. R80 already says "nearest fitting spot", and R108 already forbids too tight track.

## 2. Landing 1: the spot search skips places where the crossover would be too tight

1. **First, settle the two unexplained lines.** In a one-off Rust test kept in scratch (as T-8102's `probe.rs`), lay SF L and Milan 3 (index 18) from their saved corridor files. Print which check refuses each place.
   **Stop rule:** if it isn't the bend, finish this landing for the others and report the check's name. Don't add a second fix.
2. **`net/xo_room.rs#spot_on_piece`:** its acceptance test (`valid_in`) also requires that the crossover's own shape keeps the kind's least radius. The search already slides along and shortens, so it then finds the place before or after the bend.
3. **`wasm/crossovers.rs#crossover_s_along`** moves to `Network`, so the search and `plan_crossover` use one shape. It reads only the network today.
4. The radius check is the one `check_edge` uses, not a second copy.

**Known remainder:** `spot_between` (a crossover between two separate single tracks) has its own test. None of these lines is shown to need it, so report it and leave it.

## 3. Landing 2: a line end runs on by all that is missing

1. **`realshared.py#track_model`, the "line ends short of room to turn" loop:** the half-platform limit goes.
2. **Same loop, what counts as free:** the longest stretch between the platform and the next node without a sharp bend. If that is under `TURN_CLEAR`, the end runs on until the first stretch has it.
3. **A sharp bend** is a corner too sharp for the shortest crossover: twice the angle whose tangent is half that crossover's length over the least radius. That gives about 43° for train track and 53° for tram track. It comes from the game's own figures, so it is not a new setting.
4. **Text:** the module's docstring, and `docs/architecture.md` "Real networks", which says "half a platform at most".

## 4. Readers (grep on master)

| Changed | Read at | Owner after |
|---|---|---|
| `spot_on_piece` | `net/xo_room.rs:995` (`spot_at_step`); `wasm/turns.rs:548`; tests `wasm/tests/answer_tests.rs:562-599` | `spot_on_piece` |
| `crossover_s_along` | `wasm/crossovers.rs:183`; `wasm/manual_crossover.rs:396` | `Network` |
| `TURN_CLEAR` | `realshared.py:42, 418, 475` | `realshared.py` |
| `moved_ends` | `realshared.py:457-481, 635`; `realcorridors.py:1180, 1192-1200`; `test_real_tram.py:95` | `track_model` |
| `platform_reach` (unchanged) | `reallevels.py:34, 183`; `realshared.py:417, 474, 475` | `realshared.py` |
| `realnet_ends.json` | `realnet.py` `line_ends`, `end_lines`, `cmd_net` | `realnet.py` |

The builder also lists every place that makes a `Laid` without `checked`. There a too tight crossover could have been laid until now, so its place may change.

## Deletes

- Landing 1: the `TrackApi` copy of `crossover_s_along`.
- Landing 2: the half-platform limit, and its sentence in both texts.
- Landing 2: the rows of `realnet_ends.json` for Osaka (2) and Fukuoka (2) whose lines now run without them. The file says a row stays only while its line stops without it. New York, Toronto and Madrid rows are a follow-up.
- The drop-and-build-again loop in `realauto.py#build_one` stays: it also covers lines left out for other reasons.

## What the player will see

In Osaka, Hong Kong, Moscow and the trial cities, all 22 lines should run, once the two unexplained ones are settled. Some lines end a little further out than their real stop: mostly 30 to 70 m for trams, and up to 170 to 272 m at Higashi-Maizuru, San Jose and Manchester Piccadilly. In the player's own game, a line that ends just before a sharp bend can get its crossover before or after the bend, where it could be refused before. Nothing ships with either landing.

## Cities that already build with every line

- **Landing 2, counted on the saved files of 45 cities** (Chicago and Sydney have older files and are not counted): 80 of 2,087 dead ends move further than today, in 23 cities. 22 cities don't change at all.
- **Most moved ends:** Osaka 15; Milan and Vienna 6 each; San Francisco 5; Fukuoka, Hong Kong, Saint Petersburg, Amsterdam, Barcelona and Manchester 4 each.
- **Landing 1:** a place that was legal is still taken first. Only places that would have made a fault are skipped.

**Builds to run** (last build's seconds, all steps):
- **The 11 cities with lines left out:** Osaka 507, Moscow 243, Vienna 195, Milan 188, Munich 154, San Francisco 69, Amsterdam 63, Manchester 59, Hong Kong 53, Boston 43, Dalian 25. That is 27 min one at a time, about 14 at two at a time. They built two or three times over then, so one pass should take less.
- **Five complete ones:** Fukuoka 57, Brussels 53, Bucharest 39, Barcelona 32, Lisbon 16. About 3 min.
- **Pass:** each city's log has no "not running" line, and its count of running lines is at least that of the same city's first pass on master.
- **Who runs them:** the orchestrator. `worker_allowlist.py` refuses `realauto.py build` to workers; I checked. Use a fresh output folder holding copies of the `osm_<id>.json` files.
- **What the builder can check alone:** the unit tests, and `track_model` over the saved files, listing every end that moves and by how much against master.

## 6. Edit time

No whole-world scan and no skipped cache. The new check fits one four-corner shape, and only for a place that passed every other test. The search tries more places only where the first one is too tight. The builder runs `edit-work.mjs` once on the typical save and once on the big one, against master.

## 7. Derived state

None.

## Production files

Landing 1:
- `trainworld/sim/src/track/net/xo_room.rs#spot_on_piece#crossover_s_along` (`crossover_s_along` new here, moved)
- `trainworld/sim/src/track/wasm/crossovers.rs#crossover_s_along#plan_crossover#lay_along`
- `trainworld/sim/src/track/wasm/manual_crossover.rs` (the function around its one call)

Landing 2 is its own task (TASKS.md): realshared.py `track_model` and docstring, realnet_ends.json, docs/architecture.md, all as section 3 says.

## 9. Tests and done

**Landing 1**, in `wasm/turns_tests.rs`, beside `t7404_a_turn_past_the_platform_costs_what_it_was_quoted`, named in R80's row. Copy a tram terminus from `docs/test-scenes.md`; if it doesn't reproduce in 2 runs, stop and report the shape needed.
- A line ending a short way before a sharp legal bend gets a crossover, and it runs. The same test fails on master.
- With the bend far away, the crossover is where master puts it.

Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`.

**Landing 2**, extending `test_a_line_end_has_room_to_turn` in `pipeline/test_real_tram.py`.
- An end short by more than half its platform runs on by all of it.
- An end with a sharp bend right after the platform and a junction soon after runs on.
- An end with a sharp bend and long track after it stays.

Done: `venv/Scripts/python.exe -m unittest trainworld.pipeline.test_real_tram` (allowed for workers), then the builds above.

## 10. Estimate

- **Landing 1:** about 80 min, Gemini Neon.
- **Landing 2:** about 40 min for the builder, plus about 17 min of city builds.
- **Basis:** T-8120 took 18 min and T-8094 54. T-8102, with sim probes and city builds, took 214, which is why this is split.

## Not asked for

- Should one place mapped as two stations become one? It would put the ends in Osaka, San Jose and Manchester nearer their real stops. The doubled stop points I could measure are about 5 to 25 m apart (Dalian, Manchester, San Jose), while real neighbours are 96 m (Amsterdam) and 134 m (Boston). It changes stations in every city, so it needs its own task.

### Critical Files for Implementation
- C:/Users/anita/projects/maps/trainworld/sim/src/track/net/xo_room.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs
- C:/Users/anita/projects/maps/trainworld/pipeline/realshared.py
- C:/Users/anita/projects/maps/trainworld/pipeline/test_real_tram.py

VERDICT: simplest
