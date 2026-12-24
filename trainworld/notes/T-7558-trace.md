# T-7558: where the nine lines leave the short way back (traced 2026-12-24)

Diagnosis only: no product code, save or task file was changed. Build: master's WASM, sha256 5dbbb9ca1ce6, built 12-24 11:47
right after 1a2438dd6 (T-7554's first landing), so it is current. Scripts and answers:
`artifacts/trainworld/scratch/t7558b/` (`serve.mjs` loads a save once and answers `q/<id>/*.js`; `lib.mjs` holds the reads).
Marks: **run** = seen in the build. **read** = from the code only. **worked out** = the code's constants and measured lengths.

## 1. The nine on today's master (run)

Km out/back, whole pieces of track, so a turn partway along a piece reads a little long. The 0.4 column is from T-7558-plan.md.

| Line | 0.4 | Now | Detour still there | Cause |
|---|---|---|---|---|
| C19 L19 | 21.5/none | 21.5/85.9 | yes | A |
| C19 L42 | 21.3/none | 21.4/52.6 | yes | A |
| S29 L29 | 256.7/none | 260.3/646.6 | yes | A too (was "unknown") |
| S35 L62 | 14.8/13.0 | 22.3/13.2 | yes | C |
| S13 L2 | 3.0/3.5 | 5.4/8.1 | yes | D |
| S18 L3 | 1.1/1.1 | 1.5/3.0 | yes | D |
| C22 L55 | 0.6/none | 0.7/1.2 | yes, small | E |
| azqns4mi L15 | 15.8/none | 15.8/18.0 | yes, small | E |
| 7f9muenw L20 | 10.2/none | 10.4/11.7 | yes, small | E |

T-7554's first landing changed none of them.

## 2. Cause A: the way back can't get from a double onto a single, or the other way

**The plan's likely reason is wrong (run).** The stops where these trains reverse (504 Goromaru, 1254 Umetsubo) are only where
the detour happens to turn. The way back is lost at a plain three-way junction that is no stop: a two-way single joined to
only the track of the double that the way out uses. That is the shape T-7401 made the "join crossover" for (`build_joins`,
`net/propose.rs`). It is not offered here because there isn't room by its own count (`Network::join_room`,
`net/xo_room.rs`): `build_joins` skips a place where `room < xo_least` (propose.rs:199).

| Line | Junction | Room counted | Shortest crossover | What cuts the room |
|---|---|---|---|---|
| C19 L19 | n509, 35.34291 136.79157, by Inuyama | 18.4 m | 19.6 m | the piece is 23.4 m long and room stops at its end less 5 m (xo_room.rs:253). The double itself runs on through plain joints |
| C19 L42 | n1257, 35.06595 137.00930, 84 m past Umetsubo | 19.1 m | 19.6 m | the platform starts 24.1 m away, less 5 m clearance (`Fit::Normal`, xo_room.rs:268) |
| S29 L29 | n1152, 50.01661 21.40949, by Debica Wschodnia | 15.0 m | 28.0 m (high speed track) | the platform starts 20.0 m away, less 5 m |
| C15 L70 (not one of the nine; 4.2 out, 6.2 back) | n11694 | 16.6 m | 19.6 m | the platform starts 21.6 m away, less 5 m |

**These lines are searched with such crossovers allowed (read).** `propose_cands` (wasm/turns.rs) offers a join crossover only until
a line closes; past that only a load's last try goes on (`more` in `lay_input`). C19 L19 L42 and S29 L29 are three of the lines
that run only through that last try (old-saves-0.5.md, cause 4), and T-7530's own search with crossovers anywhere found nothing
shorter for the two C19 lines. So the room count is what stops them. A line the first repair already closes never gets
that search: more room wouldn't help it. T-7406 is the same limit for lines drawn today.

The room and shortest lengths are worked out, not printed from the sim. What was run, by drawing the crossover in memory with
the player's own tool, building it and setting the same stops again:

- **C19 L19:** a crossover from n509 over the joints onto the other track (76 m) is allowed. Way back 85.9 to 21.5 km, round
  trip 7,951 to 4,006 s. On the 23 m piece alone it is refused (NoRoomForCrossover), as the rule says.
- **C19 L42:** refused beside the 120 m platform (CrossoverOnPlatform). With the platform cut to 100 m, a 21 m crossover is
  allowed: way back 52.6 to 21.4 km, round trip 5,806 to 3,974 s.
- **S29 L29:** refused beside the 200 m platform and at 180 m. At 160 m a 30 m crossover is allowed: way back 646.6 to 260.3 km,
  round trip 33,025 to 20,826 s. The three crossovers T-7526's search found are laid already and don't touch this place.
- **C15 L70:** 22 to 58 m all refused (CrossoverOnPlatform). Not tried with a shorter platform.

### The other detours
- **C06 L428** (31.2 out, 69.7 back) and **ejzetvbe L35** (81.4 out, 700.1 back) have no such junction on their way out, so they
  are something else. Not traced further.
- Such junctions are common and mostly harmless: in C06 eight other lines pass one, with a way back within 2 km of the way out.
- C01 (L284 L306 L365) was not read: the save was still loading after 11 minutes on a full machine, so I stopped it.

## 3. The others

**C, S35 L62 (run).** The out trains run to the far end (3486), turn, come back north to stop 3828 (Kryukov canal), reverse
there and run south again: about 7.5 km extra. The track is an ordinary double, one track each way. 3828 has a platform on the
northbound track only, yet both runs are told to stop there. The line's other one-platform stops are each in one run.
- So the plan's condition fails: `keep_leg_stops` asks for one-way track (`leg_stop`), which this isn't.
- It isn't only the load. Taking 3828 off gives 15.1 out, 13.2 back; putting it back with the one-way click gives 16.3 out,
  14.4 back, again in both runs. Setting the same stops again keeps the long route.
- Read: `autofill_in` (`runs.rs`) gives a middle stop to both runs when its place on the path decides nothing (the last
  `else` of `choice`). Which of its conditions fails for 3828 was not found; that needs a probe build.
- 3359, the other stop the plan names, is served on the way back only now. It costs nothing.

**D, S13 L2 and S18 L3 (run).** The save itself stores stop 101 first and stop 122 last (read from the file's bytes). So our load
does not move them. But 0.4 did: its load sorted one-way stops to where the track passes them (`legs::straighten_legs`,
v0.4.7.4 `wasm.rs`), so in 0.4.7.4 the player saw 101 fourth and 122 fourth. T-5684 (640b4bda0) took that re-sort out on purpose:
only Sort stops reorders. In 0.5 an end is served both ways (R49, `share_ends`), so the trains go round again for it.
- With 0.4's order set by hand: S13 L2 3.1 out, 3.6 back; S18 L3 1.1 out, 1.1 back. Both detours are gone.
- The plan's "if the save has it there already, it is the player's list, close" misses that 0.4 showed another order.

**E, C22 L55, azqns4mi L15, 7f9muenw L20 (run).** Each turns on the first long piece past the end stop, as the plan guessed (R80).
Nothing to fix.

## 4. HWTra's Luxembourg lines

"Single track on a branch" fits cause A: a branch single joined to one track of a double, with a platform or a short piece of
track right after the junction. HWTra's Paris case was the same shape with enough room, and T-7401 fixed it. Likely, not
proven: we don't have the save, and C06 L428 and ejzetvbe L35 show there are long detours of another kind. The change below
would help such a line only if it reached the load's last try.

## 5. The simplest change

Extend the join crossover's room (T-7401; its tests are listed at R63, and D1 says when crossovers are laid). No new routing rule.

1. **Tight clearance when the normal one doesn't fit:** 1.5 m to the platform in place of 5 m, as other automatic crossovers
   already try (`Fit::ORDER`, wasm/turns.rs:473). Room becomes 22.6 m at n1257 and 20.1 m at n11694: C19 L42 and C15 L70. Worked out,
   not run: the player's tool always asks for 5 m.
   Touches `join_room`, `build_joins`, `lay_join`. About 20 to 40 lines and a test.
2. **Room along the double through plain joints:** C19 L19. `ManualCrossoverReq` takes a chain of pieces already, but
   `Candidate` holds one piece, so the search, `lay_join` and the "removed crossover" memory (R63) are touched. About 80 to
   150 lines. Letting the crossover end on the next joint is a smaller version (23.4 m is enough here), not tried.

Neither helps S29 L29: 20 m is free and high speed track needs 28 m. The player can shorten that platform to 160 m, or join
the branch to the other track.

**What it could make worse.** `build_joins` runs for drawn lines without a route too, so step 1 also puts crossovers closer to
platforms there, unless it is kept to the load's last try. (Drawn lines that run already aren't offered one: T-7406.) On a load, more crossovers can be laid, and neighbours' trips move: with L19's built,
C19 L14, L34 and L46 each went up by one full gap between trains (2,725 s) and L45 went down by 900 s, though none of the four
uses that single. Trips on these lines round up to whole gaps.
**How to count it:** `old-save-survey.mjs` before and after on the 157 saves: lines stopped (must be none), lines whose length
or trip changes, crossovers per save; then `held-saves.mjs --landing`.

**Anita's rule** ("add one when the line needs it to run; not when it only saves a little time"). These lines do run, so by
the letter none needs one. By its reason, 2.5 to 4 times the way back (1.4 to 2 times the round trip's time) is not "a little
time". Two numbers exist already: the load's last try lays a crossover that saves 5% (D1), and a player's own edit is
offered one, never given it, at 1.5 times the length or 2 minutes (`wasm/detour.rs`). On that reading the load is already
allowed to lay these three and only the room count stops it. It is her call.

**Leave alone:** S29 L29 (the card names it), E, C06 L428, ejzetvbe L35. D is a separate small choice: sort those stops on load
as 0.4 did, or let the player press Sort stops. C needs one probe build before anyone picks a fix.

## 6. Where sources disagree

- T-7530 and the plan say the trains reverse "where single meets double" at 504 and 1254. Those are stops; the junctions are
  n509 and n1257.
- The plan files S29 L29 as unknown; it is cause A.
- The brief names `tools/realnet.py`; it is `trainworld/pipeline/realnet.py`. It wasn't needed.
- The plan gives ejzetvbe L35 as 75.2 out, 684 back; whole pieces read 81.4 and 700.1.
