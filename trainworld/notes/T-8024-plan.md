# T-8024 plan: four timing rules at the new train speeds

**Agreed (orchestrator, 12-27), with the check's fixes (T-8024-check.md, simplest, PASS WITH FIXES); these win over the text below:** the new asserts of tests 1 and 2 are approved. Test 1 also asserts that its list of locals leaving 08:00 to 18:00 isn't empty and has waits. The proof builds the WASM first (`agent_cargo.py wasm`), then `node trainworld/checks/edit-work.mjs <tree> --saves typical`, which counts work, bytes and the lines a first edit changes. On loading a settled save nothing may change. If an assert further down in tests 2 or 3 fails at the new speeds, stop and report. Starts after T-8014, T-7653 and T-7266.

**Two more calls while it was built (orchestrator, 12-27), on rule 3's test.** An old save works its end waits out once on load and keeps them; it needn't find the ones an edit found. The weekend part gets a new setup (a fresh world, the express's own weekend first, then the passing tracks), its three asserts unchanged.


Read 12-27 in tree t8014 (f2203ccdd) and its last `--full --next` test log. Nothing was run. Paths without a folder are in `trainworld/sim/src/track/`.
**One of the four is a real, small fault (4). Two are tests that lean on speed (1, 2). One (3) is a known weakness that no save has met.**

## Rule
1. Trains that keep their order and times keep their timetables when a pair is nudged. The day's first and last trains may differ.
2. Moving a train moves the trains timed with it, one step. Only trains those pass may get another timetable.
3. A count line's end wait is worked out once per edit, stored, and read back unchanged on load (Anita, 12-20).
4. Lines that start in one edit share full track by the same percent of what they ask. The same headway asked is the same headway got.

## What is true today
**4. Broken, but not by the order.** The failed assert is the first one, inside a single build: the line that skips a stop got 480 s and the
four-stop line 485 s. The comparison of the two orders comes later and was never reached. By reading, order does not matter: the settle steps
all lines at once from the same state, and `Capacity::fill` treats them alike.
- Cause: the shares follow each line's step in the settle (`settle_counts`), not the headway it is set to. A headway line may run up to 0.5% slow
  to save a train (`AUTO_SLACK`). A line in that window steps toward 14.93 to 15 trains an hour, the other toward exactly 15.
- The end station turns one train per 240 s, 15 an hour, so an even split is exactly 480 s each, on a step of the 5 s rounding. A 0.25%
  difference gives about 479 and 481 s, and the boxes round up to 480 and 485.
- A player sees two lines built together at 4 min come out at 8:00 and 8:05. They then drift through each other about every 13 hours. It can
  happen at today's speeds too, on any line whose round trip falls in that window.
- Sure: 95% that the order is not the cause of this failure (the log), about 80% of the half-percent window. Step 1 settles both.

**1. Test only.** Before the nudge the last local of the day has no express behind it, so one timetable has no waits. Moved 60 s, the last local
has one express behind it and that timetable is gone. The other three are the same to the second. The test already allows one extra timetable at
the edge of the day, but not one fewer. Sure: 90%.

**2. Test only.** It fails at 20/10 min; 30/10 passed and 30/30 was not reached. At the new speeds a local takes 69 min with its waits and an
express about 40, so an express passes two locals 20 min apart. At today's speeds the gap is about 18 min, so it passes one. The moved local
takes the expresses timed with it along by 277 s (T-4548), and they pass a neighbor local at another station. Three locals differ: the moved
one and two neighbors (one 390 s shorter, one 602 s longer). That is the "one step" rule working. Sure: 85%.

**3. Weak rule, no player reached.** `count_end_wait_k` sizes the wait from the round trip and rate that the last stored wait made, so searching
twice can give [1,1], then [0,0], then [1,1]. notes/T-7192-design.md saw this same pair and period do it. The test nudges until the morning row
needs a wait. Each nudge searches the evening row again and flips it. The old save starts with no wait stored and searches once.
- A player would see a nudge of the morning change the evening's trains by up to 2 in 11. But 150 of 150 count lines at passing stations in 8
  games share a junction, and those never get this wait (notes/T-7653.md section 3).
- Sure: 85%, since it fits both the numbers and the design note. Step 1 settles it.

**Neither neighbor task settles any of these.** T-7653 changes how headway lines' waits are counted; count lines still start from the stored one.
Its 255 timetables can change which phase needs a wait in 3. T-7266 changes where spare time stands and touches neither the shares nor the search.

## Change
Start after T-8014, T-7653 and T-7266 have landed.
1. **One look first**, under `--next` with the four guards off and temporary prints, no fix yet. For 4: both orders' results, and each line's
   round trip, trains and asked headway. Expect both orders alike, and the 485 line's round trip between N x 240 and N x 241.2 s. For 3: the stored
   waits after `set_passing` and after each nudge. Expect the evening row to flip. If 4 differs by order, or neither line is in the window, stop and report.
2. **Fix 4 in `fill`.** `fill_rates` also passes what each line asks: 3600 / headway for a headway line whose wanted rate is within `AUTO_SLACK` of
   it, else the wanted rate. In the stage that hands out room, lines grow in proportion to what they ask, and each stops at what it wants. `grow` takes,
   per line, the scale at which it has all it wants (1 for every line outside the window, so those results stay the same to the bit).
3. **Test 1**: compare trains, not the list of timetables. Every local leaving 08:00 to 18:00 has, 60 s later, the same waits (within 1 s).
   This replaces the count and "still exists" asserts, and is stricter on the trains that matter.
4. **Test 2**: the locals allowed to change are the moved one and those with a partner (`Service::partners`, before or after) among the
   expresses the move took along. All others stay the same to the bit. The next-departure and reload asserts stay.
5. **Test 3**: lay it so the edit searches once, as the load does: nudge the express before the passing tracks are laid (no wait can be stored
   yet; a nudged row keeps its times), then lay them. Try the 24 phases on fresh worlds and stop at the first with a wait. Asserts unchanged.
   No code fix: it would add a settle to edits for a case no save has. Whoever lets count lines at junctions have this wait must first make the search
   start from no stored wait (clear it, settle, then search, in `retime_with`). Put that in the end-wait paragraph of the doc.
6. Take off the four `live_rules_for_test()` guards marked T-8024. In the doc's "Lines that start in one edit", add that a headway line asks for its headway.
   One changelog item: lines built together with the same headway get the same one on full track.

## Traps
- Don't pass 3600 / headway as the wanted rate itself. A line alone would step past its trains and never settle. Cutting it back after `fill`
  leaves track up to 0.5% under full, so the lines short there keep stepping to the 80-round cap.
- Don't widen or drop the 5 s rounding, and don't loosen the 475 to 490 assert.
- The probe call of `fill_rates` keeps today's shares. Slots that mix rows and count lines ask what they want.
- Lines already running keep their place: only the room past `base` changes hands differently. Weekends use the same call, with their own headways swapped in.
- Asserts later in tests 2 and 3 have never run at the new speeds. If one fails, report it with its numbers; don't change it.

## Proof
- The four tests pass twice, plain and with `--next`, with no guard.
- One added case in `fill_cut_rate_cast_to_f32_does_not_overshoot_capacity`: two lines asking the same, one wanting 0.4% less, get equal rates.
- `agent_cargo.py test --full` once plain and once with `--next`: no new failures against master.
- `edit-work.mjs --saves typical` once: rounds and lines settled no higher than master. No timed run, no game check.

## Production files
trainworld/sim/src/track/capacity/fill.rs
trainworld/sim/src/track/world/settle.rs
trainworld/docs/track-and-service.md
trainworld/changelog/next.json

## Test files
nudge/tests.rs, timing/tests.rs, wasm/t1071_tests.rs, capacity/tests.rs. The other callers of `fill` (tests.rs, wasm/tram_tests.rs) follow if its arguments change.

## Size
About 75 minutes, Opus: the shares feed every settle on full track, and step 1 may overturn the cause. Tests 1 to 3 alone would be 30 minutes for Sonnet.
