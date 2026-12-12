# T-6283 diagnosis: why step 1 did not reproduce (12-12, read-only)

Sources: the Astra worker's tree `.tw-trees/t6283` (route_tests.rs diff, notes/T-6283.md), notes/T-6283-plan.md and
-check.md, docs/track-rules.md (Words, R22, R50, E9, E23, R71), sim/src/track/net.rs, net/paths.rs, wasm/lines.rs,
and the bug-reports channel read with `tools/ops/discord_reader.py --full --hours 30 --channels bug-reports` (no --save).

## 1. The premise and the fixture

Premise: every stop edit runs `autofill_in`, which re-decides the run of each interior station on one-way track, so a
click moves an earlier loop stop to the other run and reorders the line (plan "S1").

The worker's fixture is a different shape from the reports. It is `teardrop` with `loop_tracks: 1` and the whole loop set
one way round: one track, one direction, the loop at the line's end. There is exactly one way round and no station the
other run could reach, so `autofill_in` has nothing to re-decide; the trace shows every interior stop holding its run
(only the old end changed, as R22 says it must). The test could not fail S1 on this shape, so S1 is neither shown nor
ruled out.

The reports describe a loop with a choice in it:
- Noyaxae 1581238422339723305: "Lines that run through city loops yet terminate at a single station"; fine with 1 loop
  station, wrong with 2+, with all 5 the line runs about 100 km past its terminus; exact mode adds Balmoral a second
  time. Happens on live 0.4.7 and the beta.
- Noyaxae 1581295324612403251: "one-way (or island?) stations", and misses the one-way vs "northbound/southbound"
  indicator: directional tracks, so most likely a double loop whose two tracks run opposite ways, with island platforms
  between them. Each loop station can then be served going either way round, which is where a re-split can happen.
- weik 1581297024035328060 / 1581301243505156271: an intercity line; the "N stations passed" add says no track connects them.
The plan's own fallback (`loop_tracks: 2`, one-way stations on the outer track) was never run, because the lap
assertion failed first.

## 2. The lap assertions are wrong

docs/track-rules.md Words: a lap is "one trip around a ring, run 0 or run 1"; R22: an open line's end is one stop shared
by both runs; E9: a one-way loop runs one lap. For a line that ends on a one-way loop (a balloon), run 0 stops at L3
partway along piece 3 and run 1 leaves L3 the same way and finishes that piece: one pass, split across the two runs at the
shared end. The worker counted on `a.line_path` and `app_path(back_path)`, and `app_path` (net.rs:1572) folds all parts
of a piece into one entry, so the two halves look like two passes. The trace confirms it: in the final state every loop
piece has total count 1 except piece 3, `[0,1]` in each run.

Right count: on the raw `PathEntry` lists (`net.line_path(l)` and `net.back_path(l)`), key each entry by (piece,
`path_part`, `path_dir`) and require each loop part at most once across both runs. Where the platform does not cut the
piece into parts, treat run 0's last entry and run 1's first entry as one pass when they are the same piece and
direction (the train runs through the shared end without turning back). The stem is run both ways and is not counted.

The exact-mode assertion is also wrong: `line_visits` (wasm/lines.rs:235) emits both runs' rows (R71), so
[6,7,9,8,10,10,7,6] is correct (10 is the shared end, 7 = Mid is on the two-way stem, served both ways). The check
should be: `line_stops` has no station twice and equals the click order, and the run 0 rows (first number 0) serve
the stations in click order. Noyaxae's symptom is Balmoral added a second time to the stop list itself.

## 3. A reproducing case

None found. No save or diagnostics from Noyaxae or weik: nothing in C:\Users\anita\Downloads newer than 12-12 10:08
(trainsworld-world-sandbox-day-73.save, no link to these reports), nothing under artifacts/trainworld/scratch/*/fetched/,
no row in docs/test-scenes.md "Her saves" or its fetched table, no .save or .json attachment in bug-reports for the last
30 h, and the in-game reports (board/requests) carry no saves. Noyaxae's four screenshots were not downloaded (this
diagnosis downloads nothing); the orchestrator can save them with `discord_reader.py --save`.

What to ask for: Noyaxae's save with the city loop line (Balmoral, McCulloch, Seaford) on the beta, plus the
diagnostics download, and the line's name; weik's save with the intercity line where "N stations passed" refuses.

Next: ask Noyaxae (and weik) for the save and diagnostics; when it arrives, build the fixture from it, with the lap
count on raw path parts as above.
