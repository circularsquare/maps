# T-7697, last part: track-and-service.md in eight files

Prepared 2026-12-31, not run. The script: `artifacts/trainworld/scratch/t7697split/split.py` (its top says how to call it). It cuts by heading
text and stops, writing nothing, when a heading is new, missing or there twice: mend that row in its `PLAN` table and run it again.

## The files (sizes on 12-31, 430 KB in all)

| docs/ file | KB | What it answers | Old sections |
|---|---|---|---|
| track-laying.md | 72 | How track is drawn, stored, bent, moved and rebuilt; levels, ramps, water; the kinds of track | 6.1 Geometry, Pieces, Curve speed, Levels, Track settings, Water; 6.4 Rebuilding |
| track-junctions.md | 52 | How tracks join, cross and branch: crossovers, flyovers, a route beside track | 6.1 Single meeting double, Old saves and turnbacks, Crossovers, Routes beside track (with Detours, Junctions); 6.2 The graph |
| stations.md | 50 | Placing and naming stations, platforms, templates, buildings, upgrades | 6.1 Placing stations, Stations, Station upgrades |
| train-lines.md | 62 | Train types and lengths, stops, platform picks, turning back, loops, edits, inactive cities | 6.1 Train length; 6.3 Trains and lines, Line groups, Reversals and loops; 6.5 |
| timetables.md | 42 | Trains a day, headways, departures, moved trains, exact daily trains | 6.3 Scheduling, Trains on a running line |
| capacity.md | 54 | How many trains fit, delay, which trains are cut, how full trains and platforms get | 6.2 Resources, Delay, Capacity limits; 6.6 |
| money.md | 56 | Prices, running costs, upkeep, fares, ledgers, points, the loan | 6.4 |
| buses-and-ferries.md | 44 | Bus routes, stops, stations, busways; ferry routes, ports, boats | 6.7 to 6.9 |
| track-and-service.md | 12 | The index: every old section and bold name, and its file | |

- **Eight, not seven**: timetables and capacity together would be 95 KB. `train-lines.md`, since `LINES.md` is Anita's.
- **The old file stays as an index**, like interface.md: about 1,190 notes cite it by section number or name, and they are left alone.
- **52 headings are added**, nearly all of them bold names (Waypoints, Platform stops, Quad track; a few name a group). Without them seven sections stay over
  doc_lint's 150 lines, which fails a landing in a new file, and wiki_build.py takes only headings.
- **One heading changes**: "Placing stations, curve speed and levels" is "Placing stations", since the other two went to track-laying.md.
- Heading marks change level (`####` to `##`). A bare "6.4" inside the text stays: each file's top line sends it to the index.
- 6.5's first half belongs in architecture.md 7. The script doesn't add to a file other trees edit; it is a cut below.

## What names the old file

253 lines outside notes/, in 122 files. Rewritten: 223 mentions in 125 files (docs 75, wiki and wiki/read 46, SPEC.md 7, CLAUDE.md 1, sim 50, app 28,
checks 1, pipeline 1, live notes 14). Live notes are handoff.md and the plans of tasks open in TASKS.md. Left on the index, which still
resolves: 54 mentions in 36 live notes (lists of production files, line numbers, the file as a whole), and all of ARCHIVE, DECISIONS and research.
A mention with only "6.1", "6.2" or "6.3" has no single new home, so those, and mentions of the whole file, are judged by hand in `JUDGED` (20) and `CUT_NAME` (2). A new one stays on the index and is printed.

**Read by name**: nothing parses it. t1270-terrain.mjs and zone_terrain.py name it in a comment. These read any doc a line names, and all pass:

- `checks/doc_lint.py --pairs` (in the gates): sections over 150 lines.
- `tools/wiki_build.py`: each "Exact rule:" line's file and headings. `agent-tree.mjs` rebuilds wiki/read when one of those files changes.
- `checks/track-rules.mjs`: a new test's comment must quote a real heading.
- `tools/opensource/export.py` takes the whole docs folder. The agent briefs and the plan checker don't name the file.

## The day

Quiet moment: no landing running. About 5 minutes, of which the script is 5 seconds.

1. Copy the old file to `artifacts/trainworld/scratch/t7697split/old.md`, and split.py to `trainworld/tools/split_track_doc.py` (trees need it there).
2. `venv/Scripts/python.exe trainworld/tools/split_track_doc.py plan .` and read what it leaves.
3. The same with `run . --only docs,notes`. It ends in CHECK OK or a list.
4. `wiki_build.py --check`, the gates, then commit those files by path.
5. Code comments (52 sim and app files) with a landing that changes sim/ anyway: `mentions . --old <old.md> --only code`. Alone they would make
   every tree build its WASM again for comments. Until then they resolve through the index.
6. When the last tree from before the split has landed, delete `tools/split_track_doc.py`.

## A tree that edited the old file

Its rebase or landing stops on `trainworld/docs/track-and-service.md`. In the tree:

    venv/Scripts/python.exe trainworld/tools/split_track_doc.py carry .      keeps its edits aside, puts master's index back
    node trainworld/checks/agent-tree.mjs continue <tree>                    (stopped on that file again: carry, continue)
    venv/Scripts/python.exe trainworld/tools/split_track_doc.py carry .      once the rebase is over: merges its edits into the new files

It also points the tree's own changed files at the new names. A real conflict is marked in the new file for the builder to decide.
Tried in memory on the 17 trees that edit the file now: 12 come over whole, with the same text as merging first and splitting after. The other
five (r0522, stack104, stack105, t5900, t8203b) have 11 conflicts, against 10 if the file weren't split. **Not tried on a real rebase.**

## Cuts for later, one small task a file

From docs-review/track-1.md and track-2.md, against today's text. A search for the 25 wrong statements
listed there finds none standing as it was (by their words; the code was not read again). Every file: task ids (982 in all) and dates go, and prose that repeats a track-rules.md row.

| File | Still holds |
|---|---|
| track-laying.md | Old two-pair quads, about 8 places: only old saves have them (`route.rs` still carries on such a pair). "Quad track" ends with how station and complex names are kept (1.2 KB): to stations.md. "High-speed track" says "Flyovers" below, now in track-junctions.md. Rebuilding: check against ui-building.md |
| track-junctions.md | How old node stations become anchors (2.1 KB) and the joins an old save gets on load: the save code holds both. "Old saves and turnbacks" (2.0 KB) to two sentences. "Old crossovers" (0.7 KB). "The graph" is 25 KB with two headings: split it by hand |
| stations.md | Name suggestions (5.7 KB) to ui-building.md "Placing stations". "How they are drawn" under upgrades (about 2 KB) to ui-map.md. "Platforms take room" is 10 KB without a break |
| train-lines.md | The dropped manual mode and its two save blocks (0.5 KB). Rows said again in "Reversals and loops". The first half of 6.5 to architecture.md 7 |
| timetables.md | Weekend rules in five places: one "Weekends" section. "Scheduling" opens with 97 lines. |
| capacity.md | How the dots look (3.1 KB) to ui-map.md, which now points here. "What the panels show" (1.2 KB) to ui-inspectors.md, but keep how "left behind" is counted |
| money.md | Old-save fares (about 2 KB). How the terrain classes are made (2.3 KB) to `world_terrain.py`'s header. The pair fare at the mean of its two stops is said twice. Upgrade prices are here and in stations.md. The station price past level 5 stands only under "Levels" in track-laying.md |
| buses-and-ferries.md | The two "Saves" lists (2.1 KB), once each block has its comment in the save code. "Cost" of a ferry search (0.5 KB) is a timing |

Save blocks are named in about 40 places. Before cutting them, check that `save/encode.rs` or `decode.rs` says what each holds. Before cutting a reason of
Anita's (55 lines carry her name), check that DECISIONS.md has it.
