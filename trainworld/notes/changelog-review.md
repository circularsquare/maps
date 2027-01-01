## 2026-11-18, before v0.4.2

Reviewed: the 44 shown items among c001-c053. Nine were already hidden before this pass and not re-judged (c049, c027, c021, c017, c014, c010, c009, c004, c003).

Hidden in this pass:
- c051: the clear button in search boxes shows whenever there is text in them (tiny polish)
- c037: fixed old copies of the clock piling up in the top bar (rare, page-translation oddity)
- c030: moved the join control to the top of the leaderboards (minor layout move)
- c028: fixed community previews showing "Could not load this network" when switching tabs quickly (rare race)
- c020: fixed the new game city pick showing 0 intercity trips before they are calculated (minor display)
- c011: fixed the start menu covering the out of memory message after a game failed to load (rare failure path)

Reworded: none.

## 2026-11-19, v0.4.3

Ids restarted at c001 after the v0.4.2 publish, so the lists above are a different numbering. Reviewed: all 29 shown items c001-c029. Items marked (edited) by Anita were kept without re-judging.

Hidden:
- c028: stuck trip calculation restarts once on load (failure path)
- c024: crash at startup when the browser drops graphics (rare)
- c023: settings memory reading too high with several workers (diagnostic)
- c014: renamed station showing old name at some zooms (minor)
- c012: wrong fare on a bent fare curve (bug in a feature new in this release)
- c010: unused flat junctions and crossings no longer show a mark (tiny)
- c007: second tab unable to go back to the main menu (rare)
- c004: track ending just short of a bare track end refused (minor)
- c003: Copy shown instead of Sandbox on a kept copy (minor)

Reworded:
- c022: "fixed long games using more memory every game day; past about 2 years, money history older than 4 months is kept by month, so a 50 year game uses 1 GB less memory" -> "fixed long games using more memory every game day, so a 50 year game uses 1 GB less memory"

Areas: all items have one.
Proposed highlights: c021, c011, c015, c020, c005, c013

## 2026-11-20, before next publish

Ids restarted again; this is a new numbering. Reviewed: all shown items c001-c027 (c001, c002, c003, c007, c009, c010, c014, c016, c018, c025 are Anita's edits, kept without judging; c005 and c006 were already hidden).

Hidden:
- c023: calculating trips bar restarting during a long calculation (minor progress bar glitch)
- c015: panning the schematic so far that nothing showed (rare)
- c013: trip routes and gap flash off place on very large screens (rare)
- c012: schematic drawing indicator going away early (minor)

Kept (judged): c027, c026, c024, c022, c021, c020, c019, c017, c011, c008, c004.

Reworded: none.

## 2026-11-20, second pass (c028-c058)

Reviewed: shown items c028-c058 not covered above (Anita's "(edited)" items kept, no merging needed; c053, c047, c046, c035, c031 were already hidden).

Hidden:
- c054: bus tool shows each stretch's speed (tooltip-like detail)
- c045: default timetable for new long ferry lines (fiddly)
- c043: undo not restoring other lines' trains (rare edge)
- c038: station ghost turning red briefly (minor)
- c029: trains bought by adding a stop not counted in a region in the money panel (minor)
- c056: train lines accepting ferry ports as stops (obscure)

Reworded (reword marks them edited):
- c058: "added a BRT upgrade for bus lines: bus lanes so its buses run at least 35 km/h, paid for only where the route is in town" -> "added a BRT upgrade for bus lines: bus lanes make its buses run at least 35 km/h, paid for only where the route is in town"
- c057: "... on trunk roads and motorways at most 1.4x their street speed" -> "... on trunk roads and motorways in town at most 1.4x their street speed"

Sorted by area (track, demand, scheduling, fares, schematic, community, other), features before fixes, hidden last.
Highlights: c037 (tram joins rail), c051 (plain buses), c014 (timetable zoom), c010 (schematic cities list), c022 (new countries), c048 (small and large ferries), c058 (BRT).


## 2026-11-24, before v0.4.6 (agent clreview)

Ids restarted after the v0.4.5 publish. Reviewed: all of c001-c088 (c056, c032, c021, c015, c013, c012, c007 were already hidden; Anita's "(edited)" items were kept unless folded into a merge).

Hidden:
- c070, c076, c078, c081, c083, c084, c085: single edit-speed lines, folded into c080
- c086: folded into c064 (same bus-merge speedup, T-4158 builds on T-4094)
- c068: folded into c035 (station tool)
- c018: folded into c017 (brt lanes)
- c031: overlaps c019 (memory on big networks)
- c029 (credits folded), c028 (lines list money on narrow panel), c040 (hover staying up), c067 (labels over tutorial card): tiny
- c025 (simulation stopped message), c042 (out-of-memory load retry), c049 (bubbles after graphics loss), c057 (startup after graphics crash), c071 (edits failing after model stop): rare failure paths
- c054 (community search misses), c077 (curved-track station over water), c079 (track end almost in line): minor or obscure

Reworded (old -> new):
- c080: "edits on a big world show up faster, placing or deleting a station and deleting a line most of all" -> "edits on a big world show up at the click: placing or deleting a station, deleting track or a line, constructing, undoing, and changing a line's stops, colour or settings"
- c064: "bus-heavy games calculate trips 20-40% faster and use 20-40% less memory" -> "bus-heavy games calculate trips 20-40% faster and use 20-40% less memory, and about 20% faster still on belgrade (16 min to 13 min)"
- c035: "the station tool picks train station, tram stop, BRT station or port; BRT stations snap to bus routes, ports no longer need a ferry line, and stations can go on open ground again with two clicks" -> same plus "and its Auto choice picks from what is under the pointer" and "show trips within 600 m"
- c017: "a brt lane takes 100 buses an hour each way, and lines sharing a full lane run fewer buses" -> "a brt lane takes 100 buses an hour each way, lines on the same road share its lanes, paid for once with the upkeep split, and lines sharing a full lane run fewer buses"
- c027: "added the Discord and leaderboards links to Community, and report is now a flag icon that asks which problem before sending" -> "added the leaderboards link to Community, and report is now ..." (the discord link was removed by c056)

Sorted by area, features before fixes, hidden last. 58 shown items.
Highlights: c080 (edit speed), c064 (bus-heavy speedup), c088 (reversal capacity), c035 (station tool), c043 (busways), c022 (brt stations), c051 (plain buses and expresses).

## 2026-11-24, second pass (agent clreview2)

Reviewed: c089, c090, c091, c092, c019 (reworded by its task). Kept: c089, c091, c019.

Hidden:
- c090: big games use 10-60 MB less memory (overlaps c019 and c063, memory items)
- c092: riders on new lines changing again after trips were calculated (rare edge)

Merged: none. Reworded: none. Sorted: c091 among track fixes, c089 after c065 in performance, hidden last.
Highlights: unchanged (7).

## 2026-11-24, third pass (agent clreview3)

Reviewed: c093-c105 (c094 was already hidden; c019 and c089-c092 were done in the second pass).

Kept: c093, c095, c096, c097, c102, c103, c104, c105.

Hidden:
- c098: folded into c104 (track ghost fix)
- c099: folded into c104 (track ghost fix)
- c100: loading time left jumping, too minor
- c101: grouping, ending a line at a stop and bus/ferry route edits showing up at once; same edit-speed theme as c080

Merged: c098 + c099 + c104 into c104. c105 stays separate (it is about edits acting on the old map, not the ghost).

Reworded (old -> new):
- c104: "fixed the track ghost wiggling while drawing and vanishing for a moment after a click" -> "fixed the track ghost wiggling, jumping or pointing off while drawing, after a click or after zooming"
- c105: "fixed quick edits right after another acting on the old map, like deleting the wrong track" -> "fixed edits made right after another acting on the old map, like deleting the wrong track"
- c097: "big games no longer recalculate all their trips now and then to free memory" -> "big games no longer recalculate all their trips now and then" (memory claim dropped, overall memory went up)

Sorted by area (track, demand, scheduling, fares, schematic, community, performance, other), features before fixes with highlights first, hidden last. 55 shown items.
Highlights: unchanged (7): c043, c035, c051, c088, c080, c048, c072. (c022 and c064 still carry a highlight flag but are hidden.)

## 2026-11-25, 0.4.7 pass (agent clreview047)

Reviewed: c001-c043 (c004, c007, c015, c025, c030, c032 were already hidden). 37 were shown at the start; 7 hidden, 30 kept.

Hidden:
- c001: trips 7% faster in big cities, too small to notice
- c020: adding stops to lines faster, covered by c002 (edits on big networks show up faster)
- c022: city trips slow after load with use more cores on, niche setting; covered by c009
- c026: loading bars stuck near 90%, too fiddly
- c028: a city's bubbles waiting after an edit, duplicate of c009
- c039: profit percent row in a hover, hover only
- c008: income jumping briefly after a fare change, too minor

Merged: c020 and c028 into c002 and c009 (hidden, no reword; those lines are Anita's wording). c010, c018, c034, c012 and c037 stay separate: each is a different action a player would notice.
Reworded: none (edited items keep her wording; c031 shows "added R hotkey to rename station", already edited).

Sorted by area (track, demand, scheduling, fares, performance, other), features before fixes, biggest first, hidden last. 30 shown items.
Highlights (7): c002, c018, c009, c034 (edit speed on big networks), c035 (bus stop names), c024 (stops on busways), c012 (saves with many bus lines load faster). Stale flags cleared elsewhere.

## 2026-12-11, 0.5 beta batch pass (agent t6199)

Reviewed: c318-c531 (c001-c316 were already reviewed in the earlier 0.5 pass; Anita's edited items and existing highlights/groups were kept untouched).

Hidden (131 items):
- Superseded / duplicate items: c523, c527, c326 (Direction view churn folded into c529); c518 (folded into c510); c394 (folded into c391); c503, c435 (folded into c439); c431, c432 (folded into c433); c427 (dup of c428); c400, c401 (dups of c408); c442 (dup of c430); c387 (covered by c248/c295).
- Unreleased WIP 0.5 track-rework / direction / exact-stops / line-bundling fixes and internal polish: c531, c530, c528, c525, c524, c522, c521, c519, c517, c516, c515, c514, c513, c512, c511, c509, c508, c507, c506, c505, c502, c501, c500, c499, c498, c497, c496, c495, c494, c493, c492, c491, c490, c489, c488, c487, c483, c481, c480, c479, c478, c475, c474, c473, c471, c470, c469, c464, c462, c460, c459, c458, c457, c455, c454, c453, c452, c450, c449, c447, c446, c441, c438, c436, c418, c413, c411, c410, c407, c379, c378, c376, c375, c372, c371, c370, c369, c368, c365, c364, c363, c362, c360, c359, c357, c356, c355, c354, c353, c352, c351, c349, c347, c346, c343, c342, c339, c337, c336, c334, c331, c328, c327, c325, c324, c323, c322, c321, c320, c319, c318.
- Minor UI/tooltip/formatting tweaks: c423, c421, c399, c396, c386, c361.

Grouped under existing collapsed bug-fix groups:
- c312 (track bug fixes): +8 (c374, c380, c381, c384, c385, c390, c434, c486)
- c313 (demand bug fixes): +4 (c383, c402, c426, c429)
- c314 (scheduling bug fixes): +3 (c389, c448, c526)
- c315 (map & schematic bug fixes): +5 (c382, c388, c405, c465, c468)
- c316 (other bug fixes): +4 (c358, c415, c422, c485)

Reworded all kept items from c318-c531 to concise lowercase prose (~10-15 words), sorted, and marked all items reviewed. Highlights unchanged (8).

## 2026-12-12, 0.5 beta batch pass (T-6310, helper to the orchestrator)

The 12-11 pass above left no trace in next.json (c318-c570 had no reviewedRev), so this pass covered all 253 unreviewed items c318-c570. c001-c316 and Anita's edited items were left as they were (c305, c106 untouched).
Neon (gemini-4-neon-medium) ops: artifacts/trainworld/gemini/cl-ops.json: 85 reworded (54 moved under c311-c316), 168 hidden. Applied with `changelog.py batch`.
Hidden: unreleased 0.5 track-rework, direction view, exact-stops and line-bundling fixes and polish; superseded or duplicate iterations (the load-bar ETA chain c539, c540, c543, c548 folded: c548 reverted most of it and v0.4.7 already had a load estimate line); reverted c414; tooltip and minor UI tweaks.
Neon's open doubts, kept as decided: c504 (partly built lines wait for Construct) kept under c311; c448 and c512 kept as fixes, assuming the bugs were in v0.4.7.4; c343 hidden (wye leg at low speeds, may have existed in 0.4.7.4).
Blind railfan audit (gemini_audit.py --no-tools, artifacts/trainworld/gemini/railfan-out.md): PASS WITH FIXES. Targeted reword pass (cl-ops2.json): 25 lines reworded for jargon and length, and 5 more fixes hidden as fixing bugs new in 0.5 (c558, c473, c562, c468, c358: train-count mode weekend and period fixes, one-way stop boarding options, schematic bus line alignment, Arabic layout). Not published; waits for her board sign-off.

## 2026-12-14, 0.5.0.2 pass (T-6310, orchestrator 12)

Neon pass 1 (artifacts/trainworld/gemini/b0502-changelog-pass1.md): 20 fixes and repeats folded or hidden, 15 small track fixes grouped under c656, c587 shown again (T-6336 landed again). 0.5.0.1's published wording copied into next.json for 17 items that still read as new.
Blind reader (b0502-railfan-out.md), then 33 lines reworded by the orchestrator (scratch/orchestrator/cl0502-pass3.json). 47 new lines shown, 7 highlights. T-6462 and T-6201 add their own if they make it.

## 0.5.0.3 hotfix review (2026-12-15)

Neon pass 1, blind reader pass 2, targeted fixes pass 3 (briefs and outputs in artifacts/trainworld/gemini/cl-*.md).
- Hidden: c666 and c667 (T-6554), folded into c668 (adding or deleting a track moving or overlapping neighbours).
- Reworded: c658-c665, c668, c669. No highlights (10 lines, flat list). No edited items touched.
- Blind reader: asked for plainer c663 (long-running games) and a better order (save fixes first); kept area order.
- Commits with no item, left for the orchestrator to judge: f15fd829f (T-6512, refused dead line / bus stop on rail line could stop the sim), 8f6aa86d9 (T-6550, false track gaps far from the save's start).
- The start-menu line still reads "update v0.5.0.2: ..." and needs setting for 0.5.0.3.

## 2026-12-15, 0.5.0.3 release pass (helper rel0503prep, release 70fdbab1d)

All 14 items in next.json landed before the cut (9a1e5d8fc), so all ship; none edited by Anita. Briefs, outputs and
ops: artifacts/trainworld/gemini/rel0503-cl-*.
- Pass 1 (Neon): c669 hidden (T-6551's old-save passing loop at two-platform terminals: too subtle, and T-6617 still
  loses Polska's passing track); 5 reworded (c659, c660, c662, c668, c671); c658 moved from community to bug (a save
  fix, not accounts); track fixes ordered with c668 first; no group, no highlights (11 lines, flat list).
- Pass 2 (blind reader): PASS WITH FIXES: flagged c661 ("point" reads as a switch), c660 (what is switched), c668
  (reads as adjectives), c665 (how you save during a load); wanted save fixes higher (kept area order).
- Pass 3 (Neon, c668 adjusted by the helper so it isn't only at stations): 4 reworded (c660 drops the switching part).
- Result: 11 shown, 3 hidden (c666, c667, c669). No item for T-6604 (fixes T-6551's unreleased turnback loss).

## 2026-12-18, 0.5.0.4 release pass (helper rel0504prep, reviewed e5758c889)

Items c672 to c788 (117) went through the passes; none had Anita's `edited` wording. Briefs, outputs and ops:
artifacts/trainworld/gemini/rel0504-cl-*. Final preview: rel0504-cl-preview3.md. The start-menu line is not set (still "update v0.5.0.2: ...").
- Pass 1 (Neon): 45 hidden in all (2 were hidden already): speed items folded into four lines (previews, loading sooner, stop edits, panning), exact-stops way-back fixes folded into c772, T-6668 old-save lines into c781, T-6900 and T-6318 pairs folded, fixes of unreleased work hidden (c726, c739, c720, c780), c709 hidden (only behind localExtras). Two collapsed groups: "track bug fixes" (c789) and "map bug fixes" (c790). 8 highlights.
- Pass 2 (blind reader): PASS WITH FIXES: "bundle", "joints", "set to A", "lay" for crossovers, "open lines", "passed stops" flagged; loop and terminal fixes sat in track; wanted the old-save change in the highlights.
- Pass 3 (Neon, then adjusted by the helper): 12 rewords, c781 reworded shorter and highlighted, c787 reworded to "clicking a city bubble shows its trips to other cities right away, while calculating trips" and taken out of the highlights (c696 and c677 moved to scheduling, c741 into the track fixes group). Kept the game's "A" as is; "passed stations" kept.
- Result before later landings: 74 lines shown plus 2 groups, 45 hidden, 8 highlights. c791 (Snap beside track spacing, still raw wording) and c792 landed after the reviewed commit and were not passed; the next pass must cover them.
- Not changed: no memory claim in the list.

## 2026-12-19, 0.5.0.4 second pass (helper cl0504, items c793 to c833)

41 items landed after the 12-18 pass (c791 and c792 had only been given a pass-1 touch). Briefs, outputs and ops: artifacts/trainworld/gemini/rel0504b-*. None had Anita's `edited` wording.
- Pass 1 (Neon, rel0504b-ops1.json): 17 hidden or folded (high-speed look churn T-7091, T-7028, T-7004, T-6967, T-6998, T-7021, T-7008, T-7029; hover/tooltip detail c810; follow-ups folded into c675, c683, c770, c771, c785, c813, c814), 12 kept at top level, 8 under "track bug fixes", 4 under "map bug fixes". Highlight c785 swapped for c793 (18,000 more attractions).
- Pass 2 (blind reader): PASS WITH FIXES: "v0.4 turning", "one-way blocks", "open lines", c791 wording, the 10% line, group "keep a single line"; wanted Syria/Lebanon/Jordan highlighted and five turnback/capacity items out of the fix group.
- Pass 3 (written by the helper, rel0504b-ops3.json): 9 rewords; c791 moved into the track fixes group; c768, c731, c704 moved to top level in Track. Kept "v0.4 turning" (approved term). Not highlighted: Syria/Lebanon/Jordan (8 highlights already).
- Result: 100 shown (incl. 2 collapsed groups), 62 hidden, 8 highlights: c781, c758, c715, c680, c675, c793, c699, c745. Final preview: rel0504b-preview3.md. The start-menu line is still "update v0.5.0.2: ...".

## 2026-12-23, 0.5.1 first pass (items c926 to c1036, master at f64f3dfb1)

All 102 items in next.json, none edited by Anita. Briefs, outputs and ops: artifacts/trainworld/scratch/release-0.5.1/
(cl-pass1*, cl-ops1.json, cl-pass2*, cl-ops3.json; next-before.json is the file as it was). Preview: changelog-preview.md there.
- Pass 1 (Neon, then adjusted by the helper): 9 added (c1028 to c1036: the "new line drawing" group with 4 lines, and groups for
  v0.4 saves, track, scheduling and map fixes). Hidden as faults no player had: c956 (T-7360), c963 (T-7389, from T-7227), c964,
  c973. Replaced by c1026: c970, c1011. Folded: c942, c946, c961, c977, c989 into c1012; c976, c945, c982 into c958; c1015, c1016,
  c1019, c1027 into c1020; c981 into c996; c983 into c965; c948 into c950; c954 into c947; c932 into c1001; c978 into c969; c928,
  c941, c990 into c934; c998, c1002 into c993; c1000 into c984. Too minor: c935, c955, c974, c992, c997, c1003, c1005, c1022, c1023, c1024.
- Brought back after Neon hid them: c951, c957, c968, c975, c979, c984, c987, c944.
- Pass 2 (blind reader) and pass 3 (helper): 15 rewords for length and unclear words; c979, c1017, c988, c957 out of the fix groups;
  beta saves no longer a highlight. Not taken: folding the two halves of c1026.
- No memory figure (c934 said up to 900 MB): perf_bench against 0.5.0.6 and 0.4.7.4 hasn't run.
- c1018 (Monaco and others) needs a freeze from 20261223-025134 on; the kept one, 20261223-051216, is.
- Start-menu line not set: it is Anita's. Items that land after this pass have no reviewedRev.

## 2026-12-23, 0.5.1 second pass (items to c1047, master at 517970f3f)

Files in artifacts/trainworld/scratch/release-0.5.1/: cl-ops5 to cl-ops7.json, late-*, blind2-*, last-* (Neon), next-before2.json, text-for-anita.md.
- Opens with Anita's "v0.5 beta merged into the main game" (c1044), with c1006 under it. 7 highlights.
- Folded: c1038 into c995, c1041 into c1020, c1043 into c1001. c1040 went into the 0.4 saves group, c1037 into the track fixes. Added c1045 (Unreachable
  stop), c1046 (boat and tram in ride hovers), c1047 (free crossovers).
- Reworded for readers from 0.4, who never saw the beta: c1020, c1012, c958, c1001 no longer compare with it.
- Hidden until the timing run shows them (Anita, 12-23): c934, c1039. c940 waits for world data's wording (see its note).
- For older lists, once Anita OKs them: c991's line in v0.5.0.4, and Sort stops being gone (ff5c5ffdc) in v0.5.0.2.

## 2026-12-23, the whole of v0.5 for players from 0.4.7.4 (T-7576)

Anita: cut lines that a later one replaced or that fix something the beta added, and merge. 487 shown before, 194 after. Reasons are in each hidden item's note;
the fold and how to undo it are in notes/T-7576.md. Files: artifacts/trainworld/scratch/release-0.5.1/v05/ (decide.py has every decision, neon-out, neon2-out, blind-out, blind2-out).
- Neon checked against the code and 0.4.7.4: brought back c871, c512, c877, c880, c534, c918, c592; hid c425, c975; fixed c118, c715, c087, c461.
- Blind reader, twice: c680 out of the highlights for c239; t7564-2 hidden (0.4 orders stops itself); c993 takes c1042.
- c1028 was a group with every sub-item hidden, which never reaches the game: Anita's words are now the plain item c1049.
- c1048 is the commute highlight in Anita's final words; it replaces c940 and c853.
- Edit speed lines against the beta (c569, c598, c629, c643, c647, c699, c861, c910) stay hidden until the timing against 0.4.7.4 shows them.

## 2026-12-24, hotfix 0.5.1.1 (r051-1 to r051-16, tree r051's own list, at d8cc91819)

None edited by Anita. Files: artifacts/trainworld/scratch/r0511/ (cl-pass1.md, cl-pass2.md, cl-ops2.json, cl-ops3.json).
- Pass 1 (Neon against the code): hid r051-6 (T-7650 is a fallback, the cause isn't proven); r051-7 from fares to track; r051-5 out of the fix group; r051-11 and r051-16 into it; all lines start with "fixed".
- Pass 2 (blind reader), pass 3: 5 rewords. Not taken: dropping r051-11 and r051-2, r051-16 at top level (about 75% likely), r051-7 before r051-12, r051-5 before r051-14.
- Result: 9 lines and "small bug fixes" with 5; 1 hidden.

## 2026-12-26, 0.5.2 first pass (items c1052 to c1179, master at f768bb278)

None edited by Anita. Files: artifacts/trainworld/scratch/orchestrator/rel052/ (next-before.json is the file as it was; cl1-* Neon, cl2-* blind reader,
cl-ops1.json and cl-ops2.json what was applied, preview2.md the result). Compared with d85d89fc7, the build that is live as 0.5.1.1.
- Pass 1 (Neon against the code, then adjusted by the helper): 14 hidden. Folded: c1176 into c1177; c1169 into c1164; c1163 into c1160; c1151 and c1131
  into c1170; c1143 into c1147; c1129 and c1135 into c1084 (c1135's panning into c1125); c1110 into c1123; c1094 into c1079; c1072 into c1052; c1067 into
  c1062. Too small: c1108, c1066. The 17 hidden before stay hidden. Five closed fix groups, c1180 to c1184.
- Wrong as written: c1089 (the count shows both directions, it doesn't add them), c1068 (only backups in the browser go; the server's half only counts
  so far), c1105 (T-7650 went out in 0.5.1.1 and its cause isn't proven, so it says "another fix").
- c1084, c1103: no memory claim. c1166 checked: a line's color is 71% less work (T-7738.md).
- Pass 2 (blind reader, "pass with fixes"), pass 3: 6 rewords; c1140 and c1177 into groups; c1117 out of the highlights for c1052. Not taken: "crash" for
  "stopped unexpectedly" (a text Anita OK'd), a new name for the Community section, plain words for ABAB alone.
- c1179 is word for word as Anita OK'd it 12-26; no other item names those countries.
- Result: 97 lines (40 of them in 5 closed groups), 7 highlights. The start-menu line is not set: it is Anita's. Later items have no reviewedRev.

12-27, 0.5.2.1 (13 lines, notes/plan-0.5.2.1.md): the blind reader found five unclear; reworded r0521-4, -9, -12, -13. Kept "bubble colors": the game uses the word. None hidden.

12-31, 0.6 first pass (326 visible lines to 117, groups included; ops and reasons in artifacts/trainworld/scratch/changelog06): 218 hidden now, each with its reason in
  its note: 104 folded, 54 small, 40 live but rare, 10 only in unreleased work, 7 wording or marks, 3 replaced. 8 highlights. Neon checked the visible lines against
  master and 0.5.2.1 (6 wrong, fixed); two blind reads, neither repeated after the last rewording. To check before the publish: c118, c029, c253 (speed, after the timing);
  c120 (friends, only with the server switch on); c161 (circle lines). Second pass: whatever lands after c340.

12-31, 0.6 second pass (c349 to c359 and the whole list read once more; ops in artifacts/trainworld/scratch/cl2/ops.json): joined c352 into c321, c284 into c359, c358 into c215, c357 into c029; hid c355 (live, rare);
  c356 into the track fixes. c062 is shown again under the train changes: old games buy trains on opening. New: c360 (6 MB account saves, was 4). c014 and c042 stay folded (c029, c034), c015 shipped in 0.5.2.1.
  Still open at the publish: c120 needs `trainworldFriends` on and c360 the server deploy; c118, c029, c253 have work counts per task, no timing of 0.6 against 0.5.2.1. Next: whatever lands after c360.

01-01, 0.6 third pass (c361 to c408 and the whole list read once more; ops in artifacts/trainworld/scratch/cl3/ops.json): 19 more hidden, each with its reason in its note: folded c369 and c374 into c361, c380 into c387,
  c394 into c392, c395 into c384, c386 into c379, c385 into c381; c382, c401 and c406 only or mostly in unreleased work; c367, c368, c364, c378 small; c403, c393, c390, c389, c396 live but rare. 16 reworded, c361 to c405 only; no line from
  c360 or earlier changed its text. c361 went under "stops and platforms", c363 under achievements, 7 fixes (c408 included) into the collapsed fix groups. New: c407 (Navigation, T-8707), c408 (lost connection, T-4074; hidden until it lands).
  Neon found no wrong figure and no contradiction; four of its notes on new lines were taken. c161 still holds: rings are closed (T-8571), one-way rings (T-8653) wait for after 0.6 and no line claims them.
  Still open at the publish: c120 and c360 need the server deploy; c407 and c408 need their landings; c118, c029, c253 are not timed against 0.5.2.1. Next: whatever lands after c408.
