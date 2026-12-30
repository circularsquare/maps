# T-8433 plan: buses still vanish beside a tram in the schematic

**Call made mid-build, 12-30 08:22 (orchestrator, to t8433):** The count in steps 1 and 3 is allowed and wanted: it calls the diagram code directly in node, opens no game, and is not a benchmark. It doesn't count against the budget. The one game run is for the Hong Kong picture. Build the plan now, all steps; your lead on the fold check in thin.ts is a good place to start.

**Call made mid-build, 12-30 08:48 (orchestrator, answering t8433's question 1):** Fix the join: the other side when the preferred one folds, then a direct join at the short approach. You may change that one expectation: 'a fold leaves the bus as it was' is the very rule that hides buses. Give old and new in the report and the reason. Every other T-5987 and T-8421 expectation stays. No paint over rail. A bus must not hop from side to side along one shared stretch: the side is chosen once per stretch. Then the count again over all saves, with what is still covered named. Question: "T-8433: Korea bus 5000 loses 6.896 pitches because the preferred shift reverses the approach and clears the entire stretch. I propose trying the other side when the preferred one folds, then a direct join at a short approach if neither fits, retaining the shift cap. This may change the thin.test.ts expectation for a half-pitch approach (fold leaves the bus as it was) although the plan asks to preserve T-5987 fixtures. May I change that expectation if needed, or should I preserve the old geometry and paint a visible fallback over rail on rejected runs instead? I prefer fixing the join because i"

**Call made mid-build, 12-30 08:51 (orchestrator, to t8433):** From the orchestrator: your open game (play.mjs, port 6132) has held 3 cores since 08:22 while you write code, and your claim t8433 holds 2 more; three other builders wait for them. Close the game now (node trainworld/checks/play.mjs stop) and run python cores.py release t8433 unless the count is running this minute. Open a game again only when you need the picture, and run the count over the saves with one claim.

**Call made mid-build, 12-30 09:15 (orchestrator, answering t8433's question 2):** Yes: keep both thresholds, list the nine in the notes, and the goal counts as met. Under one pitch nobody can tell. Then finish: the picture of Hong Kong before and after in scratch/t8433/, the tests, and release your cores before you report. The probe goes into your scratch folder, nothing of it stays in checks/. Question: "T-8433: The 42 held saves plus Hong Kong now have no covered straight longer than one pitch. Both HK buses are at zero. Nine small overlaps remain from 0.001 to 0.871 pitches. Eight are short jogs, ends or rail pieces within the one-pitch exemption. Poland line 10 starts with 1.0215 pitches of shared run, 0.871 after rounding, where both moves exceed that overlap so the T-5987 overlap shorter than move test requires no offset. I would keep both thresholds, list each remnant in notes, and count this as meeting the goal. Is that right, or should that gate change?"

**Call made mid-build, 12-30 09:18 (orchestrator, to t8433):** From the orchestrator: your probe (t8433-probe.mjs cache worker, running since 08:58) uses one core, your claim holds 2 without a pid for 45 minutes. If the count you reported is complete, stop the probe and run python cores.py release t8433 now; nine others wait. If something in it is still needed, release and claim 1 with --pid of the worker.

T-8421 (notes/T-8421.md, code in diagram/thin.ts and draw.ts) mended Rome. On hongkong-tram-bus-day3 Bus 1 is still drawn exactly under tram Line 1 from Bonham Strand to Jackson Rd in the default view, and its blue stub west of Jackson Rd starts from nowhere. East of Jackson Rd it runs beside the tram, as it should. "Redraw with buses" is right everywhere. Pictures: artifacts/trainworld/scratch/looks130/4b-schematic-zoom.png (wrong), 4c-redraw-with-buses.png.

**Rule (T-5987, T-8421).** Where a bus runs along a rail line in the schematic, it is drawn beside it for the whole shared stretch, and it is one continuous line from its first stop to its last.

**Steps**
1. Count first, over every held save with buses and rail: the length of bus drawing covered by a rail line that runs the same way, per save and bus line, by calling the diagram code directly in a node test or probe (no game). This says whether Hong Kong is one case or many, and it is the proof at the end.
2. Find why: this one bends 45 degrees at the end of the shared stretch and the bus leaves the tram's axis just before a stop. Trace which step drops it (railLegs, nearest axis, run merging, the fold test).
3. Mend the rule, not this place: one way to decide "beside" that holds across a bend and a stop where the bus joins or leaves. No second tolerance, no case for a shape. If step 1 shows that the fold test is what keeps dropping good stretches, question it.
4. A stretch that can't be moved beside the rail line must still be seen: say what is drawn then, and count how often it happens. Never a bus that vanishes.

**Proof.** The count before and after, zero covered length or each case left named with its reason. Rome, New York and T-5987's fixtures unchanged. The Hong Kong scene as a test case. One page picture of Hong Kong in the default view. If the cause isn't clear after reading and one probe, report what you know instead of trying shapes.

Strings none. Changelog: none, T-8421's line covers it.

## Production files

- `trainworld/app/src/diagram/thin.ts`
- `trainworld/app/src/diagram/draw.ts`
- `trainworld/docs/ui-diagram.md`
