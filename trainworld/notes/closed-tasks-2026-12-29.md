**Yes. We have been closing tasks too aggressively, especially small player-visible problems.** The clearest examples are incorrect platform choices, misleading timetables, unnecessary detours and slow operations on large saves.

I reviewed all 300 closures, followed the merged tasks, and checked the current source for the candidates I would bring back. I made no changes.

## 1. Is this the simplest model that would work?

There are two separate questions here.

**For the task board**, the simplest model is to keep worthwhile work at P4 until someone wants to do it. A task can be real, useful and low priority at the same time. Requiring a second player report before keeping a known problem creates unnecessary work.

**For the game**, some of the discarded tasks describe consequences of a more complicated model than we need.

| Example | Simpler model |
|---|---|
| T-7417, passing platforms chosen twice during loading | Choose platforms once, after the converted track is ready. |
| T-7420, return journeys missing from platform decisions | Use one account of which trains use a station, covering both directions. |
| T-7771, a passing track gets a price and then cannot be built | Price the same construction decision that the click uses. |
| T-7967, panels disagree with actual trips | Read the trip calculation's actual totals wherever possible. |
| T-6352, a held train is shown as departed | Give the timetable and map the same account of the train's progress. |

The last two are **on the edge**. There are real performance reasons for keeping summaries and drawing trains separately from the simulation. I am unsure whether one representation can serve both uses cheaply. I would keep the player problems open without committing to the previously proposed implementations.

The platform case is particularly clear in `trainworld/sim/src/track/world/load.rs:300`, `trainworld/sim/src/track/passing.rs:88-98,138-171` and `trainworld/sim/src/track/wasm/saves.rs:124-132,367-371`.

## 2. All 300 closures

| Day | A Done | B Merged | C Anita dropped | D Agent dropped | E Answered, retired or duplicate | Total |
|---|---:|---:|---:|---:|---:|---:|
| Dec 22 | 4 | 0 | 1 | 0 | 1 | 6 |
| Dec 23 | 1 | 10 | 5 | 1 | 3 | 20 |
| Dec 24 | 32 | 7 | 9 | **23** | 13 | 84 |
| Dec 25 | 2 | 16 | 5 | 2 | 0 | 25 |
| Dec 26 | 15 | 2 | 1 | **11** | 3 | 32 |
| Dec 27 | 36 | 20 | 6 | **20** | 8 | 90 |
| Dec 28 | 14 | 2 | 2 | 8 | 3 | 29 |
| Dec 29 | 4 | 0 | 4 | 2 | 4 | 14 |
| **Total** | **108** | **57** | **33** | **67** | **35** | **300** |
| **Share** | 36% | 19% | 11% | **22.3%** | 11.7% | 100% |

The 300 figure is misleading on its own. Over a third of these tasks were actually done. But **67 were discretionary closures by agents**, and several more disappeared through merges.

December 24 and 27 account for 43 of those 67 decisions.

### How I classified them

- A includes work that landed through a different commit, and work whose requested result is already present.
- B includes explicit transfers of responsibility, even when Anita approved the merge.
- C requires a decision attributable to Anita. Giving the orchestrator discretion does not qualify.
- D includes decisions based on rarity, expense, risk, lack of reports or insufficient benefit.
- E includes investigations that answered their question, obsolete checks, duplicates and cases where the supposed problem was disproved.

For mixed closures I classified the main remaining decision. For example, T-6352 had its original flicker fixed but retained a known timetable discrepancy, so I counted it as D.

**Sources and citation key**

All paths are relative to `C:\Users\anita\projects\maps`.

| Reference | Exact file |
|---|---|
| S | `artifacts/trainworld/scratch/orchestrator/closed-without-code.txt` |
| R | `trainworld/ARCHIVE.md` |
| Q | `trainworld/notes/asks-log.jsonl` |
| T | `trainworld/TASKS.md` |

Numbers following these letters are exact line numbers. The input covers S:1-300. The daily boundaries are S:1-14, 15-43, 44-133, 134-165, 166-190, 191-274, 275-294 and 295-300, newest first.

## 3. Bring these back first

I recommend restoring **23 from D and four from B**.

These are recommendations to keep the problem on the board. Some need a reproduction before anyone starts building. I inspected the current code and existing measurements, without running the game or changing the repository.

### Highest priority

| ID and title | Why closed, under 15 words | Player gain | My view | Source |
|---|---|---|---|---|
| **T-6352** A train held behind another line's train shows as held | Flicker fixed. Correct timetable needs deeper simulation changes. | A train waiting 15 minutes no longer appears to have departed. | **Bring back.** Anita encountered it herself. | R:201 |
| **T-7967** Panels show the average day riders really make | Full solution expensive. Smaller solution needed four extra stored totals. | More trustworthy ridership figures, differing by 7–12% on measured pairs. | **Bring back.** Players make decisions from these numbers. | R:48 |
| **T-7769** Trains stop running past a line's last station needlessly **[B]** | Three new examples worked. Older saves could be corrected by editing stops. | Fewer detours, shorter journeys and less interference with other lines. | **Bring back.** Three player reports and measured remaining cases. | R:570 |
| **T-7420** Platform picks count lines on their way back | Real but unreported. Player can pick another platform. | Automatic choices account for trains travelling both ways. | **Bring back.** A manual workaround is poor justification. | R:299 |
| **T-7962** Crossovers fit where the player can fit them **[B]** | Merged into crossover work that left short-piece cases unresolved. | Avoid kilometre-long detours where a crossover physically fits. | **Bring back.** Several concrete saved lines remain. | R:268 |
| **T-7338** No room at one end keeps the other end's crossover **[B]** | Rare configuration. Deferred until a player encounters it. | Constructing a station need not stop a running line. | **Bring back.** The current all-or-nothing behavior remains. | R:569 |
| **T-7730** Construct doesn't charge for a crossover that stops the line | Rare four-track layout with automatic crossovers disabled. | Avoid paying for construction that stops service. | **Bring back.** Consequence is serious even if uncommon. Verify first. | R:612 |
| **T-6287** The same intercity network always shows the same profit **[B]** | Folded into fare tests that cover related behavior. | Undoing an edit restores predictable earnings. | **Bring back as an investigation.** The original profit claim remains unproved. | R:656 |
| **T-7846** Expand all leaves room for the next station | Rare layout. Player can expand stations manually. | Expand all succeeds whenever both stations can fit. | **Bring back.** The button should make sensible choices. | R:449 |
| **T-7771** Passing tracks priced, then refused, at one station | One station among 4,708. No money lost. | A displayed construction price means the construction is possible. | **Bring back.** Confirmed misleading behavior. | R:615 |

### Save compatibility, performance and everyday play

| ID and title | Why closed, under 15 words | Player gain | My view | Source |
|---|---|---|---|---|
| **T-7554** Two old lines still stop after converting | One remaining line named on the card. Search would cost time. | An existing player's line continues running after upgrading. | **Bring back.** Preserve the remaining C06 L415 case. | R:444 |
| **T-7512** The slowest 0.4 saves convert in under two minutes | Conversion takes minutes but happens only once. | Large old games open sooner and seem less likely to have frozen. | **Bring back, low priority.** New measurements identify expensive work. | R:300 |
| **T-7184** Deleting a long track on a big save doesn't hang | Reporter save missing. Other deletes took one to six seconds. | More responsive deletion on big networks. | **Bring back.** Six seconds is already noticeable, even without a hang. | R:290 |
| **T-7416** New York's A uses the passing track at Fulton St | One station in old saves. Player can change the platform. | Locals use the correct platform without manual intervention. | **Bring back.** A valid solution was demonstrated. | R:302 |
| **T-7594** Deleting a line beside passing tracks settles the others immediately | Few seconds' difference, rare layout, shared edit code. | Remaining journeys and waits agree before and after reloading. | **Bring back for verification.** Reload-dependent timings undermine trust. | R:450 |
| **T-1937** Departure spacing ignores flat crossings | Occasional simultaneous arrivals and no reports. | Trains coordinate at crossings and wait less often. | **Bring back.** The missing position information is still visible in code. | R:673 |
| **T-1503** Superholiday rush on networks past 8,000 stations | Only affects exceptionally large networks on holiday rush days. | Holiday demand behaves consistently as a network grows. | **Bring back.** A real size limit remains. | R:650 |
| **T-7925** Old saves don't keep extra memory after opening | Larger route searches happen once and prevent false failures. | Less memory pressure and fewer failures on large conversions. | **Bring back.** Measured retained increases are substantial. | R:439 |
| **T-7417** Loading a 0.4 save picks its passing platforms twice | Correct final result. About 28 seconds on one huge save. | Faster conversion with fewer repeated decisions. | **Bring back with T-7512.** Simplify the conversion model. | R:301 |
| **T-7236** Construct and New line show up at the click | About 0.2–0.4 seconds on the big save. | Immediate feedback after common building actions. | **Bring back.** A busy-line construction was never measured. | R:298 |

### Smaller improvements and unresolved reports

| ID and title | Why closed, under 15 words | Player gain | My view | Source |
|---|---|---|---|---|
| **T-7127** Figures vanish and panel error after a trip update | Two isolated reports before a related fix. No saves. | Reliable panels and visible trip figures. | **Bring back awaiting evidence.** The specific panel error remains unexplained. | R:291 |
| **T-7171** Trains vanish when a timetable is set | One older beta report. Timetable code changed subsequently. | Confidence that setting a timetable preserves trains. | **Bring back awaiting evidence.** Related fixes may already cover it. | R:243 |
| **T-7855** A line swells where its two tracks close in | One location, seven extra pixels, possible changes elsewhere. | Consistent line widths when zooming and inspecting track. | **Bring back at P4.** The defect was visibly measured. | R:369 |
| **T-7659** Passing tracks button also joins loose outer tracks | Only two stations had room to join. | Existing track becomes useful without demolition and rebuilding. | **Bring back at P4.** Two actual usable locations exist. | R:613 |
| **T-2498** Diagram water time | Experimental diagram, disabled by default, no reports. | Quicker diagram updates after moving stations on large maps. | **Bring back at P4.** Several seconds matter to diagram users. | R:662 |
| **T-7874** Undo's instant preview shows the track as it was | Temporary missing track. Previous solution copied data on every edit. | Restored track appears immediately after Undo. | **Bring back at P4.** The visual issue was reproduced. | R:505 |
| **T-6538** Trains move smoothly on trips that run for days | About 1.4 pixels at maximum zoom after three days. | Smooth train movement even on very long journeys. | **Bring back at P4.** Small but visible, with a known cause. | R:661 |

### What the current code says about those 27

The following are the checks behind my recommendations. Where the code only supports a possibility, I have said so.

| Tasks | Current evidence |
|---|---|
| T-6352 | `trainworld/app/src/map/trainGuard.ts:6-13,51-53,133-155` keeps drawing delays. `trainworld/sim/src/track/wasm/service.rs:137-161,267` exposes timetable information separately. The distinction remains. |
| T-7967 | `trainworld/app/src/game/demand.ts:169-186,334`, `trainworld/app/src/workers/demandSums.ts:675-694` and `trainworld/app/src/game/corridorFigures.ts:54-55` still use shared scaling factors. |
| T-7769 | `trainworld/notes/T-7751-count-l3-result.md:5-13` measured 29 lines gaining over 20 seconds, 27 turning past their last stop. `trainworld/notes/T-7751-count-l3.md:9-15` explains why further work was dropped. `trainworld/sim/src/track/wasm/turns.rs:1129-1174` distinguishes fixing broken routes from finding better ones. T:546-548 already holds related automatic detour work. |
| T-7420 | `trainworld/sim/src/track/platgoal.rs:223-231` explicitly restricts which lines count. `trainworld/sim/src/track/passing.rs:342-351` collects the outward edge users. Return users are separately available in `trainworld/sim/src/track/net/paths.rs:569-578`. |
| T-7962 | `trainworld/sim/src/track/net/propose.rs:244-277` and `trainworld/sim/src/track/net/xo_room.rs:272-356` still determine room around the particular track or join. `trainworld/notes/T-7751-count-l3-result.md:172-174` records three remaining examples. |
| T-7338 | `trainworld/sim/src/track/wasm/turns.rs:1149-1174` still rolls back the attempted crossovers when the whole route does not close. `trainworld/notes/T-8013-plan.md:26` identifies this exact case. |
| T-7730 | `trainworld/sim/src/track/wasm/links.rs:163-192,238-279,289-340` handles construction and replacement crossovers. `trainworld/notes/T-8078-plan.md:16` explicitly leaves automatic-off cases. I cannot confirm the precise four-track reproduction from reading alone. |
| T-6287 | `trainworld/notes/T-6581-check.md:3` says the profit problem is covered. However, `trainworld/checks/t3925-restart-solve.mjs:136-176` compares boardings. `trainworld/app/src/workers/lineFaresSave.test.ts:73-77` tests fare restoration. Neither establishes equal profit after the reported sequence. R:514 records an important related fix, so this may already be resolved. |
| T-7846 | `trainworld/sim/src/track/wasm/stations.rs:1518-1561,1847-1852` still processes individual platform lengthening decisions. The original improvement explicitly left this follow-up at R:528. |
| T-7771 | `trainworld/sim/src/track/wasm/upgrades.rs:161-185` trials single-track construction but uses a separate quote for other stations. `trainworld/sim/src/track/passing.rs:74-98` contains separate quotation and construction paths. The real refusal is documented in `trainworld/notes/T-7667.md:59-63`. |
| T-7554 | `trainworld/notes/old-saves-0.5.md:39-41` distinguishes the outstanding line from the repaired lines. `trainworld/notes/T-7554.md:113-116` records the decision. Search limits remain in `trainworld/sim/src/track/params.rs:1137` and `trainworld/sim/src/track/net/cycle.rs:1450-1496`. I would verify the save again first. |
| T-7512, T-7417 | `trainworld/notes/T-8196.md:43-52` measured 251 seconds of passing-track work in the Korea conversion. `trainworld/sim/src/track/world/load.rs:300`, `trainworld/sim/src/track/passing.rs:88-98,228-327` and `trainworld/sim/src/track/wasm/saves.rs:367-371` retain separate conversion and later platform selection work. The measurement is a native test, not a browser timing. |
| T-7184 | `trainworld/notes/T-7184-diagnosis.md:26-28` identifies the expensive work. `trainworld/sim/src/track/wasm/links.rs:661,770` still has separate removal reporting and deletion operations. I cannot establish that the original hang persists. |
| T-7416 | `trainworld/notes/T-7416.md:27-33` demonstrates the valid alternative. `trainworld/sim/src/track/wasm/saves.rs:116-132` still rejects a changed route when its ordered track pieces differ. |
| T-7594 | `trainworld/sim/src/track/wasm/lines.rs:878-885` removes the line. `trainworld/sim/src/track/capacity.rs:1518-1541,1616-1622,1678-1681` updates selected resources. The earlier diagnosis is plausible, but I cannot prove the exact stale result without running the scene. |
| T-1937 | `trainworld/sim/src/track/capacity.rs:620-627` assigns the other crossing route an `at` value of zero. `trainworld/sim/src/track/spacing.rs:527-577` uses crossing timing when arranging services. |
| T-1503 | `trainworld/sim/src/demand/intercity/costs.rs:239-241` sets the 256 MB threshold. `trainworld/sim/src/demand/intercity/pass.rs:184-190` still applies the station-count-squared test. |
| T-7925 | `trainworld/notes/T-7925.md:19-26,35-36` measures the memory difference, including 10–15% more settled memory. `trainworld/sim/src/track/params.rs:1137` retains the larger search limit. Reducing route correctness would be a bad trade. |
| T-7236 | `trainworld/app/src/workers/clockEdits.ts:369-382,418` handles these actions. `trainworld/sim/src/track/wasm/links.rs:163-184` shows the construction work. The measurements and missing busy-line test are recorded in `artifacts/trainworld/review/fix-study-2026-12-27/decisions.md:22`. |
| T-7127 | `trainworld/app/src/workers/demandClientCores.ts:242` and `trainworld/app/src/workers/demandClientPublish.ts:422` show the later missing-data protection. R:772 describes it. The separate panel exception is still uncertain. |
| T-7171 | `trainworld/sim/src/track/wasm/service.rs:137-161` explicitly handles running lines with no timed trains. R:39,1370 document subsequent switchback and timetable fixes. The original report may be obsolete. |
| T-7855 | `trainworld/notes/T-7855-plan.md:12-28` identifies the measured separation. `trainworld/sim/src/track/places/bundle.rs:577-608` and `trainworld/app/src/map/linePlace.ts:50,99-111` retain bundle thresholds and interpolated positions. |
| T-7659 | `trainworld/sim/src/track/passing.rs:80-98` constructs additional tracks. `trainworld/notes/T-7659-plan.md:30-37` describes the missing existing-track case. `trainworld/notes/T-7667.md:40-45` records the survey. |
| T-2498 | `trainworld/app/src/workers/diagram.worker.ts:158-169,237-242,262-266` caches water using the graph and frame. Changes to the graph can still invalidate the result. `trainworld/app/src/diagram/waterReal.ts:540` is the calculation. The old timing needs remeasurement. |
| T-7874 | `trainworld/notes/T-7874.md:8-17` records a reproduced missing piece. `trainworld/app/src/map/lineAhead.ts:387-407` still compares old and new buffers for Undo. The duration of the missing piece was never measured. |
| T-6538 | `trainworld/app/src/main.ts:1203-1208` explicitly accounts for elapsed-time precision loss. The underlying limitation remains acknowledged in current code. |

## 4. Group D tasks I would leave closed

These are the other **44** agent decisions. Several are entirely reasonable closures. Others describe real issues that I judge to have no demonstrated player benefit yet.

### Game behavior and appearance

| ID and title | Why closed, under 15 words | Potential player gain | My view | Source |
|---|---|---|---|---|
| T-7524 Drawn crossovers that are not real track are counted | Conversion would disturb 39 running lines to tidy a mark. | Clearer old crossover representation. | Leave closed. Changing working routes would hurt more. | R:55 |
| T-7241 A reached city's bare copy gets the quick path too | Neither measured save reached the relevant state. | Earlier city figures. | Leave closed. No observed delay from this path. | R:166 |
| T-7644 Editing mid-crossover track updates its level crossings | Requires rare imported layout. Only sighting had another cause. | Correct crossing marks after edits. | Leave closed for now. The claimed player case was disproved. | R:190 |
| T-8066 Points hold while an only line's end is moved | Half-second internal state. Next leaderboard send corrects it. | Avoid a temporary incorrect leaderboard entry. | Leave closed. The visible score already holds. | R:208 |
| T-7734 Drop the plainer drawing fallback for lines | Fallback may still help players with missing track. | No direct gain. | Leave closed. Keep the fallback. | R:242 |
| T-8058 Shorter waits between rounds of a save's first calculation | Removing waits makes map clicks take much longer. | Roughly three seconds faster loading. | Leave closed. Interactive loading is more valuable. | R:249 |
| T-7792 One-way platform lines are rebuilt only by edits near them | Whole edits already fast. Worst case never measured. | Possibly quicker editing. | Leave closed for now. No demonstrated delay attributable to this. | R:297 |
| T-7917 Drawing track with a move open stays fast | Extra trial costs milliseconds. Skipping it hides real conflicts. | Slightly faster hover. | Leave closed. Correct previews matter more. | R:371 |
| T-7287 Old saves' last node stations become part of the track | No observed problem. Conversion could move old platforms. | More consistent internal station data. | Leave closed. Existing games work. | R:443 |
| T-7418 Branch from a station whose platform splits over a fork | Drawing from the arm works. Related refusal intentionally retained. | Another place to start a branch. | Leave closed. Consistent with Anita's nearby refusal decision. | R:445 |
| T-6615 Three station refusals say why | Normal tools already avoid the three refusal paths. | Clearer errors. | Leave closed. No reachable ordinary example established. | R:447 |
| T-7770 Crossovers end on a station's rail where it lies | Only seen in artificial test track. | More accurate crossover placement. | Leave closed. No real layout demonstrated. | R:614 |
| T-873 Train empties fully mid-line | One October observation, never measured again. | More credible boarding figures. | Leave closed. Evidence is too old to establish a present fault. | R:631 |
| T-321 Local time across offsets | Nobody expected to notice midnight accounting differences. | More locally accurate daily totals. | Leave closed. No demonstrated gameplay effect. | R:636 |
| T-563 Fit a planned city's own curve | Country-level census fitting already covers most variation. | More individual travel distances. | Leave closed. No remaining city error demonstrated. | R:637 |
| T-5994 Outings across a zone line drawn by the local code | Small theme-park staff double count requires a market rebuild. | Slightly more accurate demand. | Leave closed. No visible example or meaningful measured effect. | R:645 |
| T-3993 Group homes by bus line stretch | Limited remaining speed gain. Riders would shift 1–2%. | Possibly faster calculations. | Leave closed. Uncertain benefit and changed passenger figures. | R:646 |
| T-5692 Rebuild after a crash skips that stretch's money | At most 250 milliseconds of play lost. | More precise recovery accounting. | Leave closed. Fares and costs are both affected equally. | R:648 |
| T-6005 Faster exp in the zone-opening draws | Saves 0.2 seconds and slightly changes all figures. | Slightly faster loading. | Leave closed. Poor trade for altered results. | R:651 |
| T-755 No ramp room at Lake Hamana | Old script finding. Shorter ramps now supported. | Build track in two locations. | Leave closed. Historical reproduction is unreliable now. | R:672 |
| T-6626 Korea day 1737 loads with a 3 mm track gap | Four microscopic gaps in one old test save. | Geometrically exact track. | Leave closed. No player could see this. | R:675 |
| T-7655 Lines set by train count also wait at their ends | Whole-minute waits cost 4% of trains on average. | More express overtaking opportunities. | Leave closed. Significant service penalty for uncertain benefit. | R:682 |
| T-7568 A copied line gets its headway back once trains fit | Needs a sub-second race. Later clicks yield the same result. | More predictable copied service. | Leave closed. No distinct lasting player outcome established. | R:767 |
| T-7461 Redraw 4b1, Traffic's places hold each line's width | Measured coverage effectively unchanged. | Possibly clearer traffic drawing. | Leave closed. Measurements show no benefit. | R:846 |

T-7792 is **on the edge**. The broad work is real in `trainworld/sim/src/track/net/paths.rs:569-578`. I would reconsider it alongside an actual slow save with many one-way platforms, without introducing another index purely to optimize an unmeasured case.

T-7655 is an important classification distinction. Anita asked, “do you think its worth it?” The orchestrator decided against it. That is D, even though I agree with the decision. See Q:3063.

### Internal work, tools and checks

| ID and title | Why closed, under 15 words | Potential player gain | My view | Source |
|---|---|---|---|---|
| T-6606 Passing tracks and four new layouts join the edit table | Existing tests cover almost all cases. | Indirect confidence in edits. | Leave closed. No identified missing player behavior. | R:128 |
| T-8040 The cloud guard mistakes folder names in text for calls | Proposed change could allow real cloud calls through. | None directly. | Leave closed. Preserve the protection. | R:131 |
| T-7754 A charge is split between regions where it is booked | Simplification would misbook quick edits. | No observed gain. | Leave closed. The proposed change creates an error. | R:188 |
| T-7756 A line's boardings are stored one way | Eight remaining readers give correct answers. | None currently. | Leave closed. Revisit when changing boarding storage. | R:189 |
| T-6693 Code and game data reach master only under landing.lock | Existing lock works. Stronger guard would block legitimate commits. | Indirect release reliability. | Leave closed. No observed failure. | R:289 |
| T-5765 Gemini workers run inside agy's sandbox | No accident found that this would have prevented. | Indirect development safety. | Leave closed in this player review. Separate engineering judgment applies. | R:292 |
| T-6690 Test edits settle their services as the game does | About an hour of test upkeep. | Indirect regression protection. | Leave closed. No current failure. | R:294 |
| T-8037 Split tools/agent_cargo.py into pool, gates, tests, and handlers | Moves code in a widely used tool. | None directly. | Leave closed. Organizational cleanup alone. | R:295 |
| T-8036 Unify three worker runners into shared tools/worker_runner.py | Keeping the old runner removes most expected savings. | None directly. | Leave closed. Risk outweighs remaining savings. | R:296 |
| T-8029 Split LineInspector and break inspector circular imports | Existing import loop has caused no incident. | None currently. | Leave closed. No demonstrated behavior change. | R:335 |
| T-8030 Extract and unit-test LinesTab drag and group planner | Few application lines saved. More test code. | Indirect confidence in dragging. | Leave closed. No identified fault. | R:341 |
| T-7803 Old saves are converted by a frozen copy | Risky cleanup affecting every old save. | None directly. | Leave closed. No existing conversion bug requires it. | R:451 |
| T-7897 Train fill needs no texture per line sample | No measured performance gain. | Possibly lower graphics usage. | Leave closed. Benefit unmeasured. | R:452 |
| T-7808 Island station pairs are found by one function | Two searches differ deliberately. | None directly. | Leave closed. Different questions can require different searches. | R:453 |
| T-7755 One list of which station can take which upgrade | Existing lists agree. No known fault. | More consistent upgrade availability. | Leave closed. No current discrepancy. | R:454 |
| T-6929 Landing lock waits only for jobs using the landed files | Most rebuilds would still hold the lock. | None directly. | Leave closed. It would seldom help builders either. | R:583 |
| T-6749 Landing two tasks checks each task's own report | Existing check reads goals. Combined task trees are rare. | Indirect review protection. | Leave closed. No identified missed defect. | R:638 |
| T-6745 Workers read held saves in place | Documented copied-save workflow works. | None directly. | Leave closed. Existing workflow is adequate. | R:639 |
| T-6691 Expected numbers worked out from their constant | Test maintenance only, about 90 minutes. | None directly. | Leave closed. No demonstrated gain. | R:641 |
| T-5873 Edit bench's ghost trail reads the drawn ghost | Both compared builds already use the same measurement. | Indirect benchmark accuracy. | Leave closed. Comparison remains valid for its purpose. | R:667 |

## 5. Group B — where all 57 merged tasks went

A merge deserves a second look when the receiving task closes. In this sample, a number of receiving tasks finished a narrower goal.

### Merged work that was lost, narrowed or remains uncertain

The first four are already included in my bring-back count.

| ID and title | Receiving task | Why closed, under 15 words | Player gain and my view | Evidence |
|---|---|---|---|---|
| **T-7962** Crossovers fit where the player can fit them | T-7751 | Parent closed with short-piece refusals remaining. | **Bring back.** Avoid real detours. | R:268,141 |
| **T-7338** No room at one end keeps the other end's crossover | T-7751 | Parent explicitly postponed this until a player reported it. | **Bring back.** Preserve running lines. | R:569,141 |
| **T-7769** Trains stop running past a line's last station needlessly | T-7751 | Further automatic offers were dropped after three successful scenes. | **Bring back.** Keep the reported unnecessary turns under T-7850 if appropriate. | R:570,141, T:546-548 |
| **T-6287** The same intercity network always shows the same profit | T-6581 | Parent accepted related rider and fare tests. | **Bring back for verification.** Players need predictable profit after Undo. | R:656,239 |
| T-7406 A running line gets the junction crossover when quicker | T-7751 | Parent dropped further offers after measuring current edits. | Leave closed separately. The relevant gain belongs with T-7769 and T-7850. Exact junction coverage is uncertain. | R:571,141 |
| T-7168 Doubling a single main line beside a double platform | T-7434 | Parent addressed overlapping track. Automatic joining had been declined. | Leave closed. Anita left this joining choice to the player. The original bottleneck is not fully disproved. | R:567,479 |
| T-6596 Tokyo loads and edits within 20% of v0.4.7 | T-7519 | Parent explicitly skipped the promised old-version comparison. | Leave closed as a separate task. A comparison alone does not speed up play. Record that P2 lacks this evidence. | R:670,315 |
| T-7523 Lines don't pass through each other as a bundle opens | T-7529 | Parent dropped when Anita accepted the drawing. | Leave closed. Respect her visual acceptance. | R:840,820 |
| T-5791 Real-network test saves live in data/built | T-7424 → T-7592 | Tests were retired instead of moving the files. | Leave closed. No player benefit from relocating unused test inputs. | R:655,263,170 |
| T-6698 New trees reuse the seeded Rust build cache | T-6521 → T-7775 | Parent measured faster builds without proving first-build cache reuse. | Leave closed. Builder-only saving, and the broader result improved. | R:653,266,229 |

Supporting evidence for these distinctions:

- `trainworld/notes/T-7751-count-l3.md:36-47,76-82` separates the dropped offers and T-7338 from the completed work.
- `trainworld/notes/T-7751.md:183-194` preserves the original requirements for T-7406, T-7769 and T-7338.
- `trainworld/notes/track-overview.md:51-56` records Anita's decision about joining when doubling.
- `trainworld/notes/T-7519.md:11` explicitly says the 0.4.7.4 comparison was skipped.
- `trainworld/pipeline/realnet.py:18` still names the working-directory output, while R:170 confirms retirement of the relevant New York tests.
- `trainworld/notes/merged-tasks-2026-12-27.md:35-38` preserves the first-build cache concern.

### All other merged tasks

| Original task IDs | Receiving task | Status and coverage | Source |
|---|---|---|---|
| T-7560 | T-8085 | Closed. Memory sources documented and 80 MB saved in the worker. Separate graphics savings remain possible. | R:77,63 |
| T-7669 | T-8065 → T-8165 | Parent closed. Explicitly restored as an open task. | R:205,17, T:550-551 |
| T-4918 | T-5059 | Open, country rebuild work. | R:255, T:481 |
| T-7244 | T-7229 | Open. Remaining crossover work retained, wider change declined. | R:258, T:65 |
| T-7676 | T-7678 | Closed. Bus preview and station destination covered. | R:261,177 |
| T-4336 | T-7883 | Closed. Cable-car stages landed. | R:262,56 |
| T-7424, T-7410 | T-7592 | Closed. The affected real-New-York tests were retired. | R:263-264,170 |
| T-6608 | T-7715 | Closed. Both empty delete-list forms supported. | R:265,227 |
| T-6521 | T-7775 | Closed. Median rebuild improved from 7.9 to 2.8 minutes. | R:266,229 |
| T-7682 | T-7549 | Open. Three Hong Kong light rail routes explicitly retained. | R:267, T:334-336 |
| T-7556 | T-7781 | Closed. Hover and click paths unified. Specific Shift cases have supporting notes. | R:269,180 |
| T-3821 | T-7596 | Open. Backup storage is being addressed through expiry and capacity. Difference compression itself is unconfirmed. | R:270, T:417-419 |
| T-507 | T-3764 | Open. African data sources at rebuild. | R:279, T:41 |
| T-506 | T-1344 | Open. Brazilian hospital data retained. School half judged unnecessary. | R:280, T:559 |
| T-505 | T-315 | Open. Institution enrolment retained. | R:281, T:523 |
| T-7077 | T-7075 | Open. Hotel-to-attraction trip work retained. | R:282, T:514 |
| T-7158 | T-7201 | Open. Closed and inaccessible attractions retained. | R:283, T:31 |
| T-932, T-5549 | T-7559 | Open. Border checks and adjustment goals retained. | R:284-285, T:467 |
| T-2201 | T-7999 | Closed. Maglev implemented. | R:380,148 |
| T-7833, T-7884 | T-7782 | Closed. Waypoint storage and placement covered. | R:448,491,413 |
| T-6833 | T-6838 | Closed. The named check produced no error. | R:558,316 |
| T-6874 | T-6873 | Open. Station/platform work retained. | R:559, T:324 |
| T-7591 | T-7549 | Open. Rebuilt network coverage retained. | R:560, T:334-336 |
| T-7558, T-7445 | T-7681 | Closed. Detours identified on the line. Automatic shortening remains T-7850. | R:561-562,525, T:546-548 |
| T-7570 | T-7469 | Closed. Stopped lines named on the update card. | R:563,116 |
| T-7189, T-7747 | T-7302 | Closed. Old drawing removed and three reported gaps checked. | R:564-565,137 |
| T-7793 | T-7556 → T-7781 | Closed. Shift hover included in merged work. | R:566,269,180 |
| T-7388 | T-7760 → T-7953 | Closed. The actual double-click behavior landed separately. | R:568,387,421 |
| T-6903, T-6898 | T-7751 → T-8116 | Closed. Terminal notice and underlying refusal handling covered. | R:572-573,159 |
| T-3346 | T-4242, T-3219 | Core timetables complete. Weekend work remains open. Single-track meetings were separately requested. | R:621, T:109 |
| T-3255 | T-7591 → T-7549 | Open. Rebuild work retained. | R:654,560, T:334-336 |
| T-6101 | T-7581 | Open. Upkeep belongs to the new modes plan. Exact eventual treatment uncertain. | R:657, T:188 |
| T-6065, T-7540, T-7539, T-7538, T-7537, T-7535, T-7534, T-7533, T-7532 | T-7531 → T-7528 | Closed. Nine checks repaired and the remaining touch fault fixed. | R:848-856,842,841 |

Some especially useful confirmations:

- T-7189 really was checked. `trainworld/notes/T-7302.md:45-47` reports no drawn gaps on all three Helsinki saves.
- T-6833's check is specifically mentioned in `trainworld/notes/T-6838.md:39`.
- T-7884 is explicitly incorporated in `trainworld/notes/T-7782-plan.md:16,41,88`.
- T-6898's refusal handling is visible in `trainworld/sim/src/track/wasm/crossovers.rs:343-351`.
- T-7560's memory accounting is documented in `trainworld/notes/T-8085.md:1,11-27`. I count its investigation goal as covered. I would not claim every possible graphics optimization was implemented.

## 6. Group C — the 33 Anita herself dropped

I would leave these decisions alone unless Anita changes her mind.

| Task IDs | Anita's decision or recorded attribution | Evidence |
|---|---|---|
| T-8198 | “no different road back, too much work” | Q:3617, R:4 |
| T-3070 | “ok, leave out” | Q:3601, R:5 |
| T-3854 | “drop this entirely” | Q:3604, R:6 |
| T-3855 | “ok, close it” | Q:3602, R:7 |
| T-8163 | “waypoint: no.... it goes where you click...” | Q:3522, R:85 |
| T-7838 | “if this turns out hard to do without sacrificing calculation time, we dont have to do it.” | `trainworld/notes/T-7838-plan4.md:3-5`, R:130 |
| T-7311, T-7231 | “ok yes lets do neat.” | R:259-260 |
| T-5644 | “yeah can drop tags.” | R:271 |
| T-5767 | “ok sg can leave it” unless a build crashes or exceeds two hours. | `trainworld/notes/archive/handoff-world-to-2026-12-09-0800.md:95`, R:287 |
| T-8005 | “it can just charge them money to be consistent” | Q:3328, R:370 |
| T-7976 | “ok cool, lets drop and add rule” | Q:3297, R:401 |
| T-7497 | “this is for like 2 stops really close together right? sure.” | Q:3254, R:473 |
| T-7107, T-7446, T-7498, T-7506, T-7405 | “ok can drop those 5 and fold those 16” | Q:3162, R:553-557 |
| T-6280 | “fix for wrong waiting times: drop” | Q:3129, R:606 |
| T-1345 | “drop” | Q:3091, R:622 |
| T-6946 | “drop” | Q:3090, R:623 |
| T-6807, T-6805, T-6804, T-3550 | Archive attributes “good enough as it is” to Anita on edit speed. | R:664-666,669 |
| T-7714 | “no i dont want that card.” | Q:3029, R:704 |
| T-7651 | “it seems not worth it?” | Q:3001, R:722 |
| T-7571 | Archive says “Dropped on Anita's word” after a fresh copy felt fine. | R:801 |
| T-7527, T-7467, T-7451, T-7529 | Archive records “no more work on the line drawing, 8800 looks fine, ship what we have.” | R:817-820 |
| T-7432 | “drop the platform change thing yeah” | Q:2726, R:936 |

**Uncertainty:** I found archive attribution rather than an independently matching ask-log answer for some of the edit-speed decisions, T-7571 and the four line-drawing decisions. T-7651 is also a softer answer than an explicit instruction to drop. I counted it as C because the ask was directly about that choice and the recorded outcome followed her answer.

Conversely, T-7512 remains D. Anita said conversion was “not that big of an issue cuz it only happens once,” but the later decision to close it was explicitly left to the reviewer. See R:300 and `artifacts/trainworld/review/fix-study-2026-12-27/decisions.md:20`.

## 7. Complete classification of A and E

For auditability, these are the remaining 143 entries by exact input line number. Together with the B, C and D tables above, every input row has one classification.

All numbers in this table refer to `artifacts/trainworld/scratch/orchestrator/closed-without-code.txt`.

| Day | A — done or fixed | E — answered, retired or duplicate |
|---|---|---|
| Dec 22 | 295-296, 298, 300 | 297 |
| Dec 23 | 281 | 282 excluded from E, 292-294 |
| Dec 24 | 192, 202-208, 211, 213, 218, 221-222, 225, 227, 236, 238, 241, 246, 249, 252, 255-256, 260-262, 264, 266-268, 270, 272 | 197-198, 210, 212, 220, 230, 237, 257, 259, 263, 269, 271, 273 |
| Dec 25 | 167-168 | — |
| Dec 26 | 134-137, 139, 152, 154-160, 163-164 | 143, 153, 162 |
| Dec 27 | 45-51, 54, 57-58, 81, 98-108, 110-111, 114-123, 125-126 | 44, 73, 83, 88, 113, 124, 130, 132 |
| Dec 28 | 15, 17, 20-22, 26, 29, 31-32, 36-39, 42 | 16, 27, 30 |
| Dec 29 | 7-9, 13 | 5-6, 11, 14 |

S:282 is T-7461, classified D and listed in the leave-closed table.

A few borderline classifications are worth explaining.

- **T-8196, S:14:** E. Its requested diagnosis was completed. I restored the underlying conversion performance concern through T-7512 instead.
- **T-8243, S:6, and T-7889, S:143:** E. Pictures disproved the claimed visible gaps.
- **T-7718, S:11:** E. Duplicate of the still-open T-7193 at T:217-219.
- **T-8051, S:107:** A. The reported action works on current master through T-7960, although loading already-damaged old routes is a narrower unresolved question. See R:321,396.
- **T-8078, S:37:** A. The main correction landed. Its discarded additional warning overlaps the retained T-7730 concern. See R:192.

## 8. What I would change about closing tasks

The problem is concentrated in a few recurring judgments.

| Previous reasoning | Recommended decision |
|---|---|
| Only one player encountered it. | Keep it if the player experienced a real problem. |
| The player can work around it. | Keep it if the workaround is an unnecessary burden. |
| It only happens once per save. | Judge the actual time, loss or confusion involved. |
| The proposed fix is complicated. | Drop the proposed fix. Keep the desired behavior. |
| Nobody reported it. | A demonstrated visible problem is enough. |
| It was merged into a larger task. | Check whether the original player outcome survived before closing the larger task. |
| It is too small to prioritize. | Put it at P4. |

I would not introduce a new review stage, automated closure guard or separate backlog. The existing board can hold these tasks.

For the conversions and platform problems in particular, retaining a task should not authorize more repair passes. Choosing the same platform twice, reconstructing station usage from an incomplete direction, and independently guessing whether a priced construction will succeed are all reasons to reconsider the underlying model.

**My recommendation is to bring back 27 tasks — 23 discretionary closures and four uncovered merges.** Several can share an existing task, particularly T-7417 with T-7512 and T-7769 with T-7850. That count is of original player problems worth retaining, not necessarily 27 additional board rows.

VERDICT: FAIL - redo simpler: keep player-visible problems at P4, store or decide each fact once, and close tasks when the player outcome is covered or Anita declines it.
