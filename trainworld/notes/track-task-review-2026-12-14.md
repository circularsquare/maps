## For Anita

There are 62 track and station tasks. 52 are open and 10 sit on the someday list. I'd keep 42 (40 open, 2 someday), close 12, merge 5 and ask you about 3.
Most of the ones to keep are bugs or requests that you or a player raised. Six bugs were found by reading the code and nobody has shown them in the game yet (T-6481, T-6482, T-6485, T-6486, T-6487, T-6488). I checked the last four in today's code and the faults are there. Each should start with a test that shows the bug.

**Close**
- Extending track near a station is wonky (T-6304): the parts it was split into are done, and what's left has its own tasks.
- Joining up old added tracks when a save loads (T-6494): only 4 places in 53 saves. Players can draw the join, and gaps that cause trouble will be marked on the map.
- Passing tracks growing over blueprint track (T-6493): nobody asked, and you can construct that stretch first.
- Four tracks meeting two pairs, with a wrong one-way message (T-5499): from a test on 12-05. The joining rules have been rewritten since, and that game wasn't saved.
- Lines swapping sides where they reverse (T-6432): a false alarm from our own check, which has since been replaced.
- Hunting for more "Track alignment error" refusals (T-4163): I found no player report of one, and the known cause is fixed.
- A debug view for gaps between streets (T-3036): half a day for a tool only we would use. Most of the street ends we checked really do stop there.
- Wider curves when dragging a track point (T-1948): only matters to trains faster than about 250 km/h.
- Someday list: dragging a bridge over water (T-668), another curve shape for tight clicks (T-430), stations moving a ramp on a curve (T-623), the station preview jumping on overlapping lines (T-702). All are from October with no player reports I could find, and the code behind the last two has changed a lot since.

**Merge**
- Saying why a one-way station can't be a stop (T-6139) goes into marking where a line can't turn back (T-6517).
- Wrong "build a terminal" advice (T-6235) goes into the terminal redesign (T-5456).
- Constructing a whole stretch at once (T-248) goes into constructing the selected blueprints (T-6172).
- Two old bridge refusals (T-666, T-914) go into a third (T-755): check all three again now that ramps can be shorter.

**Ask you**
- Shorter curves beside stations (T-6234): do you still want a setting? Lowering the track's speed limit already shortens them. I'd close it.
- Two high-speed lines side by side, zoomed out (T-6176): do they still look too thin? They are under 1 pixel narrower than a single line. I'd close it if they look fine.
- A cost for demolishing buildings (T-3860): still want it? It came from your old list of player suggestions, and I found no other request. I'd close it.

**New things for players**
You're right about the two biggest: high-speed and normal track as one bundle with shared stations (T-6318), and one line using several terminal platforms in turn (T-5456). Neither has a design yet. I'd add two more:
- The map marks where a broken line's track is missing, with a "Show where" button (T-6515, T-6516, T-6517). The first part is being built.
- A loop at the end of a line can run both ways around (T-5723).
Two big ones are on hold: bezier track (T-3692) and track across the 180th meridian (T-4248).
Smaller: a button for platforms on the two outer tracks (T-6316, finished but not in the game yet), stations over part built and part blueprint track (T-6362, the same), stations where tracks split apart (T-6492), adding a point anywhere on track (T-6533), constructing only selected blueprints (T-6172), typing track and platform counts (T-6450), ramps right beside a station (T-6534), tram stops across two kinds of tram track (T-6497), passing tracks that come with their crossovers (T-6195), and a list of lines that got longer when an old save was converted (T-6366).

## Detail

Read only, master at 49ec174a7, 12-14 about 13:30. No build, test or game was run. "Code" means I read the fault in master today; "plan" means the task's own plan or check note
traced it and I did not re-trace it. Player counts: 696 in-game reports (board/requests.json) and the Discord exports on disk, searched by English keyword, so other-language
reports can be missed. "Guess" marks reach nobody measured. Minutes are the task's or plan's estimate; where there is none, the median finished track task took 26 agent minutes
(363 tasks in notes/agent-tokens.jsonl, middle half 11 to 53).

| Group | Keep | Close | Merge | Ask | Total |
|---|---|---|---|---|---|
| P1 to P3 (open) | 40 | 8 | 2 | 2 | 52 |
| P4 (someday) | 2 | 4 | 3 | 1 | 10 |
| All | 42 | 12 | 5 | 3 | 62 |

### P1

| Task | Real? | Worth it | Verdict |
|---|---|---|---|
| T-6476 drawing extends the clicked track | Shown: her Nisu save, and ten earlier one-case fixes (repeats.md) | Wrong track laid on an ordinary draw. 70 min, ends the family | Keep |
| T-6481 start moved off a platform stays on the clicked track | Plan: second half of T-6476, the `branch_end` slide. Not shown alone | Without it, doubles started close to a platform can still join the wrong track. 45 min | Keep |

### P2, track-drawing

| Task | Real? | Worth it | Verdict |
|---|---|---|---|
| T-6479 ghost from a station's loose end is slow | Shown: her twice on 12-14 ("still pretty laggy"). T-6501's plan checked that T-6501 does not remove the wait | Every extension from a station whose platforms spread the tracks | Keep, after T-6501 |
| T-6495 lines pushed apart, never pulled together | Shown: her Guro and Onsu pictures, traced in the plan | Wide stations at medium zoom. Two landings | Keep |
| T-6533 add a point where you click | Her ask, from players | Being built | Keep |

### P2, track-rework

| Task | Real? | Worth it | Verdict |
|---|---|---|---|
| T-6176 bundled high-speed lines look thin | Measured: 0.86 to 0.89 of a lone line at zoom 10.5 to 11, 0.6 to 0.7 px. Code: `bandWidth` still ignores high speed's width | The main cause (centre stripes) is fixed. The diagnosis says the rest is "worth it only if she still sees" it. On 12-14 she said of Seoul "zoomed far out the current look is nice", which is not this case. It also touches the code T-6495 is about to change | **Ask.** Her look at two bundled high-speed lines on 8800, zoomed out, settles it |
| T-6304 extending near a station's spread | Was shown (8 forms, T-6304-diag.md) | T-6394, T-6395, T-6396, T-6397, T-6314 and T-6121 are archived as done. Left: T-6501 (moves and refusals), T-6362 (mixed track), T-6534 (ramps), T-6234 (length) | **Close**, nothing left of its own |
| T-6316 side platforms on the two outer tracks | Player ask (Max Xiong), her yes 12-14. Possible today with two single platforms, but hard to find | Finished tree | Keep |
| T-6334 track rules reworded | Her ask 12-12 | Clean-up. The proposal is from 12-12 and rows R77 to R88 came later, so it needs a fresh pass after the running tasks | Keep, last |
| T-6362 station over built and planned track | Shown: a player's refused Construct (ttcm), her ask | Finished tree | Keep |
| T-6366 lines over 5% longer flagged | Her ask, in an ack she answered yes | Everyone opening a 0.4 save with such a line | Keep |
| T-6474 flip warns of platform moves that don't happen | Her 12-14. Plan and check traced the cause in `line_plats_snap` | Wrong question on an ordinary flip | Keep |
| T-6482 the map always names the clicked track | Plan | Needed for T-6476's rule to hold when only singles meet. 40 min | Keep |
| T-6485 station at a joint keeps its template | Code: `station_at` skips the pick for a node (`kind == 1`), `anchor_clear_of` gives up when `p.n != 1`, `one_for_node` then drops the template and count. Not shown. Relatives T-5127 and T-5089 were her repeats | Joints are common and not drawn, so a player can't tell they clicked one (guess) | Keep, failing test first |
| T-6486 picked platforms survive closing a loop | Code: `set_stops_data` passes empty old runs for an exact line. Both the map's close click and "Add passed stops" use it. Breaks R48. Not shown | Only exact lines, but it silently loses manual picks. About 50 lines | Keep, failing test first |
| T-6487 reversing never moves a join | Code: `way_conns` and `set_way` both move a single's join to another track. Breaks R12 and her 12-14 "picks are facts". Not shown | Mostly deletes code. It changes a result players see: reversing a single off a double will leave it facing the wrong way where today it jumps to the other track. The plan should say that and tell her | Keep |
| T-6488 a waypoint stays on its track | Code: `via_hits` accepts the partner track, against R25. Earlier reports T-5158, T-5203, T-6022 | 4 players ask for waypoints (g267). 15 to 25 lines for the first half | Keep |
| T-6491 an added track connects by itself | Shown: gloomilktea's save; her decision | Every use of Add a track. 75 min | Keep |
| T-6492 platform follows each track where they part | Code-level refusal named in T-6362's plan. Her words: "any pattern of track under it" | Reach is a guess. About 90 min plus a plan | Keep, after T-6362 |
| T-6494 old saves join added tracks | Shown in saves: 4 places in 3 of 53 saves (T-6491 plan) | The plan names no line hurt on her two saves. Only gloomilktea's line uses crossovers because of it, and the crossovers stay until the line is edited anyway. 35 min of code that edits saves on load, against "keeping old ones loading is a nicety". T-6491 stops new ones, T-6516 marks such a gap | **Close** |
| T-6497 a stop across street tram and tram track | Shown: her refused stop | Tram builders leaving a street | Keep |
| T-6501 extending never moves placed track | Her answer 12-14. 46 fixes for this cause since 11-25 | The biggest source of repeated track bugs | Keep |
| T-6515 a broken line shows its gap | 1 in-game report asks for exactly this (g305), 3 Discord players, her ask | Being built | Keep |
| T-6516 mark the gap a crossover gets around | Shown: gloomilktea's save; her ask | 60 min. False alarms with crossovers are hardly tested (design note) | Keep |
| T-6517 a line that can't turn back names the place | Sikora's stopped line, read from code. 3 stopped lines in saves were none of them gaps | 75 min. Take in T-6139 | Keep |
| T-6522 trains never stand over unbuilt track | Follows from T-6362, her ask | Only after a platform is lengthened over blueprint. 60 min | Keep, after T-6362 |
| T-6534 ramps while tracks are spread | Shown: her refused ramp. Leftover loop in `room_out` | 40 min, deletes the loop | Keep |
| T-6536 false "same track twice" warning | Shown: her Line 62, reproduced | 20 min | Keep |
| T-6537 loops that never reverse wait as if turning | Shown: her Line 62; 8 of her 55 lines | Wrong waits, speed and cost. 85 min | Keep |

### P3, track-drawing

| Task | Real? | Worth it | Verdict |
|---|---|---|---|
| T-4163 find drawing that trips the alignment check | Guessed. T-4152 took the sweep from 26 of 288 refusals to 0. No report found for the old or new text. `NodeHeading` still exists as a guard | An open-ended hunt. The random edit runs (T-6512) and players will show any case | **Close**; a real case becomes its own bug |
| T-3036 debug overlay for street gaps | Guessed | Never started. Half a day. T-3034 checked a sample of 129 street ends against OSM: 38 were at a real junction, so joining them by rule would be wrong more often than right | **Close** |
| T-1948 drag lead-in capped too short | Code: the 0.3-of-the-way limit is still in `lead_in_capped` | The case gets a 4,400 m curve, good for 250 km/h (4,385 m), so ordinary trains lose nothing. Reach is a guess | **Close** |
| T-4248 track across the 180th meridian | Real limit. 2 reports (g268). Her 11-29: paused, "definitely wanted eventually" | 30 to 45 agent hours for few players | Keep on hold; P4 would fit it better |
| T-3692 bezier track setting | Her yes 11-18 and 12-11. No player request found | Needs a design | Keep on hold |
| T-6172 construct the selected blueprints | Code: the selection bar has Construct for one piece only. Her ask; 1 report (g050) | Small and useful. Take in T-248 | Keep |
| T-6187 ghost on a tight curve | Shown: her 12-11 pictures. The ghost's start was changed since (T-6417, T-6433) | Low priority by her word. 60 to 75 min | Keep; first step is one try on 8800, and close it if it's gone |
| T-6368 Track panel's Advanced button | Code: still a text button. Her ask | Every phone player | Keep |
| T-6432 ribbon slots where a line reverses | False alarm. The three rows read 0.00 m apart with opposite slot signs. The old check took the sign from the train's direction while measuring the distance between drawn points, so 0.00 m means nothing jumps. T-6473 proved the same on Tallinn. Today's check measures only the drawn gap in pixels | Nothing to see. If wanted, opening boblovespi's save and reading the banner confirms it | **Close** |
| T-6450 type platform and track counts | Her ask, "not that important" | Small | Keep |

### P3, track-rework and track-simplify

| Task | Real? | Worth it | Verdict |
|---|---|---|---|
| T-5499 four-track pair crossing, one-way message, stale undo | Shown once, by an agent's 12-05 playtest before T-5414; the game was not saved. Undo part done | Pairing: T-6081, T-6150, T-6188 and T-6189 rewrote how pairs join, with tests; clicking the wrong one is T-6476. Message: `no_route` now says one-way only if ignoring direction lets the line through, and T-6517's table separates a missing crossover. Not re-run on that shape | **Close** |
| T-5723 end loop runs both ways | Her 12-07 call; players ask. Code still runs one lap (E9) | A common real layout | Keep |
| T-5951 turn back with a junction close past the crossover | Code: `shunt_walk` still ends at any junction. Her 12-09 call | Smaller since T-6313, T-6323 and T-6390 find other places to turn. Plan it before T-6517's "can't turn back past this branch" text: if trains could reverse past a joining single too, that text might not be needed (my inference, not traced) | Keep |
| T-6139 why a one-way single can't be a stop | Code: a refused insert still says only `issues.insertStop` | T-6517 already marks one-way track running the wrong way and says so | **Merge into T-6517** |
| T-6195 passing tracks lay their crossovers | Shown in a test (t4796): a local on an inner track is silently left where it was. Her "i do want", not high priority | Only four-track lines with locals inside | Keep |
| T-6234 spread laid for a slower speed | Her "maybe" on 12-11. The task says lowering the track's limit already tightens it | A new control for a look. T-6501 and T-6534 change how spreads feel first | **Ask**, after trying those two |
| T-6235 full Terminal advice on exact lines | T-6200's review: the Issues list says "build a terminal" where there is one, against the line panel | Rare (exact line, full end station). T-5456 changes what a Terminal does, so the advice would be written twice | **Merge into T-5456** |
| T-6318 high-speed beside normal track as one bundle | Player ask (Max Xiong), her yes, widened on the board today to tram and other train lengths | A real new layout. No design or size yet | Keep |
| T-6338 real network starts shipped repaired | Measured: Osaka 22 s, London 19 s, about 2.5 s on average | Everyone starting from a real network. A script | Keep |
| T-6483 delete the leftover guesses | Clean-up, from T-6476's plan | Removes the source of ten repeats. 40 min | Keep |
| T-6493 passing loop lengthens onto blueprint | Read from code only | 30 min. Nobody reported it; constructing the next stretch first gets around it | **Close** |
| T-6518 old saves keep their curves without a re-lay | Clean-up, from T-6501's plan | Deletes the last re-lay of a station for new track. 40 min | Keep |
| T-5456 terminal and parallel-track redesign | Her 12-04 and 12-11 ("hopefully ... in 0.5.1"). Discord asks for two platforms per line | Design first. Take in T-6235 | Keep |

### P4, someday

| Task | Real? | Worth it | Verdict |
|---|---|---|---|
| T-5489 one stored line per rail | Sized at about 50 landings. Her 12-10: not now | Would end the "which piece?" bugs, but freezes track work | Keep on the someday list |
| T-3860 building demolition cost | Her 11-20 list, "from player suggestions". No such request found in the reports | Adds a cost and needs a design. The docs say there are no buildings to demolish | **Ask** |
| T-755 no ramp room at Lake Hamana | Shown by a script in October | Ramps now fall back to 120 m a level (T-6484, 12-14; `ramp_tries`), so it may be fixed. Snapping to real track is still in the game. One run of the old snap script over the three spots settles it | Keep, take in the next two |
| T-914 Schiphol to Amsterdam Centraal refused | Same script; its note names T-755's cause | As T-755 | **Merge into T-755** |
| T-666 automatic bridge refused near a tight turn | 14 cases in a sweep, no report found | Same finder, same shorter ramps | **Merge into T-755** |
| T-248 construct and level a whole run | Level already acts on the whole selection | The Construct half is T-6172 | **Merge into T-6172** |
| T-668 dragging a bridged segment over water | Code: `edits.rs` never calls the bridge step | No report found. Redrawing it works. Her 12-08: "i dont care about dragging track" | **Close** |
| T-430 straight-then-arc for tight clicks | Never a fault ("only if wanted") | Nobody asked | **Close** |
| T-623 station cut in an arc shifts the ramp | October. Stations inside a piece now keep their place without cutting it (docs/track-and-service.md), and T-6145 made splits keep every rail within 1 cm. Read, not run | No report found | **Close** |
| T-702 station ghost jumps on overlapping lines | October figures (11 of 80 slides) on one save's imported overlapping lines. T-3893 and T-6472 changed the ghost since | No report found | **Close** |
