# Code health: the structure as a whole (2026-12-30)

Anita: "are there code health improvements we should make? refactors? unifications? anything that will make it easier to continue working on
stuff going forward?" Read only; nothing was built or run. [C] counted, [R] read in code or notes, [G] guess.
Scripts and outputs: `artifacts/trainworld/scratch/health-1230/` (`churn.txt`, `fin.txt`, `conf.txt`, `recent.txt`).

**Short answer: little is needed, and no large rewrite before 0.6.** The sweeps and the December rules (one circle of stops, stored mode, planned
track drawn once) removed the big duplicates. Two small things are worth doing now, one large one right after 0.6.

## What the records say

- **Files changed by several trees at once are not what costs time.** Since 12-02: 2,401 landings, 2,634 landing logs, 15 stopped on a conflict
  a person had to decide [C]. Git conflicts in those logs: `changelog/next.json` 65, `docs/track-rules.md` 27, no code file over 6 [C]. The tools settle
  nearly all of the first two. Conflicts met in a builder's own `rebase` are not logged, so they are missing here.
- **Waiting in order does cost.** Of 438 different `{waits:}` tags since 12-20, 126 wait for another task to land [C]; about 35 of those say "same files"
  or "same code" [C]. They are mostly the stop editor, the schedule window and passing tracks: one feature in several steps, not
  a badly cut file [R]. Refusals for a file held by another tree are kept in no log, so I could not count them.
- **Launch to landed, median**: 106 min with simulation changes, 37 min for app only, 24 min for the rest [C].
- **Landings are lean already.** Since about 12-25 the landing command mostly only compiles the Rust tests, 100 to 200 s in the middle case [C]; the full run happens elsewhere, before or after [R].
- **Most changed**: `docs/track-and-service.md` 544 of 3,493 commits, `docs/track-rules.md` 486, then `net.rs` 202, `protocolState.ts` 159, `wasm/lines.rs` 158 [C].

### Kinds of bug, 429 tasks closed 12-28 to 12-30
95 closed without code. The groups are my reading of titles and outcomes, and a task can be in two. The list read is `recent.txt`.

| Kind | Tasks | The missing rule, and where it stands |
|---|---|---|
| Real network builder | 35 | New code finding its feet. The gap is what a rebuilt network is compared with: item 3 |
| Work that grows with the whole game | 30 | Named and planned: T-8333, package F left. Nothing to add |
| Works on a plain line, not on a loop, a one-way line or its end | 22 | A line is one circle of stops (T-8050, T-8054, T-8055, T-8065), on master since 12-29. Look again in January |
| A mode taken for a train | 20 | Every reader asks the stored mode (T-8203, T-8204), on master. No new mode is planned |
| Planned track beside built track | 19 | One layout for all that waits (T-8179, T-8183), on master; T-8408, T-8438 left |
| Old saves repaired on load | 15 | No end to it as things are: item 2 |
| Depends on where track happens to be cut, or which tracks a station serves | 14 | Several walks along track, each with its own stops: item 5 |
| Hover differs from the click | 13 | Rule R36, and one path for both (T-7781, T-7748), on master |

### What one more of something touches
| Example | Production files | Verdict |
|---|---|---|
| A mode: maglev `e62a8a77d` | 59: 48 app, 11 simulation [C] | Mostly typed tables: the typecheck lists what is missing. No more modes planned |
| A plain line setting (`line_limit`, `line_fare_dist`) | 7 simulation files name it [C] | Fine. The compiler stops at two of them |
| A line setting that changes running: stop times `218241a4a` | 36: 23 simulation, 13 app [C] | Real readers of the time (service, capacity, timing), not copies |
| Anything saved | median 16, 11 simulation, over 69 commits that raised the save level [C] | See item 2 |

## The items, ranked

### 1. New controls look like the game's own by default. Before 0.6
**Evidence.** `ui/widgets.tsx` is used well: 31 Stepper, 32 Segmented, 33 Check [C]. 59 lines in 29 other files write a raw box, dropdown, tick or slider [C]. Most are right to:
names, passwords, search, sliders, files. Nine hand-made ticks and six hand-made button groups nearly all use the shared style, so they look the same [R].
**The fault is the starting point:** `style.css` line 90 gives a raw box or dropdown the game's font and no border, so without a rule of its own it shows the browser's border. About ten windows each have
their own rule for it. Those a player sees that have none [R from the styles, the first two also seen in `artifacts/trainworld/review/8800-stop-time.png`]:

| Where | Now | The game's own |
|---|---|---|
| Schedule, Exact: Stop time (12-30) | dark browser box, "2min" typed as text | Stepper: minus, 2 min, plus, the value typed on a click |
| Schedule: station beside Departures (11-12) | dark browser dropdown | the "All purposes" dropdown |
| Advanced fares: country or city (11-19) | the same | the same |
| Fare zone bar: area (11-19) | the same | the same |
| Region goals: the tick for other games (12-30) | the browser's tick box | the square tick used everywhere else |

**What let the stop time box through (T-8314):** the plan says "Accept a duration, commit once on Enter or blur" and names no control. The plan check asks about simplicity, edit time, limits and unasked
extras, never which control is copied. Four code reviews looked at how the box behaves (does it read "5min", where its message stands). The orchestrator told the builder "Take no
pictures", as a look agent did that part; it reported "all works". The box had been on screen in review and nobody was asked how it looks. `docs/ui-panels.md` "Look" has no line on boxes or dropdowns.
**Fix, three parts, about an hour, one landing:**
- `style.css`: a raw text box, dropdown and tick get the thin border, background and square tick by default. Rules that only repeat that are deleted, so the styles should not grow. Region goals uses `Check`.
- `docs/ui-panels.md` "Look", one line: **"A number is a Stepper, a few choices a Segmented, many choices the purpose dropdown, on or off a Check. A new control copies one the game has; a new kind of control is a question for Anita."**
- `docs/orchestrator/plan-check.md`, question 4: **"For each control the plan adds: which existing control does it copy (window and component)? 'controls: none new' or 'controls: <new> = <existing>'. A control with no match fails."**
  `docs/orchestrator/agents.md`, UI briefs: **"The picture shows each new control beside the one it copies; say whether they look alike."**

**Cost per task:** one line in a plan check, one picture that is mostly taken anyway. **In the last two weeks** about ten raw controls were added [C] and two were wrong: the stop time box and the region goals tick. The default style
would have given both the right look; only the question would have made the stop time a Stepper. Neither catches wording, button order or the dotted end stop.
**No gate on raw boxes:** 59 lines would need an allowlist, and most are right.
**Risk:** a box that relied on having no border gains one. Seen by a picture of each window with a raw box. **Player sees:** three dropdowns, one tick; needs her look.
**Tomorrow afternoon: yes**, after or together with the stop time task (`style.css`, `SchedulePanel.tsx`).

### 2. Old saves are converted by a frozen copy of 0.6. Right after 0.6
**Evidence.** The save level went up in 69 commits in four weeks [C]. The save code names 38 levels, and opening a save runs a chain of about 20 repairs, each asking "is it older than X" [C]. Three files are only repair (1,414 lines),
with 2,067 lines of tests; 14 "this came from an old save" marks are carried by the live network [C]. Held saves was the landing check that failed most: 50 of 275 runs, 38 of them 12-16 to 12-22 and 4 today [C].
Every new track rule must also be right for track laid under the old ones, and joining networks (T-8473) has to handle files of mixed levels [R].
**Fix.** Keep the simulation file of the 0.6 release as it is. A save older than 0.6 is opened once by it, saved, and handed to today's game, which then reads 0.6 and newer only. The repairs, marks and their tests go. T-8473 landing 2 already
builds the needed step: open a file in a throwaway copy at its own level, save it, go on. The repairs since 0.6 start again from an empty list.
**Files:** `wasm/saves.rs`, `world/load.rs`, `save/`, `legacy.rs`, `wasm/mend.rs`, `clockSaveOpen.ts`; the test saves, shared games, pasted old clips and the 63 real networks are brought to 0.6 once.
**Size** [G]: 12 to 20 hours in 3 or 4 landings; about 2,000 to 3,000 lines fewer. **First step, 2 hours:** the held saves through the old file and then today's, compared with opening them directly. If they differ, stop there.
**Could break:** an old save opens with other routes, or the "lines stopped" card loses its list. The held saves check covers the first; the card must be read from the old file. An old save opens slower, once.
**The house rule** "keep no old model beside the new one" needs a decision: this keeps an old file but takes the old model out of the code we work in. A fault found later in the old file needs a build from the 0.6 tag.
**Player sees:** nothing. **Waits for:** the 0.6 release and T-8473 landing 2. **Tomorrow afternoon:** no code; a plan could be written.

### 3. A rebuilt real network is compared with the one it replaces. Before 0.6, inside T-8503
**Evidence.** Shipping refuses a network only when it loses a line name or a station (`realauto.py`, `lost_service`) [R]. After T-7911 the builder made Tokyo with 1,693 trains instead of 2,346 and Mexico City with 169 instead of 232 [C, T-8486's note], and
that would have passed. The loop in Shanghai (T-8503) and the lines at half service (T-8508) are of the same kind.
**Fix.** The same check also refuses fewer running lines or over 5% fewer trains than the shipped file, unless the reason is given. T-8503 already adds the detour check in this file; put it in that task.
**Files:** `pipeline/realauto.py` and its test. **Size** [G]: 1 to 2 hours. **Risk:** low, it only refuses. It would show at once by refusing a good rebuild. **Player sees:** nothing.
**Tomorrow afternoon: yes**, by whoever holds T-8503, before the 63 are rebuilt.

### 4. Finish T-7697: the track document in seven files. Right after 0.6's track landings
**Evidence.** 3,951 lines, 428 KB, nine headings, one section of 1,270 lines [C]. 838 of 1,119 simulation commits also change a document [C]. The other large documents are done.
**Fix and size:** as planned in `notes/T-7697-plan.md`; about 4 to 6 hours [G], one file at a time. **Risk:** a rule lost in the cut; the earlier parts were each checked against the code by a second model, keep that.
**Tomorrow afternoon: only the draft.** Landing it while T-8498, T-8492, T-8473, T-8484 and T-8494 edit the same file means doing their paragraphs twice.

### 5. One table of the walks along track. Reading only, any time
**Evidence.** At least eight functions follow a track past a joint and decide for themselves where to stop (for turning, spreading, platforms, added tracks, loops) [R, by name and place]. "Which station is in the way" was changed for turns in T-8476, and a review
read the same fault in three more files (T-8487, not tried in the game). 14 of 429 tasks are of this kind.
**Fix.** An agent writes what each walk stops at and which differences are wanted. Only if two or more should be the same does a task follow, after T-8487, T-8492 and T-8498.
**Size:** 1 to 2 hours of reading. **Player sees:** nothing. **Tomorrow afternoon: yes**, a note only.

### 6. The save file code split in two, storage and format. First step of the standalone version
**Evidence.** `saveFile.ts` is 1,885 lines; storing in the browser and the save's own format share it [C]. A downloaded game stores its saves differently. The address of the world data is already one value (`dataBase.ts`) and the workers load by relative address, so
the standalone needs no other refactor that I found [R]. Its real work is outside: map tiles, sign-in, the data's size.
**Size:** about 25 minutes by the 12-29 game sweep, finding 4 [G]. **Not tomorrow:** no gain until that work starts.

## Already planned, and right
- **T-8355**: undo as a plain apply. It waited for T-7193, which is archived, so it can start: `world/history.rs` is at 1,991 of 2,000 lines, `net/stations.rs` 1,988, `net/spread.rs` 1,983, `net/cycle.rs` 1,977 [C].
  No landing log since 12-02 has a refusal for length [C], so splitting those files for its own sake is not worth it.
- **T-8333 package F**: the simulation's walks over the whole list.

## Not worth doing
- **Splitting the simulation into smaller crates.** 185 of 981 track commits touch only the outer layer and would build faster [C]; the tests use private parts everywhere, days of work. Looked at on 12-24 and 12-26 too.
- **One record per line instead of about 50 lists.** A plain setting costs 7 files today; the change would touch most of the track code.
- **One table for all modes across simulation and app.** The tables are typed and no mode is coming.
- **Generating the messages between page and worker from one source.** `protocolEdits.ts` and `clockEdits.ts` change together in 45 of 116 commits [C], but the typecheck already finds a missed side.
- **Spreading the language files differently.** 32 files a string, but texts are translated at the release and no landing stopped on one [C].
- **More checks at landing.** Nothing in the logs asks for one.
