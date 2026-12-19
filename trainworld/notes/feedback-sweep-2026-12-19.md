# Feedback sweep 2026-12-19 (afternoon)

Read-only: `board/requests.py sort-brief`, `tools/ops/feedback.py`, `tools/ops/discord_reader.py --hours 6`, crash counts from
`GET /trainworld/stats` (10 days). Builds: beta 12-15 = mxosnn6p (built 12-15 09:25), 0.5.0.4 = mxuhvinv (12-19 09:10).
The last sweep was this morning: commit 13e906774 (09:24) filed T-7118 to T-7127 from reports up to 08:37. It filed no
board groups, so `sort-brief` still lists all 37 reports since the 12-17 sort as unsorted. Feature asks are left out below.

## Since the morning sweep (inbox after 08:45, Discord after 09:24)

| Who | When | Build | Symptom | Status |
|---|---|---|---|---|
| anon ja, 1797702632-c3901e56 | 12-19 12:50 | 0.5.0.4 | branched a new line off an existing one (crossover laid); the end station can't be added as a stop | covered T-7118 / T-7162 (P1, open) |
| anon ja, 1797694413-8d136827 (filed as feature) | 12-19 10:33 | 0.5.0.4 | on passing, the waiting train pulls out toward the train passing it; timetable falls apart | covered T-7119 (P2, open), still on 0.5.0.4 |
| natteru, Discord #bug-reports | 12-19 12:38 | after 0.5.0.4 | trains that skip stops don't use passing tracks; Cairo lines 3 and 3a; save attached there | covered T-7119; add the save to it |
| Katia, Discord #general | 12-19 11:09-12:19 | 0.5.0.4 | no route through stations that look joined (Warsaw SKM) | covered T-7118 (her save is in it) |
| natteru, Discord | 12-19 11:38 | 0.5.0.4 | no control to double a single (Anita: "forgot to put it back in for single") | covered T-7157 (P1, taking) |
| pugl, Discord | 12-19 11:26 | 0.5.0.4 | converted 0.4 save: "why does everything break now"; picture only | likely T-7118; too vague to file |
| weik, Discord | 12-19 11:43 | 0.5.0.4 | a primary school in Kota Kinabalu shown as an attraction; Jurong Bird Park moved | fold into T-7158 (P3) |

## Earlier reports (12-17 to 12-19 08:37) and what holds them

| Who | When | Build | Symptom | Status |
|---|---|---|---|---|
| dmontsal, 1797548420-ff0d6635 | 12-17 | beta 12-15 | Trip purposes graph is grey outside English | covered T-7124 (P2, open); cause below |
| Mita, 1797543143; anon 1797586849; anon 1797624230 | 12-17/18 | beta 12-15 | "no line runs this route" however redrawn; track won't join; a loop can't be made | covered T-7118 |
| aoyoko, 1797687446-5813f360 | 12-19 08:37 | beta 12-15 | singles branching off the middle of a double all error, service stopped | likely T-7118; ask for the save |
| anon en, 1797544874-26f83c23 | 12-17 | beta 12-15 | snap beside fails on a double after working on a 16-track station | likely T-6906 (P3) |
| dmontsal, 1797589987 | 12-18 | beta 12-15 | Madrid west edge in no zone | covered T-7123 |
| kmgt-anita11, 1797554540 / 1797560421 | 12-18 | beta 12-15 | no passing loop at a single-track station; riders board at alight-only platforms | covered T-7119, T-7120 |
| yomogi 1797554548; anon 1797674943 | 12-18/19 | 0.4.7.4 | back to the menu on opening; page won't open after a crash | covered T-7121 (P1, taking) |
| anon ja 1797639847; jasoncwx 1797675733 | 12-19 | 0.4.7.4 / beta 12-15 | 600 km line crashes; long track delete hangs | covered T-7122 (P2) |
| aoyoko, 1797665481-9fca31f1 | 12-19 | beta 12-15 | 0.4 save opened in 10 min, now over 20 and too heavy | covered T-6596 / T-6260 (P2) |
| twdiscordjp 1797608134; Edison, Discord 08:31 | 12-18/19 | beta 12-15 | a busy line's fare income drops to 0 (Edison: after picking an exact platform) | fixed: T-6879 landed 12-18, in 0.5.0.4 |
| lge4343, 1797676281-cf32e88f | 12-19 | beta 12-15 | totals show profit, Line 1 shows a loss | likely T-6879/T-6956, in 0.5.0.4; picture to confirm |
| Ayu, 1797671562-89b1f807 | 12-19 | beta 12-15 | Terminal with a double crossover uses one platform; trains enter an occupied one | fixed: T-7005 landed 12-18, in 0.5.0.4 |
| anon zh, 1797592653 (filed as feature) | 12-18 | beta 12-15 | crashed over ten times; asks for less memory | covered memory line (T-5653 P3, T-5382) |
| anon zh, 1797591059-b06e3a0e | 12-18 | beta 12-15 | platform double, main line single: doubling the main line leaves a bottleneck | **new** (picture) |
| lge4343, 1797610115-40fb9366 | 12-18 | beta 12-15 | busway with a bus line assigned says no lines pass there | **new** (picture) |
| lge4343, 1797611540-430ed55f | 12-18 | beta 12-15 | crowding ranking cuts station names on a narrow screen | **new** (picture) |
| anon ja, 1797626721-14486a66 | 12-18 | beta 12-15 | long unexplained stops; trains vanish when a timetable is set | **new** (picture) |
| Goku, 1797641409-0a90687e | 12-19 | beta 12-15 | "explosion" bug on one particular vehicle | unclear: look at the picture first |
| lge4343, 1797631147-a6521d72 | 12-18 | beta 12-15 | "as in the picture", no text | unclear: picture only |

## Crash counts (failure screens, 12-12 to 12-19)

| Group | Count by build | Fix since |
|---|---|---|
| figures stopped updating (3 min with no answer) | beta 12-12 61, 0.5.0.1 62, beta 12-14 22, beta 12-15 109, 0.5.0.4 1; 91% computers | none; no task; **new** |
| track model stopped | 0.5.0.1 124, beta 12-14 48, beta 12-15 14, 0.5.0.4 1 | yes: 0.5.0.3 hotfix (T-6569, T-6512, 12-14) |
| out of memory (sent in 8 languages, so it splits) | beta 12-15 50, 0.5.0.4 7 so far; 90% phones | memory line open (T-5653 P3, T-5382) |
| graphics context refused or lost | 64 in all, half phones | device side; no task |
| split local solve off the trail | 49, the last 31 on beta 12-15, none on 0.5.0.4 | yes: T-6644 (12-15 10:55, after beta 12-15), in 0.5.0.4 |
| local crowding layout disagrees | 17 (beta 12-15 11), 1-4 a day | none; still a throw on master; **new** |
| game files not downloaded | 11 | network; no task |

## dmontsal's grey graph: cause

`PurposeBreakdown.tsx` groups rows by `shownName(p.name)`, the translated label, then colours each with
`purposeColour(p.name)`. `purposeColour` (game/purposes.ts) matches English words (`/^work/`, `/errands/`...), so in any
other language every slice, swatch and bar falls through to the grey `#8a817b`. Same fault, same file: `coverage()`
tests the translated name against `/^school/`, `/^airport/`..., so those hovers vanish outside English too. Every other
caller passes a purpose key and is fine. Fix: key each row by its PurposeKey and colour and describe it from the key;
the label is only for display. T-7124 should cover the hovers too.

## Proposed tasks

1. Line: twstats. Priority: P1. Title: Failure counts say which part stopped, in English
   - Context: "Figures stopped updating" is the biggest failure on twstats, 109 on the 12-15 beta, about 22 a day, and its line doesn't say if the clock or demand went quiet, or on what. Memory lines are sent translated, so one failure splits 8 ways.
   - Goal: Each failure is counted once in English, and figures-stopped names the quiet side and its waiting step.
2. Line: solve-speed. Priority: P2. Title: Demand never fails on a crowding layout mismatch
   - Context: twstats: "worker N: Error: local crowding layout disagrees", 17 failure screens 12-12 to 12-19, 1-4 a day on every 0.5 build. demandWorkerTools.ts:417 still throws on master, where T-6644 turned its neighbour into a dev check.
   - Goal: The mismatch's cause is found and fixed, and twstats shows none on the next beta.
3. Line: track-rework. Priority: P3. Title: Doubling a single main line beside a double platform
   - Context: Report 1797591059-b06e3a0e (12-18, Chinese, picture): the platform is double and the main line single; after the main line is doubled, a bottleneck is left where they meet. Reach: few. Picture not looked at yet.
   - Goal: Doubling a main line beside a double platform joins both tracks through, with no single gap.
4. Line: buses. Priority: P3. Title: A busway lists the bus lines that run on it
   - Context: Report 1797610115-40fb9366 (12-18, Chinese, picture): a bus line was assigned to a busway, but selecting the busway says no line passes there. Either the line runs on the road beside it, or the list misses buses. Reach: few.
   - Goal: Selecting a busway lists every bus line on it, and a bus line given a busway runs on it.
5. Line: small-fixes. Priority: P3. Title: Crowding ranking shows whole station names on narrow screens
   - Context: Report 1797611540-430ed55f (12-18, Chinese, picture): on a narrow screen the station crowding ranking can't show the full names. Reach: phone and small-window players.
   - Goal: The crowding ranking shows each station's whole name at any screen width.
6. Line: timetables. Priority: P3. Title: Trains vanish when a timetable is set
   - Context: Report 1797626721-14486a66 (12-18, Japanese, picture): unexplained long stops, and trains disappear when the player tries to set a timetable. Reach: few. Ask for a save; may share a cause with T-7125.
   - Goal: Setting a timetable never removes a train, and no train stops longer than its timetable says.
