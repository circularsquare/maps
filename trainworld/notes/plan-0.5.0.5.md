# Plan: beta 0.5.0.5, the Berlin turnback and the player bugs

Kept by the trainworld orchestrator; rewritten in place as things land. First draft 2026-12-19, written right after 0.5.0.4 went out.
0.5.0.4 was published to the beta 12-19 ~09:40 (notes/plan-0.5.0.4.md). The live game is still 0.4.7.4.
No date is set. Publishing waits for her yes, as always.

## The aim

The next beta, still not 0.5 replacing live (her 12-17: not until the beta has been out a while with few complaints).
Three things: fix the Berlin turnback that still fails for her, look at the P1 bugs players reported on 0.5.0.3 and 0.5.0.4,
and ship the changelog items that landed after 0.5.0.4's cut. Track and speed stay first in GOALS.md.

## What goes in

| Task | What it does for players | Where it stands |
|---|---|---|
| T-7112 (P1) | A line turns back on a crossover you placed between two split single tracks, and lays one itself when it is deleted (her Berlin repeat) | Building now; plan checked, a Neon run of 70-90 min |
| T-7118 (P1) | Track that looks joined counts as joined: no "no route" and loops that close (about 12 reports, 8+ players) | No cause found; needs a player's save first |
| T-7121 (P1) | Two players' saves that send them back to the menu on opening open properly | Not started; saves can come from the server |
| T-6311 (P1) | Stop edits within 20% of 0.4.7 on the three test saves | Mostly landed; her feel test on 8800 decides, T-6837 waits for NYC packs |
| T-7129 (P1) | The money history stays cheap however long a game runs (about 11% of the clock on Asia-sized saves; her 12-19 made it P1) | Opus planner writing the plan |
| T-6477 | A stopped train's whole length lies on its track | Landed 12-19 (c852) |
| T-7113 | Her narrower placement bar | Landed 12-19 |
| T-7117 | Setting a single track one-way carries past a crossover | After T-7112, 40 min |
| T-7128 | A branch laid on a split single (goal T2) | After T-7112 |
| T-7114 | A station bent too sharply where track splits is refused (her words are the yes) | Needs a plan naming the limit |
| T-7106, T-7103 | Y-terminus holds; proving a stop order unroutable without a long search | A diagnosis; a design round |
| T-7110 | A world-data solve settles faster where many columns sit at their cap | Tree kept until world data's verdict |
| T-6366 | Old lines more than 5% longer after conversion flagged | Paused, hers |
| T-7120 (P2) | Alight-only platforms take no boarders; one-way arrows go when turned off | Needs a save |
| Release items | See below | Landed |

Not in my hands, P1 on the world-data side: T-6700 (queued jobs run the real tree's code), T-5959 (resort weights), and the
borders tasks T-5548, T-6263, T-6386. They reach the game only when a data freeze is cut. The US solve waits for 0.5.0.4's
deploy and then runs about 4.5 hours; US packs stay offline until it finishes.

## Changelog items already waiting (landed after 0.5.0.4's cut)

Eleven items in changelog/next.json (c842-c850, c852, c853; the ten in the handoff plus the no-cut commute one):
- A station at a track end counts as a station there (c842, hidden); rebuilding a part that ends at one no longer refuses (c843, hidden).
- Trains at a loop end are spaced evenly (c844); trains on the other Terminal platform follow the real track (c848).
- Close in, a line's colour runs along its crossovers (c845); lines keep their width past island platforms (c850).
- Stop clicks show up faster: the first click on a long line (c847), a click after its hover (c846), a stop on double track (c849).
- Trains at a line's end no longer stick out past the platform (c852).
- Commutes are no longer cut off at zone and state lines in the countries done so far (c853).
Other tasks landed since: T-7093 to T-7097, T-7062, T-6545, T-7087, T-6972, T-7101, T-7102, T-7086, T-6592, T-7104, T-7100, T-7105.

## Must before publishing

- T-7112 landed and checked on her two Berlin saves (day 55 and 56), since T-6889 claimed the same fix on 12-17 and it did not hold.
- T-7118 and T-7121: at least a diagnosis; a fix if a save shows the cause.
- A new changelog pass for items since 0.5.0.4, then rebuild 8800 (it is behind master) and her playtest.
- NYC figure diffs owed for T-7005, T-6488, T-7076, T-7078, T-6545 once the US packs are back.
- Release prep as in docs/orchestrator/publish.md: Gemini review by area and a fix round, text and translation sweep, smoke and
  perf_bench on the three saves, a release branch on its freeze, her OK on new strings, her yes.
- Release findings since 0.5.0.4 are filed as T-7131 to T-7133 (all P3, none blocks).

## After 0.5.0.5

From plan-0.5.0.4's list: the track tasks that slipped (T-6485 and T-6488 station and waypoint stay as picked, T-6492 platform
per track, T-6497 street tram stop), then T-6574, T-6516, T-6517, and T-6594 once its fix steps are filed. Then the beta exit
list plus memory before 0.5 replaces live. The remaining edit-speed tasks (T-6959, T-6934, T-6946) and T-7055 follow.
