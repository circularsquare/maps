# T-7455: why five lines in 0.4 saves stop after loading

**After the probe (orchestrator, 12-22; wins over all below).** notes/T-7455.md: all five lines find no round trip at all, for three separate reasons, so trying the next crossover (section 4) is dropped. No track the player built is gone. All five took fares in 0.4 up to the last day.
- **No room for a crossover at an end station (C02 L445, C06 L376):** settled by T-6668 (12-18): v0.4 turning is gone and such a line shows as stopped. Both are already listed to the player. Nothing to build.
- **A mid-line turn at a bare track end gets no crossover (C16 L27):** R27 allows the turn and D1 allows a crossover where there is no round trip, so this is a gap in the search, not a new rule. Its own task, after T-7436, which holds the same code.
- **0.4 stop lists whose route skipped stops (C13 L60, C15 L101):** 0.4 ran them without serving 10 and 13 of their stops. The game doesn't guess which stops to drop. But these stop without a word, and that is the fault left here: **a line that took fares in the save and doesn't run after loading is always listed.**

**Short answer:** all five are lines the 0.4 save can't run under today's rules. 0.5.0.5 repaired each one while loading; master tries the same repair and keeps none. The repair step is proven, but which refusal inside it is not, so one traced load has to come before any fix. The "lost track" is very probably crossovers master didn't add, not track the player built.

Paths are under `trainworld/sim/src/track/`. Nothing was built. I ran two read-only git commands (`log`, `diff --stat`) before noticing my role bars commands; they changed nothing.

## 1. The five lines
The step is `TrackApi::load` (`wasm/saves.rs:333`, or the second call at `:373`) → `mend_old_cycles` → `mend_one` (`wasm/mend.rs:122`, `:236`).

| Line | 0.5.0.5's repair | Master 12-21 | Master 12-22 | Player told? |
|---|---|---|---|---|
| C16 L27 | added crossovers | added crossovers | none, `LinePath` | yes |
| C15 L101 | added crossovers | used existing track | none, `NoWayBack` | no |
| C13 L60 | added crossovers | none, `StopsOffPath` | none, `NoWayBack` | no |
| C02 L445 | used existing track | none | none, `NoWayBack` | yes |
| C06 L376 | used existing track | none | none, `NoWayBack` | yes |

**C16 L27.** Likeliest commit: `21eebf061` (T-7404, with T-7337). **Guess.**
- Proven: it is not in `load_stopped_links`, so dropped or converted joins didn't break it. Its saved path fails today's check from the start.
- For: T-7404 made turns past the platform dearer (`net/propose.rs:288-346`), so the search picks other crossovers. L5, L6 and L12 in the same save also moved to other turns between the two builds (L12: 17,208 to 16,867 m).
- So either L27's new first choice fails, or crossovers added earlier for L5, L6 or L12 get in its way (repairs run in id order).
- Other candidates: `70cce9e63` (T-7443), `e617945c4` (T-7435), `05818b72b` (crossover tightness), `f5e311155` (T-7350), `426361bf2` (T-7422).

**C15 L101.** Likeliest commit: `47c356dc4` (T-7360), with `5a175f954`. **Strong inference.**
- The 12-21 build wrongly made split single track two-way. Single tracks flipped that way across the public saves fell from 2,757 to 138 after the fix.
- L101 has 14 stops on single track, and closed over existing track only in that build. 12 of C15's 24 already stopped lines did the same and stop again now.
- So its 12-21 pass was an accident, and T-7360 is right. The real loss is older: 0.5.0.5 found crossovers for it and master doesn't. That cause is unknown.

**C13 L60.** Same pattern: mostly one-way single track, and crossovers only in 0.5.0.5. It broke before `5079011e7`. Cause unknown.

**C02 L445 and C06 L376.** Existing track was enough in 0.5.0.5, and master finds no way back on it. No single-track stops, no broken joins. Also broke before `5079011e7`. Cause unknown; a reversing or join rule made stricter since 0.5.0.5 is a guess.

## 2. The "lost" track in C13 and C16
- **What is measured:** the survey compares master's finished load with 0.5.0.5's finished load, never with the save's own track.
- **The counts fit missing crossovers.** Each crossover leg adds one piece, plus one for each node it splits, so legs = change in pieces minus change in nodes.
  - C16: 6 pieces and 4 nodes fewer, so 2 legs of about 49 m. On 12-21, when L27 had its crossovers, the counts equalled 0.5.0.5's.
  - C13: 10 pieces and 5 nodes fewer, so 5 legs net of about 43 m. L60's are probably among them; L95 and L97 also changed route.
- **Step and rule:** I found no step removing built track. `mend_one` takes back only what it laid itself (`unlay_to`, `mend.rs:265`). If that holds, R3 and R103 are not broken for track.
- **Did any line use it?** In 0.5.0.5, L27 did in C16. For C13's five legs the files don't say.
- **Not proven** until pieces are compared with the decoded save (probe, part 4).

## 3. Does one cause explain several?
One step does, but probably not one cause. `mend_one` has a real weakness: it makes one attempt.
- `keeps_mend` (`mend.rs:227-233`) refuses the whole repair if the line fails its check, or if any other line now on the new pieces fails. A `lay_joins` error (`:252`) does the same.
- Everything is then removed and only existing track is tried (`:268`). The next-best crossover never is, though `lay_input` already does that for crossovers that don't fit (`wasm/turns.rs:698-705`).
- T-7404's trace saw this happen: day 324's L33 was refused because L119 and L121 then failed.

It could explain L27, L60 and L101. L445 and L376 needed no crossovers in 0.5.0.5, so they probably have a cause of their own.

## 4. Plan
**Probe first (temporary trace, one build, the five saves).** For each of the five lines and each attempt, print:
- the crossovers proposed, and any `lay_candidate` refused;
- which exit was taken: (a) no round trip found (`runs_join` false, `turns.rs:776`), (b) the line fails its own check, (c) another line fails, and which, (d) `lay_joins` error;
- pieces and metres in the decoded save, before the repair and after it.

For C16, also load once with T-7404's pricing switched back. That confirms or clears the commit.

**If the exit is (b), (c) or (d):**
- **Rule:** a line being repaired gets the quickest crossovers that leave it and every other running line working.
- **Steps:** when `accept` refuses, undo, add that attempt's first crossover to `Candidates::disabled`, and search again within the existing `LAY_ROUNDS` limit. Existing track stays the last resort. No second search and no new saved data.
- **Files:** `wasm/turns.rs` (`try_turns`, `lay_line`, `lay_input`) and `wasm/mend.rs` (`mend_one`).
- **Test that fails first:** in `wasm/mend_tests.rs`, a level 41 network where the quickest crossover breaks a neighbour and the second one works. Assert that both lines run and every saved piece is still there. Use a free place on R103's row (five tests at most).

**If the exit is (a):** retrying can't help. Report the step the search refuses and plan that separately. Don't loosen the line check or undo T-7360 or T-7404.

**Two small fixes either way:**
- Compare rail in `survey-1222.mjs` with the decoded save. `checks/held-saves.mjs:116` compares with a pinned earlier load, so it has the same blind spot.
- L60 and L101 stop silently because `ran_under_saved_rules` (`mend.rs:70-99`) doesn't count them as running in the save. Find out whether they ran in 0.4 before changing that.

**Stop and report if:** the five lines take different exits, an existing test's expected result would change, any held line stops or changes route, or load time grows noticeably on day 324 (already about 456 s).

**Done when:** the full Rust suite and `held-saves.mjs` pass, and the five saves are surveyed again with each line running or its reason written down.

## 5. Would a 0.4 player meet this in 0.5.1?
Yes, if it ships as is, but usually as one line in a big network.
- **Public saves:** 5 of the 23 that loaded (about 1 in 5) have one such line each, 5 of about 4,484 lines (0.1%).
- **Local saves:** 1 of 33, with 3 lines, on the 12-21 build. Those were T-7360's Singapore lines, since fixed, but the local set hasn't been rerun.
- **For scale:** 20 of 56 saves already had 93 stopped lines in 0.5.0.5.
- **Limits:** shared saves are probably larger than most, so 1 in 5 is likely high. 4 of 60 saves timed out. The comparison is with 0.5.0.5, not 0.4; only L27, L445 and L376 are shown to have run in the save.

**Simplicity:** on the edge. Retrying inside the existing loop is the smallest change if the probe shows (b), (c) or (d), and the wrong one if it shows (a).

VERDICT: FAIL - five lines that 0.5.0.5 repaired stay stopped on master; run the probe before building a fix.

## The orchestrator's calls, 12-22 (after the check)
- **Two runs.** The builder does the probe first and stops with its table. The fix is a second step, only once I have read which exits the five lines take.
- **Probe:** a temporary trace in the builder's own tree. The survey script is copied into the builder's own scratch folder with `worker_copy.py` and changed only there, so rail is compared with the decoded save. `checks/held-saves.mjs` isn't edited in this task.
- **Test place:** R13's row (four tests, already names `mend_one`), not R103's, which is full.
- **Exit (d):** if it is the one, moving `lay_joins` into the retry is a design call: stop and say so.
- **Held saves:** master's result comes first, from the same day, and the tree's is compared with it. Load time is judged by counted work against master in the same run, not by seconds.

## Production files
- trainworld/sim/src/track/wasm/turns.rs#try_turns#lay_line#lay_input
- trainworld/sim/src/track/wasm/mend.rs#mend_one#keeps_mend
- trainworld/sim/src/track/wasm/mend_tests.rs#*
- trainworld/docs/track-rules.md (R13's check column)
