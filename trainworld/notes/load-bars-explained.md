# Load bars and "time left", explained (2026-12-11)

For Anita. Four places show a bar or a time left: the **load card** while a game opens, the **"Calculating trips in N
cities"** tag after the card goes, **each city's bar** on the map, and the **status tag** after an edit. "Before" is master
just before T-6184 (it already had T-5826, landed 14:51 today). "Now" is master with T-6184 and T-6191. T-6196 is held.

## What her New York save really does (three cold loads today, 2 calculation workers)
| | T-6184 run | v5826 run (before) | T-6191 run |
|---|---|---|---|
| Save opened, network known | 11 s | 11 s | 9 s |
| City data open, calculation starts | 11 s | 14 s | 19 s |
| Calculation pass 1 done | 63 s | 76 s | 76 s |
| Pass 2 done | 89 s | 108 s | 119 s |
| Pass 3 done for the city in view: **card goes** | 114 s | 137 s | 154 s |
| Pass 4 done: "Calculating trips" tag goes | not sampled | not sampled | about 174 s |

So opening the save is 6-10% of the card's wait, city data 0-6%, and the calculation 88-90%. Pass 1 is 37-46% of the
card's time, passes 2 and 3 21-28% each. The same save took 114 to 154 s on three loads.

## 1 and 3. Each bar, before and now
**Load card, before.** Worked out fresh every 0.1 s. The bar was three steps (open save, city data, calculate), each
given a slice of the bar sized by its *expected* time: this save's last load in this browser if any, else a fixed guess
(6% / 24% / 70%) until the network arrived, then a model. Inside a slice: open save by time against a 4 s guess; city
data by bytes downloaded and packs the workers said they had opened; the calculation by passes landed and time against a
pass model, or by the workers' own timing of their work units. A slice could creep to 98% but not finish early. The
fill shown was that fraction to the power 1.7, stopped at 50% until the workers' timing was "proven", then run to the
top in step with it; never backwards. Time left = each step's expected time minus its time so far (never under a fifth
of its time so far), summed. Before the save's network arrived, the calculation part came from *the previous game's*
network (a new empty game: 1 s). Unproven worker timing could only raise it. Then a smoother: a lower figure shown at
once, a much higher one (over 1.4x plus 10 s) jumped to, a slightly higher one slowed the count to half speed.[1]
*Recomputed from measured progress? Partly.* Yes every 0.1 s, and bytes, packs, passes and work units were real
measurements, but they were mixed with guesses (the 4 s, the 6/24/70 split, the last game's network, the model) and
the guesses dominated the first minute.

**Load card, now.** One stored figure: the time the card is expected to go. Set once: at the pick from this save's last
load in this browser (adjusted for worker count), else when the network arrives (about 10 s in) as packs left plus the
calculation model times this browser's pace (1.6 if it has never timed a load). Until then: "Loading 0%", no time.
After that it only counts down with the clock. It is lowered (never raised) by the workers' timing once proven. If the
clock passes it with the load not done, it is reset to the workers' figure (or a fifth of the time so far). Bar = time
gone divided by the whole expected time, same 1.7 power and 50% stop until proven.[2]
*Recomputed from measured progress? No.* Measurements only lower it; between, it is a countdown.

**"Calculating trips" after the card, before.** Every 0.1 s: a pass model to pass 4 (from the last calculation this
browser remembered, scaled by stops) and the passes as they landed; unproven worker timing could only raise it; same
smoother. Tag bar = time since the calculation began divided by (that + time left), 50% stop until proven. *Yes,
recomputed.* **Now:** one stored end, set from the model times pace when the calculation starts, lowered by proven
worker timing, reset when passed. *No.*

**A city's bar on the map, before.** Every 0.1 s: download (bytes), opening (packs the workers acknowledged, or time
against size) and its calculation (passes or worker timing), each weighted by its expected time; 1.7 power, 50% stop,
never back. Time left in its hover only once calculating (the calculation's), blank while downloading. A city in the
card's load copied the card. *Yes, recomputed.* **Now:** its own stored end when first listed (packs left plus a
calculation model), replaced once if the calculation turns out to include it, lowered by proven worker timing. *No.*

**Status tag after an edit, before.** Time left = the workers' timing of the edit's work units, every 0.1 s (a held
edit behind it: plus as long again), through the smoother. Bar = time since calculating began divided by (that + time
left), 50% stop unless the timing is bounded. Map tiles and similar: the last such wait's length (3 s the first
time). *Yes, recomputed.* **Now:** the first figure becomes a stored end, lowered only when the workers' timing is
bounded, raised once for a held edit, reset when passed. *No.*

So: before today, every bar recomputed every 0.1 s, and the edit tag and city bars mostly from real measurements. The
load card was the one where guesses outweighed measurements early on.

## 2. Why the card said "a few seconds left" and then minutes
Two separate faults, both fixed or changed today.
- **Her original report (before T-5826, fixed at 14:51).** When a reload looked like it could use the kept result of
  the last session, the card was planned as "download, then 1.5 s to show". Download done = most of the plan done, so
  the bar ran to half in seconds and the time left was the download plus 1.5 s: "A few seconds left". The kept result
  was then refused (data or network had changed), the plan went back to the full model ("1 min"), the bar stayed at
  half because it never goes back, and the workers' first timing (3 min) replaced the model. The time left was not
  worked out from how fast the bar moved: bar and time left came from the same wrong plan.
- **After T-5826 (the v5826 run, card starts at 0 s):** "About 20 s" at 0 s and "About 10 s" at 1-11 s, because until
  the save's network arrived the calculation was priced from the previous game, an empty new game (1 s), plus the 4 s
  save-opening guess. Then "1 min" at 11 s (the model, 78 s, against 126 s real), "3 min" at 33 s (the workers' first
  unproven timing, 189 s), then 2 min, 1 min, 50 s, 40, 30, and the card went at 137 s. The bar showed 1% at 11 s,
  9% at 33 s, 36% at 73 s, 52% at 105 s, 74% at 130 s, then full.
- **Now (T-6191 run):** "Loading 0%" to 9 s, then "About 2 min" counting down, "A few seconds" at 135 s, passed at
  140 s, reset to "About 40 s", card at 154 s. T-6184 run: counted down to "About 10 s" and the card went at 114 s.

## 4. Smallest change that gives one method and a fresh best estimate
**The workers' timing measures the wrong end for the card.** It times the whole calculation (pass 4), about 20 s after
the card goes, and on her save it reads high near the end: in the T-6191 run it said 75 s left at 104 s (real: 50 s)
and 45 s at 139 s (real: 15 s). Followed every 0.1 s, the card would sit at "About 1 min" from 79 s to 114 s, then
"About 40-50 s" until it went at 154 s. The pass times do match the card: "passes still to go x the pass time measured
so far" lands within about 7% of the real end in all three runs once pass 1 is in (taking the later-pass ratio as 0.5-0.6).

**The rule, for every bar:**
1. Every 0.1 s, work out the time left fresh from what has been measured. Store only when the wait began.
2. Show it in today's words ("About 2 min", "About 1 min", "About 40 s", "A few seconds"). It may go up.
3. Bar = time gone / (time gone + time left), so 50% means half the expected time has passed. Never goes back.
4. While the estimate is still a guess, the bar stops at 50%. Drop the 1.7 power curve (only needed when the bar was
   step slices, not time).

**Where the time left comes from:**
- Card, save opening: this save's last load here minus time so far; else blank and 0% (as now, her OK).
- City data: bytes left at the measured download rate, plus opening time by size less what the workers have opened.
- Calculation before pass 1 lands: model x this browser's pace, minus time since it began, never under a fifth of it.
  This is the guess the 50% stop covers.
- After pass 1: passes still to go x measured pass time (pass 1's time x this browser's measured later-pass ratio,
  about 0.5-0.6 on New York, then the last later pass's own time), minus time into the current pass, never under a
  fifth of it. This counts as measured: the bar may pass 50%.
- "Calculating trips" after the card: the same, for pass 4. A city's bar: its packs plus that. Edit tag: the workers'
  timing, as before today (it does time the edit's own end).

**What she would see on New York (T-6191 timings, browser with no timed load):**
- 0-9 s: "Loading 0%", no time. (A save loaded before here: "About 3 min left" from the first frame, counting down.)
- 9 s: "Loading city data 6%, About 2 min left" (packs 10 s + model 126 s; expected end about 145 s).
- 19 s: "Calculating trips 13%, About 2 min left". Counts down with the clock; "About 1 min" from 55 s. The bar
  reaches 50% at 73 s and waits there.
- 76 s: pass 1 lands after 57 s; time left = 2 x 57 x 0.6 = 68 s (end 144 s). Nothing visibly changes: "About 1 min",
  53%. Counts down: 50 s, 40 s, 30 s.
- 119 s: pass 2 lands after 43 s; time left 43 s. Text goes up from "About 30 s" to "About 40 s" (the only rise).
- 119-154 s: 40, 30, 20, 10 s; card goes at 154 s with "About 10 s" showing; bar fills.
- Then the tag: "Calculating trips in 10 cities", "Less than a minute left", ends about 174 s.
On the T-6184 run the estimate drops at pass 1 (74 s left to 52-62 s) and lands on time at pass 2 (card at 114 s).

**Revert or fix forward.** Reverting T-6191 then T-6184 is clean (no later commit touches those files). It brings
back exactly the v5826 card (20 s, 10 s, 1 min, 3 min) and about a dozen separate rules: the 6/24/70 split, the 4 s
guess, the previous game standing in for the new one, the remembered last calculation, the 98% creep, the half-speed
smoother, the city weighting, the 1.7 power, the raise-only worker timing. It loses: the one shared rule all four bars
use (about 280 lines fewer), the end of the previous-game stand-in, and the 1.6 first-time pace that made the first
figure about right on her machine. Getting her ask from there means removing most of those again, which is T-6184.
Forward keeps the one shared rule and changes what it does: recompute every 0.1 s instead of store-then-lower, the
pass-based estimate for the card and the "Calculating trips" wait, drop the 1.7 power, and drop T-6196 ("Almost done"
and a 25% margin), which she said she doesn't like. **Fix forward is simpler.** About the size of T-6184.

Open calls for her: (a) the bar may pass 50% once pass 1 has landed (today it waits for the workers' timing to be
"proven", which on New York happened 32-73 s in); (b) the time left may go up, on New York by up to about 20 s, at most
twice (when passes 1 and 2 land).

[1] before: workers/demandProgress.ts `jobProgress`, `zoneProgress`; game/loadBarCore.ts `stagedFraction`,
`solveStage`, `solveGuess`, `nextLeft`, `barPlace`, `guessShown`; ui/StatusTag.tsx `leftNow`, `timedShare`.
[2] now: game/loadBarCore.ts `loadEnd`, `tickWait`; demandProgress.ts `jobProgress`, `zoneProgress`; StatusTag.tsx
`tickSolve`, `waitOn`. Runs: artifacts/trainworld/scratch/v5826, t6184, t6191 (samples and change files).
