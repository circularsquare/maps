# Load-time exploration: what is already done, where the time goes now, and what to try next

Read-only; nothing was edited or run. This session has no write tool and no plan-exit tool, so the plan is this message, not a plan file.

**Three premises in the brief are out of date.** The proposal starts from where the code is today.

- **"Every release throws away the cached trips."** Fixed twice. Since T-3926 (11-21) the key holds a hash of the demand code and data, not the build stamp (`app/vite.config.ts:261-293`, `workers/demandCache.ts:28-31`). Since T-4202 (11-24) an older demand version's result is shown while the new one calculates (`demandCache.ts:190` `noStandIn`). Measured then: NYC playable at 15 s instead of 170 s (91% off), Asia at 35 s instead of 237 s (85% off). T-4586 (11-28) extended this to market data changes.
- **"One solving worker on big saves."** T-3373 B (cities split across workers) is on by default since 11-30. In today's Stage 0 runs North America had 3 solving workers and Asia 2.
- **"A warm load still re-solves for 4-5 minutes."** True, but the card goes and the clock runs when the network arrives (`demandClient.ts:1101-1123`). The cost is CPU and memory, plus station clicks outside the city in view waiting for the fresh result.

## 1. Already done or ruled out

| Topic | Status | Where |
|---|---|---|
| Kept result survives code-only releases | done | T-3926 |
| Old result shown after a demand update or a market data run | done | T-4202, T-4586 |
| Kept result found before the network is built | done, but lost at every release (its key still holds the build stamp, `demandCache.ts:87`) | T-1539 |
| Card goes at a cache hit; card goes at the city in view's result | done | T-2560, T-421 |
| Card goes at crowding round 2, then refines to 3 | done, 12% off NYC | T-2879 |
| Focus pool solves the city in view first during a load | done | T-2045, T-2122, T-4501 |
| No pool cut and re-solve after the first result; no pack close and reopen during a load | done | T-4263, T-4202 stage 1 |
| Corridor table built with the packs; sparse-save load | done | T-4199, T-4182 |
| Card goes at round 0 | **refused twice** (lines up to 68% off on NYC; reaffirmed 11-27) | T-4395 |
| Two crowding rounds instead of three | **refused, "don't ask again"** | T-4093 |
| Service worker or offline cache | **refused** (can serve a stale build) | T-3815 |
| More worker-count tuning | **refused** | T-3373, 11-16 |
| Coarse detail by default on desktop | off "for now" (23% off a Tokyo load) | T-4157 |
| Stand-in when a city pack changed | refused 11-28 because cells may be renumbered | T-4586 |
| Kept result on phones or with intercity off | off, for memory (`demandClientCache.ts:117`) | T-2794, T-2867 |
| New performance work before 0.5's features are in | on hold by her 11-29 decision | DECISIONS |

## 2. Where the time goes now

| Phase | Asia / North America | What it is |
|---|---|---|
| A. Boot | 8 s, 40 MB download (was 60) | Not traced in code this session. |
| B. Save to map | 24-35 s; 64 s on North America today | Clock worker steps on Asia: water masks 9 s, street speeds 8 s, network into the model 5 s, a second network load when one mask was missed 3 s, terrain 2 s, then 10 s unexplained before the first state (T-4202). The steps run one after another (`clockGround.ts:668-684`, second load at `:715-720`). They share cores with every demand worker opening packs, which can double the time (T-4025). |
| C. Card | cache hit or stand-in: ends at phase B. Otherwise ends at the city in view's round 2 | On a big save nearly every city is one cluster (120 of 123 on Asia), so "the city in view's result" means the whole game. |
| D. The solve | 270 s North America, 316 s Asia today (dev server, 4 cores) | On Asia with 3 workers before the split: solve 76%, pack opening 23% (T-4202). |

I could not confirm whether the 64 s on North America counts from the import or from the page start.

**A warm reload or post-update load is now only phases A and B.** So phase B is the whole wait for most loads, and it has had the least work.

**When a player still gets the full cold load today** (from `demandClientCache.ts:165-222` and T-4585):
1. They quit before the last edit's result landed. The result is stored under the exact network and written only at a final (`demandClientPublish.ts:325`). On a big save a final takes 2-7 minutes after each edit, so this is probably the most common miss. This is my reading of the code; no field data confirms it.
2. An imported file, a shared save, a new device, or a shipped real-network start.
3. A data run rebuilt a city pack the save covers.
4. The set of cities or their detail level differs from the kept result (the test at `:193` wants an exact match).
5. Any phone, or intercity off.

**Two things in today's ledger worth an hour before anything else** (`notes/perf-ledger.jsonl`, `pre-v05-fd5468c4` against v0.4.7):
- Workers are badly uneven. CPU seconds per worker: Tokyo 184 / 75 / 74, Belgrade 839 / 348 / 142, NYC 57 / 35 / 32 (v0.4.7 NYC: 50 / 43 / 41). The wait is the busiest worker's, so Tokyo took 227 s where an even split would be near 120.
- Loads run more solves: Tokyo 1 to 3, NYC periods solved 6 to 12. Tokyo's load CPU is up 96%.

I have not found the cause of either.

## 3. Ideas, ranked

Savings are shares of the wait they belong to. Hours are rough and uncalibrated.

| # | Idea | Warm reload | After an update | True cold | Risk, to audit | Hours |
|---|---|---|---|---|---|---|
| 0 | One traced run each of warm, post-update and cold on North America; read the two ledger oddities | none | none | none | none | 2 |
| 1 | Keep the figures on screen under the current network at autosave or tab hide, marked as standing in | removes miss 1: about 85% off (202 of 237 s on Asia) | same | none | Old figures for minutes after load, the same lie as after an edit. A 8-16 MB write, so throttle it. A newly reached city must show bare. | 3-5 |
| 2 | Stand in when the city set or detail level differs, or a city pack changed (dropping the stored bubbles, the only part in cell order) | removes misses 3 and 4 | about 85-90% off after a data run | none | Check corridor rows and city splits never read cells. Reverses the 11-28 call, so her word. | 2-3 |
| 3 | On a hit, hold the demand workers' pack opening until the network is in; make the early lookup survive releases | maybe 30-50% off time to play (unmeasured) | same | none | Fresh result lands a few seconds later. | 3-5 |
| 4 | Phase B itself: fetch water, terrain index and masks together; no second network load; profile the 10 s gap | about 5-10 of 24-35 s | same | same seconds | The second load exists for price correctness: keep that invariant. | 3-4 |
| 5 | Fix the uneven split and the extra solves | none | fresh result sooner | up to 45% off Tokyo, 50% off Belgrade if even | Figures are exact across plans already, so low. | 2-4 to diagnose |
| 6 | Ship a precomputed result with each real-network start, built at publish | none | none | about 90% off a new player's first Tokyo or Kansai start (160-290 s today) | A publish step per start; about 10 MB each on R2. | 6-10 |
| 7 | True cold load: card goes at the focus pool's finished result for the city in view; the rest shows "calculating", clock capped at 4x | none | none | maybe 70% off Asia (unmeasured) | Her call. Not round 0: the city is solved to its last round, 0.3-3.4% off (T-2122). Long and intercity lines read low; distant lines earn nothing for minutes. | 6-10 |
| 8 | Move part of pack opening to the pipeline (T-898) | none | none | part of 23% | Measure after the split first. | 2 to profile |

**How this fits T-5382.** Idea 1 and her ghosting decision ("previous session's figures on load, full refresh after an update") are the same store. I would build idea 1 so its stored form is per city and per line, which ghosts can read later. T-5382 Stage 1 (helper worker holds only cities near the screen) also removes the helper's 54-68 s of pack opening during phase B, so it helps ideas 3 and 4. Idea 7 is the cold-load half of Stage 4 (rolling load).

**Order I'd suggest:** 0, then 1 and 4 (low risk, no accuracy call), then 5, then 3; ideas 2, 6 and 7 wait for her answers.

VERDICT: PASS (exploration only, no diff reviewed; the brief's cache-key premise is stale, and two regressions in today's ledger need a look)

**For Anita**

Questions
- When you quit before trips finish calculating after an edit, may the next load open with the figures you last saw and then update, instead of the full loading card? I'd say yes (idea 1).
- May a save open on last session's figures after a data run changed one of its cities, with that city's bubbles blank until recalculated? This reverses the 11-28 "full load" call. I'd say yes (idea 2).
- On a save with nothing kept (a shared save, a new device), may the card go once the city in view is fully calculated, with other cities showing "calculating" and their lines earning nothing for a few minutes? I'd try it on Asia before deciding (idea 7).
- Should the real-network starts (Tokyo, Kansai, Berlin) ship with trips already calculated, so a new player's first one opens at map time? It adds a publish step. I'd say yes (idea 6).
- Your 11-29 hold on new performance work until 0.5's features are in: do ideas 0, 1 and 4 start now, as T-5382's early stages did, or wait?
