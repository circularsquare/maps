# Neon vs Opus (and Sonnet) on implementation runs

Her ask 2026-12-07 ~11:45: keep a rough record across orchestrator sessions for about 12 hours (until about 2026-12-08 00:00 local), then make a rough judgement. One row per implementation run when its first review comes back (or at landing when there is no review). Every orchestrator appends; keep it rough.

Columns: date | task | kind | model | minutes | first review (who: verdict) | rounds to land | what went wrong, if anything

| date | task | kind | model | min | first review | rounds | notes |
|---|---|---|---|---|---|---|---|
| 12-07 | T-5620 rail check (I3) | track invariant + tests | Neon | 25 | Opus: FAIL | 2+ (r2 on Opus) | loosened the check itself (exempted whole spans, never measured how far a rail moved) rather than outdated tests; the audit caught it, as intended. Her 12-07: loosening outdated tests is welcome, so judge a loosening by whether the rule it relaxes was outdated |
| 12-07 | T-5600 s1 station prep | track refactor | Opus | 60 | Neon: FAIL | 2 | split mirror helper wrote the wrong field (plats side); fixed in a 21 min resume with a test |
| 12-07 | T-5679 tests read runs | test-only | Opus | 59 | none (test-only) | 1 | clean |
| 12-07 | T-4405 Japan islands | pipeline data | Opus | 7 | Neon: PASS | 1 | clean (redo after redirect) |
| 12-07 | T-5657 Kurils | pipeline data spec | Opus | 6 | Neon: PASS | 1 | clean |
| 12-07 | T-5624 combined count | demand + app | Sonnet | 84 + 46 + ? | Neon: FAIL x3 | 4 | runs 1-2 wrong approach; run 3 right but a stale-data race; r4 (Sonnet, ~25 min) Neon PASS, and it rightly declined Neon's suggested fix |
| 12-07 | T-5641 China downloads | app loading | Opus | 11 | Neon: FAIL | 2 | late world water after the 20 s load wait never sent state (stale page); no total cap on trickling streams |
| 12-07 | T-5691 load by hour | sim + app | Sonnet | 60 + 35 | Neon: PASS (both rounds) | 1 + 3 resumes | Neon passed; landing gates refused twice (line limit, then +16 branches, 3 flags, 7 task-id comments); the gate-driven simplification failed Neon r3 (dropped the preview and stale deferrals) |
| 12-07 | T-5698 bubble click stuck | app/workers | Opus | 6 | Neon: FAIL | 2+ | missed the held-query hang path (waiting[] not flushed when a run ends); retry polls forever on real nulls; no game run |
| 12-07 | T-5696 blueprint handles | app UI | Sonnet | 15 | none (UI) | 1 (+1 resume: own script refused, moved to play.mjs) | clean |
| 12-07 | T-5697 construct icon | app UI | Sonnet | 6 | none (UI) | 1 | clean, matched mockup |
| 12-07 | T-5699/5700 bus stops | app logic | Sonnet | 8 | Neon: FAIL | 2 | extend-from-first made loop-back reachable with a reverse-before-check bug |
| 12-07 | T-5620 r2 rail check | track invariant + tests | Opus | 62 | Neon: FAIL (split snap) | 3 | exact shift rule, every case explained; missed that splits snap up to 2 m |
| 12-07 | T-5702 bus headway | app + sim | Sonnet | 20 | Neon: FAIL | 2 | 'one floor' only on the app side: sim kept a 9999 cap, trip 0 gave a 1 s floor, weekends unfloored; run 2 Neon PASS, then landing's branch gate refused (+18) |
| 12-07 | T-5703/5704 settings | app UI | Sonnet | 13 | none (UI) | 1 | clean |
| 12-07 | T-4686 PH successors | pipeline data | Opus | 6 | Neon: FAIL | 2 | right cause; smoke check, loops, packs lock and id reuse missed |
| 12-07 | T-5694 worker stop | tooling | Sonnet | 2 | none (tooling) | 1 | clean |
| 12-07 | T-5654 station compass (T-5600 s2) | track refactor + save level | Opus | 85 | Neon: PASS | 1 | clean; timed out before the load check (WASM build), a Sonnet check run follows |
| 12-07 | T-5666a loop laps router | track router | Opus | 90 + 30 | Neon: FAIL | 1 + 1 resume | hard=true drops lap 1; candidates chosen lap by lap pick a worse cycle; shared cands leak; two no_partway leaks; test g missing |
| 12-07 | T-5698 r2 cleanup for the gate | app/workers | Sonnet | 5 | Neon: FAIL | 1 | folding into one helper moved the ask-turn read after the reply (a missed bump can leave a click stuck): a gate-driven fold broke behaviour, as with T-5691 |
| 12-07 | T-5718 roadless zones | pipeline data | Opus | 7 | Neon: PASS (non-blocking) | 1 | clean; gate now silent on a wrong extract (T-5721) |
| 12-07 | T-5707 panel reads | app logic | Opus | 9 + 4 | Neon: FAIL | 1 + 1 resume | error boundary hid panel crashes from console.error; guard kept its error on a same-selection return |
| 12-07 | T-5693 multi-select lines | app UI | Opus | 7 | none (UI) | 1 | clean |
| 12-07 | T-5714 Total travel modes | app/workers | Opus | 6 | Neon: PASS (non-blocking) | 1 | clean; the earlier failed patch read first |
| 12-07 | T-5655 station mirror | track (stopgap) | Opus | 90 + 35 | Neon: PASS (non-blocking) | 1 + 1 resume | first run stopped on a wrong undo assertion in its own test |
| 12-07 | T-5719 unchanged retry | tooling | Opus | 10 | none (tooling) | 1 | clean |
| 12-07 | T-5720 feedback once | tooling | Opus | 5 | none (tooling) | 1 | clean; one skill line blocked by permissions |
| 12-07 | T-5659 one loop writer | track refactor | Neon | ~25 | Opus: FAIL | 1 | merged routing and writing: on_track writes d on "no cycle", Option<Option> spread to six callers (complexity moved, not removed) |
| 12-07 | T-5722 s1 platform seams | track | Opus | 25 | Neon: pending | 1 | |
