# T-6336: why it was reverted for 0.5.0.1 (12-12, orchestrator 19)

Release check on 8800 (da5d91604): a fresh Sandbox start with Real world network = Osaka showed "Converting save from v0.4", counted lines 0 -> 160/171 in 36 s, then stayed at 160/171 (four runs, longest past 300 s, no page errors). One renderer at 100% of a core, memory creeping ~0.7 MB/s: the clock worker computing, not waiting.

Opus diagnosis (read-only):
- 86a33f4fc (before T-6336) served on the same page loads Osaka with 171 lines, 118 s after import. Current build stalls. New since 86a33f4fc.
- Native at master: osa.save through `load_real` (t6179_day324_loads_in_time) loads in 27.9 s, all 171 lines mended, lines 157-170 in 0.84 s. The hang shows only in the browser, which loads water masks, pack masks and the terrain index before `load` (likely trigger, unproven).
- Line 160 is one of Osaka's five lines whose stored path can't run (3, 4, 145, 160, 162). T-6336 newly puts them in `partway` -> `MidRun::UntilClosed`: mid-run crossover candidates in `lay_input` (wasm/turns.rs) via `mend_one`, `lay_line`/`try_turns`, up to 4 tries; before, `MidRun::Never`. Every loop is bounded (LAY_ROUNDS 32, 4 legacy tries, CYCLE_SETTLE_MAX 200k settles), so likely very slow capped searches on the mask-shaped network, not an infinite loop. The served WASM has stripped names, so no stack.
- T-6363 and T-6364 ruled out by reading.
- Live beta 96ab62b68 not affected (its real starts run no conversion or mend).
- Smaller option, untested in the browser: keep the rest of T-6336 and push to `partway` only when `dropped`, in `mend_old_cycles` (wasm/mend.rs).
- Other packs with T-6336 partway lines may stall the same way (lon, nyc, tyo, ber, fuk, hon, par, ngo, hij); only Osaka tried.
- Retest script: C:\Users\anita\AppData\Local\Temp\claude\s\796655644029\scratchpad\osaka-diag\oldbuild.mjs (`node oldbuild.mjs current 200`).

Reverted in 3c153c41c (code and docs; this note and notes/T-6336.md stay). What comes back: 23 of 25 real network LinePath lines stop again (osa 3/4/145/160/162, lon 69/71, nyc 31, tyo 64/81/95 ...); Asahikawa and Korea lose T-6336's mends. A re-land needs a browser load of every pack with partway lines, not only the native test.
