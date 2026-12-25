# T-7780 plan: the full track tests run right after a landing, not before it (a three-day trial)

Anita, 12-24, on running them after landing: "was there a good reason we didnt do it? if not we can try it." The records show no reason against it; what was tried
before is one run for a round of trees (T-7324, landed 12-24), which stays.

**Why.** The landing's second full run failed 5 of 312 times from 12-15 to 12-24 and 0 of the last 100, while a sim landing waits 10 to 35 minutes for it.

**Rule: master's sim is either tested or being tested, and nothing leaves master (an 8800 rebuild, a release) until its sim is tested green.**

1. `finish` for sim trees: gates, the compile check, held saves, typecheck and WASM stay before the landing. The full Rust run moves after it. The builder's own
   full run on its tree stays as it is.
2. After a sim landing, one full run starts by itself on master's sim, in a build folder of its own, claiming cores like any test run. If master's sim moves while it
   runs, it finishes and then one more run covers everything that landed since. Never two at once.
3. Green: the tested sim tree's hash is written down, as `tested` is today. Red: the failing tests and the landings since the last green are written to one file, the
   orchestrator's inbox gets one line, and `finish` refuses further sim landings, except the one marked as the fix, until a run is green.
4. `ops/snap8800.py` and the release steps refuse a commit whose sim isn't recorded green, and say which run to wait for.
5. The trial ends 12-27: count red runs, minutes master stayed red, and minutes saved. More than 2 red runs, or one red over 2 hours, and it goes back.

**Builder settles:** where the run lives so it survives the session that started it (as `rebuildq.py run` or the board watch does), and how it stays idle when a
`finish` holds the cores. Reuse what exists; no new service.

**Not in it:** the gates, the number of tests, the build setting (T-7775).

## Production files
`checks/agent-tree.mjs`, `tools/agent_cargo.py`, `tools/ops/snap8800.py`, `docs/orchestrator/landing.md`, `docs/orchestrator/publish.md`

## Done
- `node --test` on the existing landing tests with new cases: a landing doesn't wait for the full run; two landings give one further run; a red run refuses the next sim
  landing and the 8800 rebuild; a fix is let through and green opens it again. No case takes over 20 s.
