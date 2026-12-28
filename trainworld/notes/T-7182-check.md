**Simpler plan (questions 1 and 7): add the check to `checks/walk.mjs`.**
- **What walk already has:** `walk.mjs` opens saves from each 8800 build in headless Chrome, with a core claim, `due`, state and a hidden launch. `lib/play.mjs:188-243` already collects red banners there.
- **Why it sees none today:** the page is served on a random 127.0.0.1 port, and `localExtras.ts:8` turns the sweep on only for dev or port 8800. `?invariants=1` turns it on (`runtimeInvariants.ts:12`).
- **Changes, about 40 lines by my estimate, no app code and no new file:**
  - Add `invariants: 1` to the query at `walk.mjs:88`.
  - Add two or three held saves with no cameras: helsinki-day-121 (58 lines), boblovespi-489 (89), sao-paulo-925 (28).
  - After the shots, wait for the sweep, then read `window.tw.invariants()`.
  - Keep the count per save and cause in walk's `state.json`. Send an inbox message when a count rises, or when a save fails to load.
  - Add `app/src/workers` to `WATCH`.
- **The wait:** there is no "sweep done" signal, and the slow sweep does 5 lines a second (`clockInvariants.ts:14-16`). Bound the wait by line count: about 12 s for 58 lines and 18 s for 89, plus a margin for the layout.
- **What it loses:** one banner fixed and another added under the same cause in the same build cancel out. It also covers fewer saves.
- **What it gains:** it runs the real layout worker, so nothing in `clockInvariants.ts`, `linePlaces.ts`, `protocolState.ts` or `lib.mjs` needs restructuring.

**Fix first, in either form: walk's "newer commit" guard.**
- Walk last ran 12-15 (`artifacts/trainworld/walk/state.json`), and 648 watched files have changed since. `load-invariants.mjs`, called just before it by the same script, ran on 12-28.
- From the code, the cause is `walk.mjs:53`. It skips when `master !== commit` and the commit is an ancestor of master.
- 8800 builds are started with short hashes (load-invariants' state holds `a9364c9d2`), which never equal the full master hash. Master also had 663 commits on 12-28 alone.
- I did not run `due` to confirm, and I can't explain how the 12-15 run got past the guard.
- The plan copies this guard (step 6), so its runner would almost never start. Delete the guard; the 1-hour cooldown is enough.

**1.** simpler exists: a banner read in `walk.mjs`, as above.
rule: after an 8800 build that changed drawing, a held save with more drawing banners than last time is reported to the orchestrator; exceptions: the first run only records (keep, but print its counts). No player meets this rule.

**2.** edit time ok. `sweepLines` keeps the 1 or 50 line batches (`clockInvariants.ts:101`), and the runner is outside the game.
- Combining the two posts loses the sim's own breaks if the drawn check throws. Today they are sent first (`:107-109`).

**3.** derived state: `state.json` `places`, the last build's banners per save, refreshed on each recorded run. A comparison between builds needs it, but walk's state file can hold it.
- The plan calls the existing deciders, which is right. It does rebuild the worker's order (state, layout, take places, state) by hand in Node, and that copy must follow every later change to the layout.
- Its keys use piece ids. If a loader change renumbers pieces, every known banner is reported as new.

**4.** visible: as asked (nothing a player sees).

**5.** limits: ok. No fixed speed or memory limit, no track rule row touched, no refusal loosened.

**6.** gaps:
- **The copied guard** stops the runner, as above.
- **Silent failures:** a save that never loads leaves `checked` unadvanced and sends nothing, so it retries after every cooldown unseen. `load-invariants.mjs:215-220` does send a message.
- **Done command:** `worker_allowlist.py` refuses the `drawn-banners.mjs run` command for Gemini. Astra's rules list only checks that already exist, plus `<tree>-probe.mjs` (`worker_allowlist.py:501-506`), so the new script would run sandboxed, where its core claim may fail. `walk.mjs run --saves tallinn` is allowed.
- **No master result:** the plan doesn't give today's banner count on helsinki-day-121. "The old baseline is gone" is not measured on these saves after the drawing was replaced.
- **Run time is a guess:** "+50-80%" for the layout step has no measurement behind it.
- **Docs left out:** `docs/code-map.md:574`, `docs/orchestrator/publish.md:14-15`, `checks/INDEX.md` and the `snap8800.py` header.
- **Test:** no docs heading is named for the new test file, and it isn't added to `standing.mjs` `NIGHTLY`, so nothing named in the plan runs it after landing.

**7. Does it pay its way?** Not at about 190 lines.
- Agents' own game runs already fail on banners (`lib/play.mjs:250`, `play.mjs:411`). The 12-21 task sweep said DROP for that reason (`notes/task-sweep-2026-12-21-1.md:46`).
- The plan is honest that it would miss T-8185. That check belongs in T-8185, whose goal already asks for it, and once added to the sweep the walk would pick it up.
- The walk form is worth it mainly because it also gets the stopped camera walk running again.

**Goals:** T-7182 names no goal in its head tag. It would help watch Lines 2 ("A line's drawn path has no gaps at joins, on any save").
goals: none further away

VERDICT: FAIL - redo simpler: read the banners in `walk.mjs` with `?invariants=1` on two or three held saves, keep counts in its state file, and delete its "newer commit" guard

CHECK: FAIL
