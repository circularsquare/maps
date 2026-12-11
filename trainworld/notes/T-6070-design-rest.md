# T-6070 rest: saves below ENDS_LEVEL (design round, 12-11)

Read-only, against master 32b58c69b (part 1 landed); nothing run. Paths under `trainworld/sim/src/track/`.

## 1. Why the level-0 re-spread broke t1826
- **What the check loads:** this build's own bytes with the level dropped (t1826-saves.mjs:57), a clean network. Only
  the `None` re-spread differs between the 3/10 build and the 10/10 ones.
- **(a) Slot still "autosave" after the 'old' import:** the check's race. `importInto` (:61-68) stops at "loaded",
  but `intoNewSlot` publishes the slot only after its autosave (slots.ts:253-267); the 'old' assert (:144) never checks.
- **(b) `said` false on all three newer imports**, after the slot arrived. A newer file is refused before its network
  is read (clockSaveOpen.ts:316), so a slow load can't explain it. ToolNotes.tsx:248 shows `<Ask/>` in place of
  `<Notice/>` while an ask is open, and the check reads page text. Faces-only legacy ask ruled out, so the turnback or
  stopped-links notice (`mend_old_cycles` after the step moved rails); code can't say which.
- **Whose fault: mostly the game's.** That build laid every end, re-spread stations from scratch and left refused
  nodes' ends unstored, so a clean network changed on load (the plan's "a clean save changes nothing"). The check's
  race and page-text read only made it look like "a newer save opened".

## 2. Simplest model and invariant
- **Invariant: a load never moves a drawn rail. It only moves a station's push out of track eases and into the
  station's spread.** Every save below `PUSHFREE_LEVEL` goes through one step.
- **A save below `ENDS_LEVEL` first becomes the save it would have been at `ENDS_LEVEL`.** Its ends are stored once as
  it drew them, station push included: `end_eases(all, EndFrame::Drawn)`. That is master's `store_all_ends` as it was
  before T-5880 (368fd8dc9~1 `end_off` added `spread_push_at`). T-5880 switched that store to push-free laid offsets,
  and that switch made the 3 m break in these saves. It then goes through the landed `WithPushes` path unchanged
  (`ramped_ends`, `opened_spreads`, `apply_spread_updates`, `end_ops`).
- **Why it is the simplest:** one chain `None -> WithPushes -> PushFree` with no third branch, and no new rule. The
  only joints that get a push-holding ramp are the ones whose drawn rails meet only through a push. Those are exactly the
  joints the landed step already handles: opened, or refused and kept. On a clean network the drawn store equals the laid one, so it adds nothing and
  t1826 loads as on master.
- **Nothing simpler:** treating every end as laid is what broke t1826, and it re-decides ends a player pinned (R3).
  Keeping the plain laid store is today's break.
- **Which saves this touches.** Those that hold stored spreads (`LSS1`, level 67 up) and are below 73: Tallinn day 77
  (level 70). The NYC real save (level 0) has no `LSS1`, so `init_legacy_spreads` works out its spreads on load, walking
  past turnouts (spread.rs:1449). Its pushes already reach the extensions, and its drawn store should equal the laid one.

- **The ramp goes on the extension, never on the station's piece** (Neon check, T-6070-check-rest.md, confirmed on
  master 32b58c69b). In one pass `end_eases` eases whichever end of a joint comes first (ends.rs:196-207: singles,
  then `nt.ends` order). If that is the station's piece, it gets a ramp cancelling its own push. `spread_clear` then
  reads that piece in the laid frame (spread.rs:1351, :1368), sees its tracks cross (`a0 * a1 <= 0`, :1374) and
  refuses. So the station never spreads onto the extension, and the ramp is kept as stored. So the store runs twice. The
  first pass covers the ends with no station push on their own piece; the second covers every end, and a joint the
  first pass already met gives None (ends.rs:138).

## 3. Changes
- **world/load.rs#ends_push_free:** the `EndsState::None` arm (master load.rs:142-149) stores two drawn passes, each
  applied before the next (`end_eases` reads stored eases): first `end_eases(&LaidEnds { ends: unpushed, .. },
  Drawn)`, where `unpushed` is every live end whose piece has `spread_push_at(e, key, s, &[]).abs() <= 1e-6` on all
  its tracks there; then `end_eases(&LaidEnds::of(&all), Drawn)`. Then it falls through to the `WithPushes` code
  (Deletes: the arm's early return and own `PushFree` set, load.rs:147-148). About 12 lines.
- **Docs:** ends.rs `EndFrame::Drawn` (:32-34) adds "and a save below `ENDS_LEVEL`'s ends as it drew them, once on
  load" (`Laid`: "edit and mend"); net.rs `EndsState::None`, save.rs `ENDS_LEVEL` and save-levels/T-6070.level name the
  drawn store. No new level: part 1 isn't published, so 87 still names the first build with the step.

## Readers (grep, master 32b58c69b)
| Thing | Owner | Readers |
|---|---|---|
| `EndsState::None` | save/decode.rs:76 | world/load.rs:142; save/tests.rs:1861 |
| `EndFrame::Drawn` | ends.rs:74, :187 | world/history.rs:436 (refused preview); new: load.rs `ends_push_free` |
| `end_eases` | ends.rs:185 | load.rs:144; reroute.rs:392 (`end_ops`, reroute.rs:381); tests |
| `end_ops` | reroute.rs:381 | reroute.rs:98; mend.rs:131; history.rs:436; load.rs:216 |
| `spread_push_at` | drawn.rs:171 | wasm/stations.rs:1092; new: load.rs `ends_push_free` |
| `ends_push_free` | load.rs:134 | load.rs:99-100 only |

## What the player will see
Opening a save file from before 12-05 (her Tallinn day 77 file, say): track laid on past a station's end after the
station was placed now meets the station's tracks as it did when saved, with the station's S curve carrying on into it.
Today it loads with a 3 m break there. Where today's rules refuse that layout (a branch on the S), the track stays as
drawn. Saves from 12-05 on are already covered by part 1. No new text. Changelog: nothing new. Part 1's item ("Opening
an older save, track laid on past a station's end now joins its tracks cleanly.") already covers it.

**Edit time:** nothing per edit. On load, once, below level 73 only: two `end_eases` passes (master's store does one),
plus part 1's step over the ramped ends. **Derived state:** none new; same writers as part 1.

**Production files:** trainworld/sim/src/track/world/load.rs#ends_push_free, trainworld/sim/src/track/ends.rs#EndFrame,
trainworld/sim/src/track/net.rs#EndsState, trainworld/sim/src/track/save.rs#ENDS_LEVEL, trainworld/sim/save-levels/T-6070.level,
trainworld/sim/src/track/wasm/spread_tests.rs#t6070_old_station_ends_lose_the_push_on_load

## Tests
- **t6070_old_station_ends_lose_the_push_on_load, new case "pre-ends 2->2":** case 1's old state with every piece's
  eases cleared (as save/tests.rs:1857), decoded at `ENDS_LEVEL - 1`. The station's spread is restored to its own piece
  only (`old_spread`), so the drawn rails meet at `nb` only through the push. After load: `ext` has no eases, the spread
  carries onto `ext`, the rails meet at `nb` within 1 mm and match the T-5880 world within 1 mm every 10 m. The station
  piece has the lower edge id (laid first), the order that puts a one-pass ramp on it.
- **The same test, case "pre-ends clean":** the T-5880 world encoded with eases cleared at `ENDS_LEVEL - 1` loads with
  every station's spread unchanged.
- **save/tests.rs t5474_pre_ends_save_stores_ends_once_on_load:** unchanged and must pass (no station in its scene,
  so drawn equals laid). A new case failing: stop and report.

## Done command
- **Her island end first (part 1 skipped this step).** Load `tallinn-repro-day77.save` (level 70) in t5531. Report the
  joints the step changed, whether her island end is among them, and whether it was opened or refused.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `... agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`: breaks no more than part 1's
  run (NYC 0, Tallinn 0). Also list Tallinn's spread diffs; part 1 had 1.
- `agent_cargo.py wasm`, then `node trainworld/checks/t1826-saves.mjs <own vite>`: must pass 10/10.
- `node trainworld/checks/gates.mjs --change fix`. Budget: "Trip figures, sim". The orchestrator's NYC figure diff
  at landing is expected to show no change (NYC has no stored spreads).

## Estimate and builder
About 15 lines of code and two test cases. The time is mostly the full suite, the WASM build, t1826 (3 min) and
t5531. **About 35-45 min, Gemini Neon.** Resume t6070's Neon if it is still at hand: it has the code and the cases.

## 4. Check fix (separate small tooling task; not needed for T-6070)
t1826-saves.mjs: (a) an import that should open waits for `active !== was`. (b) The 'old' assert adds a new slot and
no open ask (`ask.peek() === null`, its text in the detail); checked, not answered, so a game change is named.
(c) `said` reads `window.tw.noticeLog` (T-5237), not page text. About 12 lines, Sonnet, 15 min.

## Unsure
- If she opened a pre-12-05 file between T-5880 (12-10 15:36) and part 1, the slot was re-saved with a push-free laid
  store. Its extension then has no ramp at the joint, so neither part sees it, and the break stays. That is about a
  day's window. The only fix would be treating every end as laid, the route that broke t1826.
- Whether `Drawn` reproduces the pre-T-5880 `end_off` exactly at linked single ends (E16). The new 2->2 case and t5531
  on Tallinn would show it.
- Part 1 has the same refusal for `WithPushes` saves that already store a ramp on the station's own piece (her
  Helsinki day 105, nodes 593/621). `spread_clear` refuses, and the ramp is kept: the rails stay joined but not
  push-free. Separate from this rest. A follow-up only if t5531 or her island end shows one.

VERDICT: simplest
