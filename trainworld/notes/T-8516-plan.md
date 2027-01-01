# T-8516 plan: old saves converted by a frozen 0.6 sim

Written 2027-01-01 against master 3e9af1961 (save level 141; 0.6 writes 139). Paths start at `trainworld/`.
Marks: [C] counted, [M] measured today in Node, [R] read in code or notes, [G] guess. Scripts: `artifacts/trainworld/scratch/plan-t8516/` (`probe.mjs`, `fns.py`, `tests.py`, `sub.log`, `big.log`).

## Answer: don't do this now
It works, and the gain is too small for what it leaves behind.
- **The conversion is not the obstacle.** 30 old saves (levels 15 to 105) went through 0.6's published WASM and then today's [M]. In all 30 the same lines run, with the same stops and lengths, on the same total of rail. 27 come out byte for byte as when today's game opens them directly; in 3 some times and trains per hour differ (part 3, item 2).
- **The gain is about 3,300 of 140,000 lines** of the track model outside its test files, 2.4% [C], and nothing a player sees.
- **The pile starts again at once.** Two levels landed within three hours of 0.6, one with a new repair file (`world/old_marks.rs`), the other raising `END_GAPS_LEVEL` so that every 0.6 save is searched again. T-8633, T-8704, T-8699 and T-8713 each plan another [R]. Clearing those later means a second frozen file behind the first.
- **The best argument for it is only half true.** A converted save still holds track laid under the old rules, so new track rules must go on handling it. Only the repairs leave, not the old shapes.
- **It was closed twice as T-7803**: 12-26 (Anita: "check that these are all things that would actually be helpful to do") and "leave closed" on 12-29. Also hers, 12-29: "not that many people are converting from 0.4 so we no longer need to do anything that just helps people converting from 0.4."

**Do instead** (minutes, no landing of code):
1. Keep 0.6's sim so the choice stays open: copy `.tw-trees/rel06/trainworld/app/src/wasm/track/` (11 MB, same SHA-1 as the published file) to `artifacts/trainworld/frozen-sim/v0.6/`, before that tree is cleaned up. The commit alone (4728fa1f8) also allows a rebuild, if the same tools are still there.
2. Close T-8516 with this trigger: **reopen when a plan has to rewrite the old repairs to get its own change in** (a new track format, or stops and lines stored another way), and that part is over a day. Freeze the release that is live then, not 0.6.

The rest is the evidence, and the plan if you or Anita decide otherwise.

## 1. What could go, and what stays
| Part | Lines | Notes |
|---|---|---|
| Functions only old saves reach, in 26 files | about 2,990 [C] | by call graph from `open_save`, `reload_with`, `decode_read_at`; comments included. Biggest: `wasm/mend.rs` 343, `save/migrate_runs.rs` 352, `ways.rs` 305, `net/conns.rs` 226, `world/load.rs` 199, `save/frame.rs` 175, `wasm/saves.rs` 170, `legacy.rs` 147 |
| Inside functions that stay | about 300 [G] | the chain in `open_save`, the migration half of `reload_with`, flags set in `decode_read_at` |
| Blocks no longer written | up to 200 [C] | `LHO1 LMN1 LPC1 LTW1 LOS1 LTW2 LPF1 LPF2 LXS2 LLT1 LBO1`. Check first that 0.6 never writes `LOS1` and `LPF2` |
| Tests | 62 tests, 4,890 lines at most [C] | those that call a repair or set an older level. Many test a live rule on an old save and would need a new fixture, so perhaps half go [G] |
| Track rules | 1 row (E37), and half of E26 | of 117 |

Save levels: every gate below 139 (`OLD_*`, `*_LEVEL` up to `LINE_MODES_LEVEL` 138) goes. In the app almost nothing goes.
New code it needs: a worker, its loading, deploy and checks, 250 to 400 lines [G], and an 11 MB binary that no one can fix without the old tag.

**Stays:**
- All blocks 0.6 writes, `LLG1` (stations still offered a redraw), `legacy.rs#lay_bundles` (the real network builder uses it).
- The repairs since 0.6: `end_k_old`, `give_marks_to_lines`. `mend_one`, `relay_load_lines`, `undo_worse` may be wanted by the next one.
- `load_changes` and `LineNote` (the "lines stopped" card), for every later repair.
- The app's header conversions: zone ids, fares, ledgers, `ranAtSave`. The sim never sees the header.

**Who still holds old saves:**
- Community: all 107 saves we hold are level 15 to 41 [C]. The stored file never changes, so every "Open a copy" converts again.
- Account copies, backups and downloaded files: any level, converted when opened. The kept original (`old-model-<slot>`) stays as it is.
- Copied selections carry their own level and are repaired on paste, so they need the same route.
- The 61 real networks published with 0.6 are at 139 [C]: nothing to do. Shared maps (T-8719): not looked at; if they only take games saved by 0.6 or later, nothing to do.
- Our own tools: the typical save is level 41 and the big one 105, used by `perf_bench`, `walk`, `held-saves` and others. They would have to be brought to 0.6 once.

## 2. What a player pays
| | Typical (level 41) | Big (level 105) | Korea (level 41, slowest) |
|---|---|---|---|
| Convert with 0.6's file, seconds | 5.5 [M] | 5.6 [M] | 202 [M] |
| Open the result in today's game, seconds | 0.6 [M] | 2.8 [M] | 39 [M] |
| WASM memory, converting / opening the result | 33 / 33 MB [M] | 161 / 129 MB [M] | 491 / 366 MB [M] |

- Seconds are Node on this computer; "today's" is the local build, slower than a release build, so don't compare the two rows with each other. Korea's 39 s is odd: a file today's game saved itself opens in 7 s. Why: part 3, item 2.
- **Download**: 10.6 MB, **4.2 MB compressed** (gzip), once per browser, only for an old save. About 3.5 s at 10 Mbit/s.
- **Time**: converting costs what it costs today; added are the download and the second opening. On a phone perhaps 3 to 5 times these seconds [G], so 2 to 3 s more on the typical save and 10 to 15 on the big one, plus the download.
- **Memory**: no higher peak if the converting worker is closed before the game opens the result. The game then starts from the smaller figure, a small gain on a phone. No phone was measured.
- **Offline**: the game has no offline mode today (no service worker), so nothing is lost. A downloaded version would have to include the file. If the download fails, the save can't open until it is retried: a new failure with a new text.
- **Published folder**: `keep_assets.py` removes files older than the previous build, so the file needs a fixed folder of its own. 0.6's map data isn't needed: since T-8536 (in 0.6) which stations convert is read from the save alone. `r2_purge.py` may delete it.

## 3. What can go wrong quietly
1. **Buses get wrong times.** Opening a save times its buses on the packs' street speeds and stores the settled trains per hour, which the next opening keeps. Without `add_pack_streets` the converter would store figures for streets it never saw, and nothing would complain. So it must be fed today's packs through 0.6's reader, and that call's format can never change again, or the old data must stay. My run had no street speeds on either side, so it can't show this. 10 of the 30 saves have buses.
2. **0.6's figures stay, until today's code disagrees with them.** Trains per hour, departures and end waits are kept as 0.6 worked them out. A player who opened the save in 0.6 gets the same, so it is fair, but the result is no longer what opening it directly gives. Three of 30 saves show it, hours after 0.6 [M]:
   - Korea (level 41): 120 of 161 lines, at most 1.0% in a round trip and 0.3% in trains per hour, no train count changed. Helsinki day 97 (level 82): 5 lines by about 0.001%. Both come from code changed since 0.6, not from a level: they also differ with the later repairs skipped. Each version reopens its own file unchanged, so it isn't drift. I didn't find which change.
   - Community funbuhy4 (level 41): one line's round trip 14,822 s against 16,022, 13 trains against 14. This one comes from the levels after 0.6: with them skipped it is equal. T-8651's is the likely one.

   The gap grows with every change to train times, and nothing would report it.
3. **Two levels for one save.** The track becomes 139, but the header's checks (`LEGACY_04_LEVEL`, `ranAtSave`, the v0.4 card) need the original. Mixing them drops the card or the redraw offer with no error.
4. **The card is read from the wrong model.** After the second opening the list is empty (44 entries on the typical save, 0 after). It must come from the converter. Line ids and names matched in all 30.
5. **Trips kept from last time** are found by the saved network's bytes. The key must still be made from the original file.
6. **A fault in 0.6's conversion** can't be fixed on master. It needs a build from the 0.6 tag and a second frozen file.
7. **Levels above 141**: no risk in themselves, the converted save passes through them like any 0.6 save. That is also why the repairs grow back.

## 4. If the answer is yes anyway
**Invariant**: today's game only ever opens track at level 139 or later; anything older has been through 0.6's sim once.

**Trial, at most 2 hours, 4 cores** (the first half is done above):
- The 41 held saves and the 107 Community saves, each opened directly by master and through 0.6, with water, ground and street speeds from today's packs in both. Plus one copied selection from a 0.4 save.
- **Pass**: in every save the same lines run under the same ids, `held-saves.mjs`'s own `compare` finds nothing between the two, and the card's list is the same. Bytes may differ only in times and train counts, and each such save is traced to a change made since 0.6, as the three above would have to be.
- One line that stops, moves or is missing from the card, or one difference nobody can explain: stop, close the task.

**Landings**, one task each, 8 to 12 hours in all [G]:
1. **The converter, beside the repairs** (about 90 min). Old saves and old selections go through it; the repairs stay as they are. Goes out in an update and stays live for two weeks.
2. **Our own saves brought to 0.6** (about 90 min): held saves, typical, big, test fixtures. The originals stay for the converter's own check.
3. **Delete the repairs inside opening** (about 90 min): `mend.rs`, the chain in `open_save`, their tests.
4. **Delete the old format** (about 90 min): TWT4 to TWT6, `frame.rs`, `migrate_runs.rs`, the retired blocks, rule row E37.

Claude Opus for 1, Gemini Neon for 3 and 4. Until 3 lands both models exist side by side, so 1 must not start unless 3 and 4 are agreed.

**What the player will see**: a longer first opening of an old save, and one new message when the converter can't be downloaded. Nothing else.
**Edit time**: nothing is added to an edit. **Derived state**: none. **Rule rows**: none added, one removed. **Goals**: Saves 1 stays true only if the trial passes.

### Readers, from grep
    app/src/workers/clockSaveOpen.ts:378, 380, 405, 447   old model test, frame conversion, level to openNetwork, v0.4 test
    app/src/workers/clockGround.ts:848                    set_load_level
    app/src/workers/clock.worker.ts:700                   frame conversion of a pasted selection
    app/src/workers/clockMain.ts:961                      load_changes
    sim/src/track/wasm/copy.rs:117, 138                   a selection at its own level
    sim/src/track/wasm/join.rs:25                         real networks, each at its own level
    sim/src/real_join.rs:10, 12                           decode_at
    sim/src/bin/realsave.rs:907, sim/src/bin/realcut.rs:29   set_load_level
    sim/src/track/wasm/saves.rs:287, 300                  the level taken, decode_at

Owner of the choice "convert first": one new function in `app/src/workers/oldSave.ts`, called by `openSave` and the paste.

### Files of landing 1
`app/src/workers/oldSave.ts` (new), `app/src/workers/oldSave.worker.ts` (new), `app/src/workers/clockSaveOpen.ts#openSave`, `app/src/workers/clock.worker.ts` (the pasteClip part of an edit), `app/src/workers/clockMain.ts#restart` (the card's list), `tools/deploy.py`, `docs/architecture.md` section 11.

## Deletes
- In landings 3 and 4: the functions listed in `fns.out` in the scratch folder, apart from those under "Stays". Nothing now.

## 5. The question for Anita
Only if you want to go on; I would not ask it now.

> Saves from before 0.6 go through about 20 repair steps when they open. We could keep a copy of 0.6's simulation just for that: an old save opens in it once, then in today's game, and about 3,300 lines of repairs leave the code we work in (about 2% of the track code). The price: an old save takes some seconds longer to open the first time and downloads 4 MB more, and we keep an old simulation around for good, which your rule "no old model beside the new one" says not to do. Players would notice nothing else. Do you want that? I'd say no: new repairs have already started piling up since 0.6.

VERDICT: simpler exists: leave the repairs where they are, keep a copy of 0.6's sim, and close the task with the trigger above.
