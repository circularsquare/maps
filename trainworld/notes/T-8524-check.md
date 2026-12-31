VERDICT: simplest

1. **Simpler model?**
   For a no-server-deploy landing, storing one localStorage map `game id -> { share, edit }` (presence = on, so old shares default off with no conversion) and reading everything else from `view=mine` is the simplest model. Putting it in `account.ts`'s `GameEntry` risks overwrites from `sendScores` ([account.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L406-L475)); putting it on the server is cleaner across devices and closes the upload race, but needs a server deploy (deferred to T-8557).
   rule: With "Update once a day while you play" ticked, a shared game updates itself once every 24 hours after you change it, when trips are final and you are in another tab or idle for 3 minutes, without using your last share of the day; exceptions:
   - browser-local tick, off on other devices: keep (avoids a server deploy; T-8557 can move/tighten server-side with 0.6)
   - only while away (tab hidden or 3 min idle): keep (without it, a ~12 s graph build on a 9,075-station network blocks active edits)
   - requires at least 2 shares left today: keep (without it, auto-updates could spend the player's last manual share)
   - skips if hidden or changed on another device: keep (without it, an update could republish a taken-down share or overwrite a title/copy change)

2. **Edit time:** edit time ok
   Nothing runs on an edit; the 1-minute check reads one map entry and one slot field. The [view.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/view.ts#L948) change removes work by posting `{ kind: "diagram", on: false }` on graph arrival instead of after layout, stopping `postDiagram()` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L1173), [clockFollowUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L161)) on edits during any share's layout. One graph build per day while away is bounded and the ~12 s return-mid-build caveat is stated up front in [T-8524-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8524-plan.md#L5).

3. **Derived state:** derived state: none
   `{ share, edit }` is a receipt of what was last sent, not a copy to keep in sync; title, copy tick, hidden, `rev`, `at`, and `left` are read live from `view=mine` ([community.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/community.ts#L217-L225)). (See Gap 1 below on `slot.edit` lag.)

4. **Visible extras & controls:** visible: as asked (note: [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L211) still has `{waits:Anita's word on the default, a-2026-12-30-62}` for default-on on new shares, and the plan flags the away-only caveat for her).
   controls: daily update checkbox in `ShareAsk` ([Community.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Community.tsx#L448-L491)) = "Let others open a copy" checkbox in `ShareAsk` ([Community.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Community.tsx#L474-L477), `<label class="check cm-copy-tick">`).

5. **Limits:** limits: ok
   No fixed speed/memory stop rule, no removed penalty/limit/refusal, and 0 track rule rows added or changed.

6. **Gaps:** gaps: 3 small code fixes + 1 minor citation slip
   - **Gap 1 (`slot.edit` lag & `undefined`):** `saveSlotsState`'s `slot.edit` only updates when `autosave()` calls `publishSlots()` ([slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L631-L655)), whereas `markEdited()` only updates `saves.editAt` in `clock.worker` ([slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L171-L174)). If a player edits and clicks Share again before autosave runs, recording `slot.edit` before drawing stores the pre-edit timestamp; the next autosave advances `slot.edit`, causing a redundant daily update 24h later. Also specify that `slot.edit === undefined` (pre-T-2037 save before first edit) must not fall back to `slot.at`, which advances on every clock autosave.
   - **Gap 2 (Step 5 quota re-check):** Step 5 re-reads `view=mine` for `id`, `rev`, `title`, `copy`, and `!hidden`, but should also re-check `left >= 2` (in case another device shared during layout) and clarify that `sharesLeft === null` (`left === undefined`) stops rather than sends.
   - **Gap 3 (`diagram/view.ts` second-asker race):** `giveShare(s)` resolves all callbacks in `forShare` ([view.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/view.ts#L940-L960)). If a daily update is mid-layout and the player clicks Share again (pushing a second waiter and re-posting `{ kind: "diagram", on: true, whole: true }`), the first layout finishing before the new `onDiagram` arrives will resolve the manual Share again with the stale first layout. Ensure a second asker supersedes/restarts or only resolves on the newer graph.
   - **Verified items:** Readers table matches master (`community.ts`, `Community.tsx`, `SavesPanel.tsx`, `view.ts`, `clockClient.ts`, `clock.worker.ts`, `demandClientMemory.ts`, `demandClient.ts`; note `slots.ts` is at `app/src/workers/slots.ts`). All done commands and `tools/changelog.py add` pass [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210) (lines 210, 279, 295, 305, 497). `dailyShare.test.ts` doc heading `## Community` exists at [ui-windows.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-windows.md#L474). Budget fits App logic (1 game run on typical save + 1 screenshot, with the 2-try stop rule). Minor citation slip: [T-8524-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8524-plan.md#L100) cites T-8270's probe; the mocked community account probe was T-3144 ([T-2887.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-2887.md#L373)).

### Hardest questions (a–d)
- **(a) Unexpected publish?**
  - *Two tabs / two devices:* Safe. `playingGameId()` requires `saveSlotsState.writable` ([account.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L434-L450)), which is false when another tab holds the lease or `cloudTaken === saves.activeSlot` ("otherDevice", [slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L180-L199)).
  - *Account switch:* Safe. `view=mine` is scoped to the signed-in account and matched by `row.id === entry.share`, and steps check that the account has not changed.
  - *Save copied or restored from backup:* Safe. Both `intoNewSlot` (file open / backup restore, [slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L239-L256)) and `saveCopy` create a new `slot-<uuid>` without the original `cloud.id` or `GAMES_KEY` entry, so `playingGameId()` will not match the original shared game.
  - *Taken down / renamed on another device:* Guarded by `view=mine` at steps 3 and 5, leaving only the upload POST window, mitigated by step 6 (delete if POST returns a new `id`) and closed by T-8557. (Note: couldn't verify `POST trainworld/community`'s response shape in `shonei-server` from this read-only maps workspace.)
- **(b) Away-only hitches & hidden tabs?**
  - *Hitches:* Mostly avoided, not strictly zero — returning mid-step during `postDiagram()` (~12 s on 9,075 stations) or `exportForShare()`/`forShare()` still waits for that in-flight step.
  - *Hidden tab finishing:* Yes in normal desktop browsers. `diagramForShare()` runs over `clock.worker` and `diagram.worker` `postMessage` and never awaits `requestAnimationFrame` ([view.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/view.ts#L728-L733), [view.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/view.ts#L995-L1073)). A 1-minute `setInterval` still fires under Chrome's background throttling (1/min); only OS/browser tab freezing (Memory Saver, mobile suspension) can stall it past `SHARE_WAIT_MS` (5 min), where it fails silently and retries later.
- **(c) "Last of 3 shares a day" counted like the server?**
  - Yes — it reads `left` directly from the server's `view=mine` response ([community.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/community.ts#L220-L222), [T-2887.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-2887.md#L359)), not a local counter. (Add the step 5 re-check from Gap 2.)
- **(d) Simpler way?**
  - Not without a server deploy (which is rightly split to T-8557).

## Goals
No goal id in the task's head tag.
goals: none further away ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58) checked; no refusal, rollback, or edit/loading regression).

CHECK: PASS WITH FIXES
