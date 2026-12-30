**Keep T-8381 as it is. The run measured a case the change leaves alone on purpose, not the one in Anita's recording.** I read code and raw output only and ran nothing. Line numbers are master's unless marked "branch" (tree stack99).

**1. What `whole` counts**
- It counts edit answers carrying `forced:outside`, not blocks. `takeForced` (clock.worker.ts:710) puts all such time since the last edit on the next one.
- Only `runFollowUp("outside")` (clockFollowUp.ts:354) raises it, and only when a follow-up is waiting. The second full state right after it (`sendState()`, :359) is not counted.
- Paths that raise it, all through `sendStateOutside`:
  - Ground heights: clockGround.ts:276, then :291.
  - Road tiles: :659, then :291.
  - Water: a mask fetched again :402, the world's water :513, masks late at a load :800.
  - Street speeds that time a bus line again: :473.
- Whole builds after an edit that it does **not** count:
  - `forced:due`: an edit arriving after the hold limit, 30 s when paused or at 1x (clock.worker.ts:452, 460).
  - `forced:<kind>`: a save, a setting or another message that must run the follow-up first (:460).
  - `forced:edit`: an edit that can't join the waiting one (clockFollowUp.ts:82). `forced:again`: a retry after an error (:337).
  - Edits with their own state, such as passages and buildings (clock.worker.ts:657).

**2. What the 5 and 6 most likely are: ground landing while the next edit waits for its own water masks**
- The script clicks every 250 ms without a ghost first, on ground not fetched yet. Raw output: 24 edits (without) and 23 (with) were still unanswered when clicking ended.
- Queued edits run back to back, so a landing gets in only while one waits for its masks (`parkedOn(masksFor)`, :703). The earlier follow-up is set aside by then.
- The branch marks that time as `cs.handling` (branch clock.worker.ts:493) and runs the old code (branch clockFollowUp.ts:373, 397-407). So both builds do the same thing here, and 5 against 6 is noise.
- Heights or road tiles are the likely cause; the count can't tell them apart.
- Neither run finished: both hit the script's 140 s limit with 21 of 24 answered. The totals are cut off.
- **What would settle it:** print each counted answer's full `ms`. If `behind:its own ground and masks` is at least as long as `forced:outside`, the block ran inside the edit's wait.

**3. The plan read the recording correctly**
- I recounted: 21 edits, 138.5 to 477.6 ms, median 275. (The text holds 42 entries because worker and page each log one.)
- In those 21, the wait for own ground and masks is at most 49 ms, shorter than any block. So all 21 blocks ran between edits, as the plan says. In play the ghost has usually fetched the masks before the click.
- For that case the change does what it says: blueprint track's follow-up builds the network, so a landing joins it and it goes on in pieces (branch :372-386). From the third landing one more state is owed, with no block.
- The 7 s per block is not mainly save size: player-big has 336 lines, hers had 286. The likely cause is `patch=check`, which builds the network a second time (clockMain.ts:1083) and compares rows, plus 2 shared cores. I have not measured how much each adds.

**4. What next: keep it, and measure the right case**
- Don't extend it to the mask wait now. The recording has no such case, and that exception protects the order of Construct's charge.
- The note's "The new code should give 0" is wrong for its own script. Replace the script and that sentence.
- The run, on `artifacts/trainworld/scratch/t8267/play.save` (saved 12:55 on 12-29, six minutes before the recording was exported; I take it to be the same game):
  - Fresh start, **no** `patch=check`, 24 pieces over mountains (about 110 to 105 W, 38 to 41 N, each on new ground).
  - For each piece: ask its ghost with `c.preview`, wait for that, click, wait for the answer, then ask the next ghost at once. That ghost fetches the next ground while the last edit's follow-up waits.
  - End at 24 answers, with no time limit cutting it short. Log every `forced:*` key and `behind:its own ground and masks`.
- Run the same script once on each build. **Pass:** `forced:outside` above 0 on the old and 0 on the new. If the old also gives 0, no ground landed at the right moment and the run says nothing.
- **Drop the change only if** the new build still shows `forced:outside` on answers whose own ground wait is shorter than the block.

VERDICT: PASS (the change, for the recording's case, by reading; the game run is still owed)
VERDICT: FAIL (the measurement: wrong case, cut off at 140 s, check mode on)

DIAGNOSIS: The test's quick clicks without a ghost make ground land while the next edit waits for its water masks, where T-8381 deliberately keeps the old whole build, so 5 against 6 says nothing about the 21 blocks between edits in Anita's recording, which the change does remove by reading.

## Measured again, 12-30 01:05 (look agent, the run of section 4)

Copy of play.save, no patch=check, 24 of 24 answers in every run, two runs each. Without the change (looks3): forced:outside on 7 answers, 3,857 ms, and on 18 answers, 10,585 ms. With it (stack99): 0 answers in both. Own ground and masks 1 to 3 ms a run. Ground did land with the change: 8 blocks fetched in the second run, 6 of them inside its 1.3 s. The runs without took 33 to 60 s, with it about 1.3 s (previews waited up to 30 s without), so clicks and landings overlap less evenly. PASS. Script: artifacts/trainworld/scratch/t8381-measure/measure.js.
