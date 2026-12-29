# T-8343 and T-8344 · A sound for achievements, the view in sandboxes, and points for each region's goals

One tree, one landing. The region goal's sound needs the new 50% goal's silent fill-in, and both tasks edit the same view, the
same strings and the same doc section. Built after T-5266 (points and hats) and T-8330 (arrival sounds) are on master; cited
code is in tree t5266 unless it says otherwise. Design: notes/achievements-round-2.md, approved by Anita 12-29.

**The rule.** An earned achievement plays one short sound with its notice, and a region that reaches a goal plays the same sound
quieter. Each region's goals pay 1, 2, 3, 5 and 10 points at 10, 20, 30, 40 and 50% transit, into the one total that buys hats. A
sandbox shows the achievements and earns nothing.

## What exists

- `map/buildSound.ts` `playBuild(kind)`: every one-off sound; checks the volume and that audio is open (`audioOut`), logs to
  `soundLog`, and plays the same kind once within `GAP_S`. Voices are in `map/buildVoices.ts`. Hooks from game code:
  `setRefuseHook`, `setLoadChimeHook` (`game/loading.ts`), set in `startBuildSounds`.
- `ui/Achievements.tsx`: one effect compares the save's achievements with those the game had when its first money state came
  (`known`) and queues notices in `waiting`; `AchievementToasts` shows them one second apart, folds more than three into one, and
  waits while a menu is up or the tab is hidden. An older save's fill-in never reaches `waiting`.
- `game/goalRules.ts` `GOAL_SHARES`, `goalsDue`: the only place that decides a goal is reached. The clock worker's `giveGoals`
  (`workers/clockWorked.ts`) records each in the save: the 10% one in `stars`, the others in `goals[zone][share]`. It skips
  figures that aren't final. A goal has no notice today.
- `game/shop.ts` `points(earned, bought)`: the only sum of points. Its two callers are the view and the worker's `shop` message
  (through `changePurchase`).

## Steps

### Goals and points

1. `goalRules.ts`: `GOAL_SHARES = [STAR_SHARE, 20, 30, 40, 50]` and beside it `GOAL_POINTS = [1, 2, 3, 5, 10]`, in the same
   order. `goalsDue`, `goalsReached` and the city view's "Goals reached" row read `GOAL_SHARES`, so 50% is given, saved and
   listed with no other change. `GoalTicks` draws only 10 and 20%, as now.
2. `shop.ts`: `points` and `changePurchase` take the saved record, `Pick<MoneyState, "achievements" | "stars" | "goals">`, in place of the
   list of keys. `points` sums the medals' awards plus `GOAL_POINTS` for each star and each recorded goal. Unspent stays the total
   minus the hats owned, never under zero. The view passes `moneyState.value`; the worker's `shop` handler passes `moneyState()`
   from `clockMoney.ts` (made on a click on Buy or Return only).
   - Nothing new is saved. The total is worked out from the save's stars and goals, so an old save's goals pay the moment it
     opens. Its 50% goals are recorded by `giveGoals` with the first final result, from what each region has then.
   - Goals are never taken back, so the total never falls and a hat is never unpaid.
   - An older version of the game keeps the 50% entry it doesn't know (`giveGoals` spreads the old record), so no level file.
3. `ui/GoalTicks.tsx` `goalTip`: one more line with the goal's points, left out in a sandbox. A medal's hover says its points the
   same way. It says "achievement points" because the city view has a row called Points, which is the region's score.

### Sound

4. `buildVoices.ts`: `medal(ctx, dest, t, level)`, about 0.6 s, from the marimba recording T-8330 adds (`sample("marimba")`).
   **Proposed sound:** a medal set down on a wooden table: one low, soft marimba tap and a faint ring of metal that is gone in half
   a second. One note, no tune. Silent if the recording isn't decoded.
   Two more on the sounds page: **Drum roll**, three quick quiet marimba strokes on one low note, the last one loudest; and **Bell**, one
   low, muffled stroke of the ferry's bell. All three start from a real recording, since she has turned down the made ones.
5. `buildSound.ts`: kinds `"achievement"` and `"goal"` in `BuildSound`. Both play `medal`, the goal at half the level (6 dB
   down). They share one gap of 3 s, so an achievement and a goal reached by the same change are heard once. Level: as loud as a train
   arriving, under the track click.
6. **The achievement's owner is the notice.** In the effect that fills `waiting`, the first notice of a batch gets `rings: true`; the
   notice folded from several rings if any of them did. `AchievementToasts` calls `playBuild("achievement")` as it shows a notice that
   rings. So several at once play it once, a hidden tab and an open menu hold it with the notice, and whatever has no notice is
   silent. The deletion hint, which uses the same notices, never rings.
7. **The goal's owner is `giveGoals`.** `WorkedFigures` gets `goal?: true`, set when it recorded a goal, except in a sandbox and
   except for the first final result of a game opened with lines in it (`fresh()` in `clockWorked.ts` holds that flag). So 50% goals
   filled in on opening are silent. The page's `onWorked` (`game/demandFeed.ts`) calls a hook set in `startBuildSounds`, as the load
   chime's is; the hook does nothing while the tab is hidden.
8. **The page for her pick.** Copy `artifacts/trainworld/scratch/t8330/index.html` to `artifacts/trainworld/scratch/t8343/index.html` and add a
   section "Achievement" with the three sounds, each with "Achievement" and "Region goal" buttons. Send its path as soon as it is ready;
   the orchestrator copies it over `artifacts/trainworld/t8224-sounds/index.html`, which is what http://localhost:8800/arrival-sounds/
   serves. The landing doesn't wait for her pick: the medal goes in, and another pick changes `medal` alone.

T-8224's interface sounds edit the same tables in `buildSound.ts`. Whichever lands second adds its own entries; neither needs the
other. These two kinds go in `soundLog`, as the other played sounds do.

### Sandbox

9. `AchievementsButton`: the medal shows whenever the game has a money state, whatever its mode. Its early return for a sandbox
   goes: `LeaderboardButton` already draws nothing while accounts are off.
10. `AchievementsView`: in a sandbox one line under the title. No totals and no shop, as now. The rings keep showing the figures. The
    count on the medal button shows what the game has ("0/42", or what it earned before it became a sandbox).

## Strings, for Anita's review

| Key | Where | Old | New |
|---|---|---|---|
| `achievementsView.sandbox` | one line at the top of the view, sandbox only | (new) | Sandbox games don’t earn achievements. (hers, period added) |
| `goalTicks.points` | second line of a region goal's hover | (new) | {n, plural, one {# achievement point} other {# achievement points}} |

Both need a note in `context.json`. English only; translations after she has seen them.

Changelog, two items, area `demand` for the second and `schematic` for the first (T-5266's area):
- "achievements play a short sound, and you can look at them in sandbox games"
- "each region's transit goals pay achievement points, with a new goal at 50%"

## Docs and wiki

- `docs/ui-windows.md` "Achievements": region goals in the shop paragraph's total, the sound with the toast, the sandbox line.
- `docs/ui-panels.md`: the goals paragraph (10 to 50%; 30, 40 and 50% are shown in the city view only) and "a sandbox has no medal".
- `docs/track-and-service.md` "Regions, points and stars": the fifth goal. `docs/ui-map.md` "Building sounds": the two kinds.
- `SPEC.md`: the goals sentence (add 50%, and that they pay) and the achievements sentence on sandboxes.
- `wiki/points-and-goals.md`: a marker for `GOAL_SHARES[4]`, and what each goal pays, with markers to `GOAL_POINTS`. Say "achievement
  points". `wiki/achievement-shop.md`: goals pay too, a region at 50% has paid 21 in all. Then `wiki_build.py` for `wiki/read/`.

## Tests and commands

Budget row: App logic. One game run: in a new campaign game the view opens; in a sandbox the line shows. That a sound played is read
from `tw.soundLog`.

- `app/src/game/shop.test.ts` (docs/ui-windows.md "Achievements"): its calls pass a record in place of a list; no expected number
  changes. Added: 19 stars and 2 goals of 20% pay 23 (the big player save), a region at 50% pays 21, and a hat bought with goal points
  comes off unspent alone.
- `checks/t4117-coarse-goals.mjs` holds as it is: its highest region is at 41%.

```
npm run test:ts --prefix trainworld/app src/game/shop.test.ts
node trainworld/checks/t4117-coarse-goals.mjs
npm run check --prefix trainworld/app
venv/Scripts/python.exe trainworld/tools/wiki_build.py
venv/Scripts/python.exe trainworld/tools/wiki_build.py --check
node trainworld/checks/gates.mjs --change feature
```

**Edit time:** nothing runs per edit or pointer move. `points` runs when the view draws and on Buy or Return. Goals are checked where they
are today, once per result.

**Done when** the goals of T-8343 and T-8344 hold, the three sounds are on her page, and an old save shows its goals' points on opening
with no sound.

## From the plan check (wins over the text above)

- `points()` takes a missing money state too (`moneyState.value` is null before the first money message) and gives 0.
- The silent first load (clockWorked.ts): `forgetWorked` sets the flag when the opened game has lines; `giveGoals` clears it only once `st.starsWait` is off and `st.stars`
  holds a final zone, never on an earlier empty pass. A sandbox plays no goal sound: read `mode` from clockState there.
- The page of sounds goes in the tree's own scratch folder (artifacts/trainworld/scratch/<tree>/), copied with `trainworld/tools/worker_copy.py`; the orchestrator puts it on 8800.
- Whether a goal reached also shows a notice is asked (a-2026-12-29-55); until Anita answers, build the sound alone, called from one place so a notice can join it.

## Production files

- `trainworld/app/src/game/goalRules.ts`
- `trainworld/app/src/game/shop.ts`
- `trainworld/app/src/game/shop.test.ts`
- `trainworld/app/src/game/demandFeed.ts`
- `trainworld/app/src/map/buildSound.ts`
- `trainworld/app/src/map/buildVoices.ts`
- `trainworld/app/src/ui/Achievements.tsx`
- `trainworld/app/src/ui/achievements.css`
- `trainworld/app/src/ui/GoalTicks.tsx`
- `trainworld/app/src/ui/inspector/AchievementsView.tsx`
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/app/src/workers/clockWorked.ts`
- `trainworld/app/src/workers/protocolWorked.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/changelog/next.json`
- `trainworld/docs/ui-windows.md`
- `trainworld/docs/ui-panels.md`
- `trainworld/docs/ui-map.md`
- `trainworld/docs/track-and-service.md`
- `trainworld/SPEC.md`
- `trainworld/wiki/points-and-goals.md`
- `trainworld/wiki/achievement-shop.md`
- `trainworld/wiki/read/points-and-goals.md`
- `trainworld/wiki/read/achievement-shop.md`
