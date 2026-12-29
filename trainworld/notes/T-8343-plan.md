# T-8343 and T-8344 · A sound for achievements, the view in sandboxes, and points for each region's goals

**Call made mid-build, 12-29 16:26 (orchestrator, to t8343):** Anita picked the achievement sound's tune on 12-29: a new four note style phrase called Rising, for now on the marimba with the harbor bell (the ferry's). Its notes, times and strengths come in trainworld/notes/T-8343-sound.md in the main checkout within the hour, with a vibraphone version she may prefer. Build the sound function so that a phrase (a list of notes with time, pitch, strength, instrument) goes in as data; the region goal plays the same at half the level. Don't wait for the file: carry on with the rest and put the phrase in when it is there.

**Call made mid-build, 12-29 16:31 (orchestrator, to t8343):** The achievement sound is ready: trainworld/notes/T-8343-sound.md in the main checkout. It replaces the plan's one note sound: one finished file of the whole tune, played with sampleVoice. Put in Rising on marimba with harbor bell; Anita may still pick a vibraphone version, which is a swap of the file. The list of notes as data that I asked for earlier isn't needed.

One tree, one landing. The region goal's sound needs the new 50% goal's silent fill-in, and both tasks edit the same view, the
same strings and the same doc section. Built after T-5266 (points and hats) and T-8330 (arrival sounds) are on master; cited
code is in tree t5266 unless it says otherwise. Design: notes/achievements-round-2.md, approved by Anita 12-29.

**The rule.** An earned achievement, and a region that reaches a goal, each show a small notice at the bottom left, and the notice plays
one short sound, quieter for a goal. Each region's goals pay 1, 2, 3, 5 and 10 points at 10, 20, 30, 40 and 50% transit, into the one
total that buys hats. A sandbox shows the achievements and earns nothing. (Goal notice with a star: Anita 12-29, "yes, small notice
with the sound just like an achievement. it can be a star instead of a medal.")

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
   down). Level of the first: as loud as a train arriving, under the track click.
6. **A goal's notice, from the worker that gives the goal.** `giveGoals` (`workers/clockWorked.ts`) already works out which goals were just
   reached, and nothing else writes them during play.
   - `WorkedFigures` gets `goals?: [zone, share][]`: the goals this pass recorded, one per region, the highest share (10 for the star). Left
     out when there are none, in a sandbox, and on the silent pass below. `work()` sends that message after `giveGoals` on every pass.
   - `onWorked` (`game/demandFeed.ts`), which already drops another game's answer, hands `msg.goals` to a function `ui/Achievements.tsx`
     registers (`setGoalShower`, as `setHintShower` does). It queues them in `waiting`. Nothing else plays or shows a goal.
   - **Silent on opening a game.** One flag in `clockWorked.ts`'s own state, `quiet`: `forgetWorked` sets it when a line is running
     (`LINE_COL.running` is 1 in some row of `lines_info()`), so a save with blueprints alone doesn't swallow its first real goal.
     `giveGoals` clears it on the first pass with `st.starsWait` off and a final region in `st.stars`. That pass records its goals, the old
     save's 50% ones among them, and sends none. The page's average day is only ever a whole final, so every region comes in that pass.
   - The mark is `Icon.star` in the accent colour, the look of a reached star in the city view. Bold: the city's name in the language now
     set. Second line: its transit share, in the words the goal's own hover uses.
   - `Toast`: `kind: "step" | "goal" | "hint"` in place of `hint`, and `open?: () => void`. `kind` picks the mark (medal, star, help); `open` is what a
     click does before the notice goes: the achievements view, that city's view (`tab` to Cities, `selection` to `{ kind: "city", city }`), or
     nothing for a hint.
   - More than three waiting fold into one, as now. Its words count what it holds: achievements, goals, or both. With goals alone it has the
     star, and a click opens the list of cities, which has the stars: `tab` to Cities, `selection` to null and `showCountries` to false, or a
     player who was on the countries list would land there. With any achievement in it, it opens the achievements view.
7. **The sound belongs to the notice.** The first notice of a batch gets `rings: true`, and a folded one if any in it had it. An effect in
   `AchievementToasts` runs when a new notice comes on screen, never inside `setShown`'s updater. If it rings, and no other notice but
   a hint is on screen, `playBuild` plays `"achievement"`, or `"goal"` for a goal's (a folded one with any achievement in it plays
   `"achievement"`). So several at once are heard once, and a hidden tab or an open menu holds the sound with the notice. A goal and an
   achievement from one change are heard once too, at the level of whichever shows first.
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
| `goalTicks.points` | second line of a region goal's hover | (new) | {n, plural, one {# achievement point} other {# achievement points}} (she is fine with it, 12-29) |
| (the city's name, no string) | goal notice, bold | (new) | London |
| `achievements.goalToast` | goal notice, second line | (new) | {share}% transit share |
| `achievements.moreGoals` | the folded notice, goals only | (new) | {count, plural, one {# more goal} other {# more goals}} |
| `achievements.moreBoth` | the folded notice, some of each | (new) | {count} more achievements and goals |
| `achievements.more` | the folded notice, achievements only | (reused as it is) | 5 more achievements |

Why not "London: 20% of trips by transit": the game already says "20% transit share in London" in the goal's hover and in the guide, and the
name on its own line saves the colon.

Each new key needs a note in `context.json`. English only; translations after she has seen them.

Changelog, two items, area `demand` for the second and `schematic` for the first (T-5266's area):
- "achievements play a short sound, and you can look at them in sandbox games"
- "a notice when a region reaches a transit goal, which pays achievement points, with a new goal at 50%"

## Docs and wiki

- `docs/ui-windows.md` "Achievements": region goals in the shop paragraph's total, the goal's toast (star, what a click
  opens, the fold), the sound with the toast, silent on opening a game, the sandbox line.
- `docs/ui-panels.md`: the goals paragraph (10 to 50%; 30, 40 and 50% are shown in the city view only; a goal reached shows a toast) and "a sandbox has no medal".
- `docs/track-and-service.md` "Regions, points and stars": the fifth goal. `docs/ui-map.md` "Building sounds": the two kinds.
- `SPEC.md`: the goals sentence (add 50%, and that they pay) and the achievements sentence on sandboxes.
- `wiki/points-and-goals.md`: a marker for `GOAL_SHARES[4]`, and what each goal pays, with markers to `GOAL_POINTS`. Say "achievement
  points". `wiki/achievement-shop.md`: goals pay too, a region at 50% has paid 21 in all. Then `wiki_build.py` for `wiki/read/`.

## Tests and commands

Budget row: App logic. One game run: in a new campaign game the view opens; in a sandbox the line shows; a region that
reaches 10% shows one star notice that opens its city view. That a sound played is read from `tw.soundLog`.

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
- The page of sounds goes in the tree's own scratch folder (artifacts/trainworld/scratch/<tree>/), copied with `trainworld/tools/worker_copy.py`; the orchestrator puts it on 8800.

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
