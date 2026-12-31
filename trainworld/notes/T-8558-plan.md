# T-8558 plan: region achievement stars in the hover, more for big regions

Written 12-31 against master e935c0e71. Nothing here was run in the game. One landing. Launch after T-8554 lands: it edits
`docs/ui-windows.md` two lines above the sentence this plan changes, and `ui/achievements.css`, which this plan leaves alone.

Anita, 12-31: "lets say how many achievement points it gives. like 8 star or whatever if uve got 8 stars total from a
givenregion"; "maybe for a region with >10m trips it can be double and with >30m trips it can be triple"; on the shop:
"dont worry about balance i think we have a lot of room".

## Counts (master's registry, 4,950 regions)
- Over 10M trips a day: **160**, of which **40** are over 30M. So 120 regions give double and 40 give triple.
- Over 30M: Jakarta, New Delhi, Cairo, Manila, Mumbai, Shanghai, Dhaka, Tokyo, New York, Kolkata, Mexico City, Beijing,
  Bangkok, Seoul Capital Area, Shenzhen, Karachi, Guangzhou, Moscow, Los Angeles, Chengdu, Istanbul, Lagos, Lahore, London,
  Buenos Aires, Bengaluru, São Paulo, Ho Chi Minh City, Tehran, Wuhan, Paris, Surabaya, Comilla, Hangzhou, Shantou, Lima,
  Suzhou, Chennai, Osaka, Xi'an.
- One region at 50% gives 21 stars today; a double one 42, a triple one 63.

## Which trips
"Trips within <region>", the number the city panel shows, and the one the transit share is a share of. It is
`localTrips` in `registry.json`: at hand for every region without loading it, the same in every game and setting. It leaves out
trips to other places, which are only known once a game has calculated them.

It does move with world updates. From 12-08 to 12-12 alone 15 regions crossed a line, most falling from about 10.3M to 9.8M;
Bogota went from 31.0M to 29.5M on 12-23. Read live, players would lose stars. So the sizes are a fixed list.

## Model and invariant
**A region's stars are worked out from its best goal and a fixed list of big regions; the list only ever moves a region up.**
- `app/src/game/big-regions.json` has `double` and `triple`, each with `overMillions` (10 and 30) and `regions`, its ids. Every
  other region is single.
- `goalRules.ts` gets two functions: `goalStars(id, share)`, what one goal gives in that region (`GOAL_POINTS` times 1, 2 or
  3), and `regionStars(id, share)`, the sum of `goalStars` for every goal up to `share`.
- Everything that shows or adds a region's stars calls one of the two.
- Nothing simpler works: reading `localTrips` directly takes stars away on a world update, and storing the factor in saves
  needs a conversion for old ones.
- Track rules: 0 rows added, 0 removed. No goal in GOALS.md is touched.

## Changes
1. **`app/src/game/big-regions.json`** (new): `overMillions` and the ids below, sorted. The thresholds live only here: the script reads
   them, and the wiki pulls them with its JSON markers (`wiki/RULES.md` refuses a spelled out figure).
   - triple (40): ban bei ben bue cai chg chn com dha gua hag hoc ist jak kar kol lag lah lim lon lsn mai mex mos mum ned nyc
     osa par sao seo sha shn shz sur suz teh tyo wuh xia
   - double (120): ahm ale alg amm ank atl bad bag bar beo ber bog bos cap cas cha chc cho chs chz cic cix daa dal dam der det
     dll dog dor dua elm fai fos fra fuz gud gui gut hao har hef hon hos hyd isl jai jed jin joh kab kap koa koc koz kua kun
     kuw luc mad maj med mee mel mil mim mip mon mot nac nag nan nat ngo nin owe pat pes phl pho pue pun qin qua rio riy rom
     sai san sat sea sem shi shy sin snd snf sua sum syd tac tai tak tas tay taz tel thi tia tor uru var wdc wen xim yan yog
     zhe zho zib
2. **`app/src/game/goalRules.ts`**: `goalStars`, `regionStars`.
3. **`app/src/game/shop.ts` `points`**: the region part becomes the sum of `regionStars` over `bestGoals(stars, goals)`, in
   place of the count of stars plus the loop over goals. A game records every goal up to the share it reached at the same
   moment, so the best goal implies the lower ones.
4. **`app/src/ui/GoalTicks.tsx` `goalTip`**: `goalStars` for the city, in place of `GOAL_POINTS` by index.
5. **`app/src/ui/RegionGoals.tsx` `RegionGoals`**: the hover's `tip` adds a third line, `tipPoints(regionStars(...))`, for a
   region with a goal.
6. **`pipeline/big_regions.py`** (new, about 25 lines): writes the list from the working registry. Over 30M is triple, over
   10M double. An id already on the list keeps its place or moves up, never down. An id the registry no longer has passes
   its place to its successor in `zone-successors.json`. `--dry` prints only.
7. **Docs**: see Production files. In `docs/world-run.md`, "Zones removed" and "Start tiers" each get one sentence: run
   `big_regions.py` before a release that carries new world data, and after `zone_successors.py`. It is not in `freeze.GAME`:
   the orchestrator commits it by hand, so a bad figure in one freeze can't make a region big for good.

## Readers, from a search
Owner after this change: `app/src/game/goalRules.ts`.
- `GOAL_POINTS`: shop.ts:4, :62, :66 (`points`); GoalTicks.tsx:10, :28 (`goalTip`); wiki/points-and-goals.md:17-21 and
  wiki/achievement-shop.md:5 (the single amounts, still right as a base).
- `points(`: AchievementsView.tsx:142 (Total and Unspent); shop.ts `changePurchase`, called at clock.worker.ts:1016 (buying).
  Both follow by themselves.
- `goalTip`: GoalTicks.tsx (city panel ticks); CityDetails.tsx "Goals reached". Both follow by themselves.
- `bestGoals`: otherGames.ts:38, saveFile.ts:1230. Unchanged.
- The goal notice (Achievements.tsx `setGoalShower`) and the achievements list name no region stars today, so nothing to change.
- Server and account: the server counts only the achievements in the list, never region goals or star totals. No copy to update.

## Deletes
- The star count and goal loop in `points`, and the index lookup in `goalTip`. No old model stays.

## Players with goals already
Saves hold which goals were reached and when, never the stars. The new amounts count as soon as the game opens. Total and Unspent
go up or stay, bought hats stay bought, and no notice shows, because notices come only from newly recorded goals.

## What the player will see
- Hovering Hong Kong (19.5M trips, so double) at 30%, with the star drawn as in the medals' hovers:
  `Hong Kong` / `30% transit share` / `12 ★`. It would be 6 without the doubling.
- A region with no goal yet shows its name only, as now.
- With "Include other games" ticked, the stars are for the share shown, as the share line already is.
- In the city panel, a big region's goal hovers show 2 or 3 times the stars.
- The achievements Total goes up for anyone with a goal in a big region.

**Strings**: none new or changed. The hover reuses `achievements.goalToast` ("{share}% transit share") and the number with a
star from `tipPoints`.
**Changelog**, in the area of the item "water on the Region achievements map is now one paler shade": "region goals give double the achievement points in regions with over 10M
trips/day and triple over 30M. hover a region on the region achievements map to see how many it has given"

## Not asked for
- Should the hover also say what the next goal gives? The city panel's goal hovers already say it for 10% and 20%. Left out.

## Edit time and derived state
Edit time ok: a lookup per region with a goal, only when the achievements view, a hover or a purchase asks. Derived state: none
in the game. `big-regions.json` comes from the registry and may lag it; the only effect is that a region that has grown stays
single until the next refresh.

## Production files
- `trainworld/app/src/game/big-regions.json` (new)
- `trainworld/app/src/game/goalRules.ts#goalStars#regionStars` (both new)
- `trainworld/app/src/game/shop.ts#points`
- `trainworld/app/src/game/shop.test.ts#*`
- `trainworld/app/src/ui/GoalTicks.tsx#goalTip`
- `trainworld/app/src/ui/RegionGoals.tsx#RegionGoals`
- `trainworld/pipeline/big_regions.py` (new)
- `trainworld/docs/ui-windows.md` (Achievement shop: the 21 in all; Region achievements: the hover)
- `trainworld/docs/world-run.md` (Zones removed; Start tiers)
- `trainworld/docs/code-map.md` (the `goalRules.ts` line)
- `trainworld/SPEC.md` (the points a goal pays)
- `trainworld/wiki/points-and-goals.md` (one sentence under the table), `trainworld/wiki/achievement-shop.md` (the total at 50%
  is for a region under 10M trips)
- `trainworld/wiki/read/points-and-goals.md`, `trainworld/wiki/read/achievement-shop.md` (built by `tools/wiki_build.py`)
- `trainworld/changelog/next.json` (one item, added with the usual command)

## Tests and done command
- `shop.test.ts` must show: a single region with all goals gives 21, a double one 42, a triple one 63; `regionStars` at 30% for a
  double region is 12; every id in `big-regions.json` is in one list only. Its present figures stay as they are, since its made-up
  ids are single. A figure there that changes is a fault.
- Commands (the allowlist passes each for Gemini and Claude):
  - `npm run check --prefix trainworld/app`
  - `npm run test:ts --prefix trainworld/app src/game/shop.test.ts`
  - `node trainworld/checks/t4117-coarse-goals.mjs` (it loads `goalRules.ts` outside a page)
  - `venv/Scripts/python.exe trainworld/tools/wiki_build.py`
  - `node trainworld/checks/gates.mjs --change feature`
- One screenshot: the region map with the hover on a double region that has a goal. No benchmarks.
- **The worker can't run `big_regions.py`** (refused for both by the allowlist). The orchestrator runs it with `--dry` after
  landing: against this registry it must report no change.
- Fixture: none beyond the test's own objects. For the screenshot use the typical player save in `checks/player-saves.json`.

## Estimate
30-35 minutes. Similar: T-8513 (the same map, 46 lines added) took 77 minutes from launch to landing, T-8343 with T-8344 (131
lines) 86, both with the landing wait. Builder: Sonnet or Gemini Neon; every choice is settled here.

VERDICT: simplest
edit time ok
derived state: none
visible: as asked
controls: none new

## Settled after the check (12-31), overrides the text above
1. `big_regions.py` follows a removed id through every successor to one that is registered, as `zoneNow` in saveFile.ts does.
2. `shop.test.ts` also asserts that every id in `big-regions.json` is in `registry.json`.
3. `node trainworld/checks/t4117-coarse-goals.mjs`: run it on master first and give both results in the report.
4. Anita, 12-31: don't worry about shop balance. The amounts stand: double over 10M trips a day (120 regions), triple over 30M (40).

