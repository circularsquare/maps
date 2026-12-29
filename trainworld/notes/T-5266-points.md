# T-5266 · Hats for achievement points

**I’d unlock hats at fixed achievement totals in each game.** Every achievement helps, even if you never open the hats panel. The first hat comes with your first achievement.

The simplest model works. The save already remembers every achievement permanently. Add up their values and show the hats the player has earned. No wallet, purchases, ownership records or repairs after edits.

## One table to decide

Each tier earns its own points. Reaching 10 cities earns 4 altogether. Names are the game's English names. Hats are shown alongside the awards for comparison, with the total needed to unlock each.

| Achievement | Points earned | Hat | Points needed |
|---|---:|---|---:|
| Cities served · 2, 10, 25, 100 | 1, 3, 5, 8 | Cat ears | **1** |
| Trips per day · 1M, 10M, 100M, 300M, 1B | 1, 3, 6, 8, 10 | Flower crown | **4** |
| Busiest station · 500k, 1M, 2M, 5M | 2, 4, 6, 9 | Bunny ears | **9** |
| Busiest line · 500k, 1M, 3M, 10M | 1, 2, 5, 8 | Conductor’s hat | **12** |
| Over the border, Bullet train, City circles | 1 each | Cowboy hat | **20** |
| Bicontinental, Sea crossing | 2 each | Frog hat | **30** |
| Money train, Transit city, Grounded | 3 each | Wizard hat | **60** |
| Bus city, Tram city, Water city, Sleeper | 4 each | Gold crown | **250** |
| Longest road, String of pearls, Transfers world, Yacht, trainsfan | 5 each | | |
| Transit paradise | 6 | | |
| **Hidden achievements** | | | |
| Trans-Andean | 3 | | |
| All Japan, Orient Express, The Ghan | 4 each | | |
| Transcontinental, Trans-Siberian, Cape to Cairo, Silk Road | 6 each | | |
| Renfe, Trenitalia, Taiwan Railways, Australian National | 4 each | | |
| Turkish State Railways, LTA, Trenes Argentinos, Keretapi Tanah Melayu | 4 each | | |
| British Rail, Deutsche Bahn, Korail, Kereta Api Indonesia | 5 each | | |
| Ferrocarriles Mexicanos, Rede Ferroviaria Federal, Russian Railways, Vietnam Railways, Philippine National Railways | 5 each | | |
| Japan Railways, Amtrak | 7 each | | |
| China Railway, Indian Railways, Grand Tour | 9 each | | |
| Fehmarn Belt, Øresund, Gotthard Pass, Brenner Pass | 1 each | | |
| Strait of Messina, Bosporus, Kanmon Strait, Seto Inland Sea | 1 each | | |
| Strait of Dover, Helsinki–Tallinn, Irish Sea, Strait of Gibraltar | 2 each | | |
| Strait of Hormuz, Bab el-Mandeb, Tsugaru Strait, Qiongzhou Strait | 2 each | | |
| Sunda Strait, Strait of Malacca, Palk Strait, Cook Strait | 2 each | | |
| Korea Strait, Bohai Strait, Taiwan Strait, Bass Strait, Straits of Florida, Darién Gap | 3 each | | |
| **91 steps altogether** | **352** | **All eight hats** | **250** |

I weighted the size of the network, the difficulty of getting enough riders and the distance to build. I found no measured per-achievement player counts in the notes. The percentages in `trainworld/notes/T-3038.md:24–27` are examples. These weights are my estimates.

Exact names come from `trainworld/app/src/i18n/messages/en.json:153–228`. Rules and tiers are in `trainworld/app/src/game/achievements.ts:49–55,78–121,133–146,160–187` and `trainworld/app/src/game/crossings.ts:24–54`. Bering Strait has a translation but cannot be earned yet (`trainworld/docs/ui-windows.md:72–74`).

## When the hats arrive

I read the recorded game seconds in both benchmark saves and applied the table. These are actual games under the proposed prices. Days are game days.

- **Typical game**, 50 lines. Cat ears on day 191. Flower crown and bunny ears on day 694. Conductor’s hat on day 974. **12 points** at day 1,060.
- **Long game**, 336 lines. Cat ears on day 2. Flower crown on day 7. Bunny ears on day 1,026. Conductor’s hat on day 1,074. Cowboy hat on day 1,222. Frog hat on day 1,635. **38 points** at day 2,305.
- **Gold crown** needs 71% of everything. All visible achievements together give 145. Even with every one, you need another 105 from hidden achievements.

The crown is **on the edge**. Neither large profits nor hundreds of lines come close. It rewards someone deliberately building around the world. I’m unsure how many players would ever reach it.

Evidence: `trainworld/checks/player-saves.json:2–13`, `artifacts/trainworld/perfbench/saves/player-typical.save` and `artifacts/trainworld/perfbench/saves/player-big.save` (binary headers, no line numbers). Day calculation in `trainworld/app/src/game/format.ts:382–384`. Two saves give examples, not a population average.

## Whose points, and what happens later

**Per game.** A copied network carries its achievements and hats with it. Nothing transfers back to another game. Sandbox gets every hat free. I’d give modded games free hats too, with no achievement points. Neither needs an account.

I found no personal collection across games. `trainworld/app/src/game/achievementCounts.ts:18–49,54–69` remembers which keys a browser reported and fetches worldwide counts. It skips sandbox, copies and modded saves. Tracking can be off. `trainsfan` alone uses hours across saves, and each game earns it separately (`trainworld/docs/ui-windows.md:51–56`).

**Unlock automatically.** Spending would make early hats compete with the crown. Keep each award's value and each hat's threshold fixed. A new achievement gives another way to reach the same total. A stricter rule leaves earned points alone. A looser rule awards newly met steps normally.

The worker already adds each key once (`trainworld/app/src/workers/clock.worker.ts:1040–1048`). Older saves catch up quietly (`trainworld/docs/ui-windows.md:97–101`). Give every award its value alongside its definition, independent of list order.

## What stays from the money design

Keep all eight drawings, previews on happy, tired and sad riders, all cities, free switches, existing accessories and roughly one rider in four wearing an enabled hat. Keep the proposed relative frequencies in `trainworld/notes/asks.json:13` if Anita approves them.

Remove the Finances shop, dollar prices, purchase confirmation, insufficient money message and cash deductions.

**This gives up the late-game money sink.** The original set cost $950B against $858B in the big save. Points leave every dollar untouched. If spending surplus cash is still the main goal, keep the money design. I wouldn't charge both.

`trainworld/TASKS.md:250–252`, `trainworld/notes/T-5266-first-design.md:7–36,42–49`.

## What the player sees

- Cities → Achievements, beside the existing medal count: **“12 achievement points”**
- Each achievement's existing hover adds **“1 point”** or **“5 points”**. Keep hidden achievements hidden as today.
- Below the achievements, **“Hats for riders”**. Show all eight pictures and names from the table.
- Locked cowboy hat: **“20 achievement points”**. Hover: **“8 more points to unlock the cowboy hat.”**
- Earned hat: **“Show cat ears”**. Preview hover: **“Riders in all cities can wear these.”**
- Sandbox and modded games: the same hat switches under Settings → Faces, without prices. Make the switches available there in ordinary games too.

Keep leaderboard Points separate. Existing placement and wording rules: `trainworld/app/src/ui/inspector/AchievementsView.tsx:72–95`, `trainworld/app/src/ui/Achievements.tsx:60–68`, `trainworld/docs/text-style.md:23–30,43–49,130–141`.

## Production files

Estimated **150–210 added lines for points against 190–270 for money**, excluding the eight drawings, tests and translations. These are planning estimates. The money version additionally needs purchase handling and saved ownership (`trainworld/notes/T-5266-first-design.md:72–79`).

- `trainworld/app/src/game/achievements.ts:49–55,160–187,695–700` — award values and total.
- `trainworld/app/src/ui/inspector/AchievementsView.tsx:43–95`, `trainworld/app/src/ui/achievements.css` — points and hat previews.
- `trainworld/app/src/game/ui.ts:81,205,382,849–878`, `trainworld/app/src/ui/SettingsTab.tsx:173–174` — remember hats switched off alongside Faces, per browser.
- `trainworld/app/src/map/faces.ts:122–141,163–191,303,501` — choose an enabled unlocked hat when a face is born.
- `trainworld/app/src/i18n/messages/en.json:153–232`, `trainworld/app/src/i18n/context.json` — new player text and translation context.

**Save format unchanged.** Keep `achievements` exactly as it is. Visibility preferences follow the browser, earned hats follow the game. `trainworld/app/src/workers/saveFile.ts:30,211–213,393`, `trainworld/app/src/workers/clockSaveOpen.ts:43,403`.

VERDICT: PASS — unlock hats at fixed achievement totals per game if rewarding achievements takes priority over spending surplus money.
