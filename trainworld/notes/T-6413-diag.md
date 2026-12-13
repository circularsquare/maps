# T-6413 diagnosis (read-only helper, 2026-12-13)

Premise: the tree's fix (`built` as an array in achievements.ts demandFiguresOf) is right, and the worker's NYC probe ran
master's code, so its "only the trip milestones" result says nothing about the fix.

What the probe tested:
- Server: the runner's own Vite for the tree on :6109 (runner.txt: "vite pid 22524 on :6109" at 10:43:00, game ready
  10:44:11). Codex started at 10:44:14 and edited achievements.ts after that. checks/dev-nowatch.mjs runs Vite with
  `watch: null, hmr: false` ("restart it after editing the app"), the page had already imported achievements.ts, and
  the worker never reloaded (it may not restart Vite, gemini_agent.py GAME_TEXT). So every `do` call ran the master module.
- Share: it replaced `mainDemandByDay[AVERAGE_DAY].cities` "nyc" with a final view (40M trips, 20M rail, split.train 50)
  and `intercity: null`. That is what demandFiguresOf reads: zoneViewsOf -> demand.ts zoneViews iterates `d.cities`,
  zoneView returns it unchanged when intercity is null. The fixture was read: `trips` came back 20,000,000.
- The result matches master exactly: `[...built]` (line 504) uses up the iterator, so trips 1M and 10M are met, and
  the later `for (const id of built)` loops (city steps and bus/tram/water at 549, nations and Europe at 579) see no
  cities, and `places` stays empty, so Grounded (intercity) never runs either.

Second cause? None found on master. metNow (achievements.ts) just copies `df.firsts`; no beta or mode gate on these
steps (sandbox only stops posting, in the effect after metNow). With the fix and this fixture, demandFiguresOf would
give city (50 >= 20), city50 (50 >= 50) and nation:US (100 * 20M / (3 * 327,534,599) = 2.04% >= 2), as long as
cityById("nyc").country is "US". Grounded can't be tested with this fixture (intercity null, so no corridors), nor can
bus/tram/water (they need line boardings by stop, boardingsByMode).

Next run: open the game after the edit (a fresh runner Vite on the edited tree, i.e. resume the worker so the runner
starts a new Vite and game), then the same fixture. Expect metNow to add city, city50 and nation:US to the two trip
steps. Cousin worth a task: any worker probe of its own app edit hits this; play.mjs reload can't help while Vite
doesn't watch. Either the runner restarts Vite on `reload`, or GAME_TEXT says the open game runs the code from launch.

VERDICT: probe setup
