# The $1.19T profit row, 2026-12-19 (T-6523)

Read-only: public board GETs and code. Nothing written anywhere; the player was not contacted. Earlier diagnosis: notes/T-6523-diag.md.

## Where it stands
- Still #1 on World, Japan and Tokyo profit: $1,190,855,060,619 (Tokyo $1,190,790,206,756). #2 World $54.9B, #2 Tokyo $5.83B.
- **Same to the dollar as on 12-14.** A board keeps a game's last send, and any play moves the forecast, so this game has sent nothing for 5 days.
- Not in the first 50 on any points board, so its points are under 528M in Tokyo: at least 2,256 profit dollars a point. Every other row checked is 56 or under.

## How a profit gets on the board
- The page works out the weekday forecast's profit (`figures()` in app/src/game/account.ts, fares minus running costs and upkeep) and PUTs it to `/trainworld/score/<game>` with points, city points and city profits.
- The server (`twScoreRequest.check`, shonei-server trainworld.go) checks: signed in, Origin anita.garden plus a published build stamp (both public strings, so curl can send them), not latched sandbox/copy/modded, day whole, points 0-1e12, a city's points no more than the game's, profit within +-1e14 ($100T, 84x this row).
- Profit is never compared with points. Stored in `/opt/shonei/trainworld/scores/<account id>.json` (day, points, cities, profit, profitCities); boards rank each person's best game.

## Cause
- Not play as the game works today. Two fits, neither proven:
  1. The fare fault T-6523 found: riders chose by their home city's fares but were charged the stop's, so a city priced far above its neighbours could charge visitors fares they never weighed. Real and measured, but no test run came near $1.19T. **Fixed by T-6525 (landed 12-15, in 0.5.0.x).** The fare limit ($500 + $5/km, T-6532) is still open.
  2. A typed or edited send. The server takes the number on trust, so this can't be ruled out.
- Nothing seen shows cheating; don't describe the player that way.
- To settle it (read only, needs ssh to the box, not run): `ssh root@5.161.112.237 "grep -l 1190855060619 /opt/shonei/trainworld/scores/*.json"`, then read that file. Ordinary points beside the profit point to fares; tiny or round points point to an edited send.

## Removing it
- The only per-row tool: `/opt/shonei/trainworld/hidden.json` (deploy/README.md "Hiding a row"). Not run:
  1. Find the account id with the grep above (the file name), or beside the name in `/opt/shonei/trainworld/players.json`.
  2. Add it to the JSON list in `hidden.json` (append if the file exists; it holds e.g. `["u0123456789abcdef"]`).
  3. `ssh root@5.161.112.237 "systemctl restart shonei"`: the list is read only at start. A server change, so her word first, and not overnight.
- What it touches: that account's rows on **every** board, points and profit, now and for any later honest game, until the id is taken out. Nothing is deleted (scores, saves, Community shares stay). A restart drops in-memory counters (noritetsu mail allowance, rate buckets), as every deploy does.
- Not a fit: inbox "hide name" only shows "player" with the figure still up; the inbox boards cutoff takes everyone off until they send again.
- Without any action the row leaves only if the player sends again from 0.5 (its figure is replaced).

## Done 12-19 13:16 (her 12-19: "ok sure lets just hide their name. lol. if they reach out later and ask we can lift it")
- Account uc342fbceb991cf93 (score file scores/uc342fbceb991cf93.json) is in `/opt/shonei/trainworld/hidden.json`; server restarted; log: "1 hidden". To lift: remove the id from that list and restart.

## Would a server cap stop a repeat?
- The 200x rule (leave a game off profit boards when profit, or a city's profit, is over 200 x the game's points; one check in `indexGames`) would drop this row at deploy with nothing deleted. **She turned it down on 12-14 as "a bit hacky"** (ask a-2026-12-14-32) and chose the game-side fixes (T-6525, T-6532).
- Mirroring her own fare limit on the server instead (profit no more than about 2,500 x points: $25 a point in fares at $500 + $5/km, times the economy's 100) may **not** catch this row: by the public boards its ratio is only known to be at least 2,256. The real points in its score file decide it.
- No server check stops a forged send that makes up points too: every figure is the page's. Rows like this one get hidden by hand.
