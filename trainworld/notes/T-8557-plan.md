# T-8557 plan: a daily update keeps its place in Newest

Written 12-31 against shonei-server f485e5e, maps master 7427e09dd and tree t8524 (T-8524, not landed). Nothing was sent to a server. `community.go` below is `trainworld_community.go`.

## Simplest model and invariant
- **Invariant: an upload that says which share and rev it replaces either replaces exactly that one, in its place in Newest, or changes nothing.**
- **What tells an automatic update:** one optional field in the upload's `meta`: `"replaces": {"id": "<share id>", "rev": 3}`. Only the daily update sends it. Without it, the upload is a share by the button and works as today.
- **What is stored:** one optional time on a share, `placeAt`: its place in Newest when that is older than its last upload. Absent means the place is `at`.
  - Automatic update: `placeAt` = the place it had, `at` = now.
  - Share by the button, first or again: `placeAt` is cleared, so it moves to the top.
- **Why not simpler:**
  - `at` can't be the place. The game reads it as the time of the last upload: "Last shared" (`app/src/game/community.ts:235`) and the 24 hours between updates (`runDaily` in t8524's dailyShare.ts).
  - A bare `"auto": true` would keep the place but couldn't refuse. The server finds a share by account and game (community.go:1028) and makes a new one when there is none (:1031-1040).
  - The rev costs one comparison. It stops an update from overwriting a newer share sent from another device during the upload.

## Today's code
| Claim | Where |
|---|---|
| Newest sorts by `At`, newest first, one share per person | community.go:1753-1765 |
| Every upload sets `At` to now | community.go:1066 |
| The friends' list uses Newest's order | community.go:1840 |
| `meta` is read into a struct and unknown fields are ignored, so an older server ignores `replaces` | community.go:1269-1282 |
| The live game 0.5.2.1 sends game, release, name, copy, counts, zones and title, nothing else | `git show 8337b7575:trainworld/app/src/game/community.ts`, line 288 |
| All checks and the write happen under one lock, so a refusal there has no gap | `commit`, community.go:1015-1110 |

The live server is `efc018b` by notes/T-8270-deploy.md, older than the code read here. It reads `meta` the same way (its line 1279), so it ignores the field too.

## Every reader of a share's `At` (grep)
| Reader | Where | After |
|---|---|---|
| Newest, its search, and the friends' list | community.go:1755-1756 | reads the place |
| `mine`, bookmarked | community.go:1699-1700, 1714-1715 | unchanged: last upload |
| Biggest, equal points | community.go:1745-1746 | unchanged |
| The card's `at`, the inbox's `at` | community.go:1885, 2288 | unchanged: last upload |

Community's cards don't show a date (`sharedWhen` is used only at ui/Community.tsx:443 and 469, the player's own share), so Newest's order never disagrees with a date on screen.

## Changes: server
- `twShare`: the field `placeAt` (omitted when 0) and one small method that gives the place: `placeAt`, else `at`.
- `handleCommunityShare`: read `replaces` from `meta` and pass it on in `twShareWrite`. A malformed one is already refused as `bad-upload` "bad meta" by the existing parse.
- `commit`: with `replaces`, when the game has no share, or its id or rev differs, answer 409 `gone` before any file is written. Otherwise set `placeAt` as above. The existing undo after a failed index write restores the whole share, so it covers the new field.
- `selectLocked`: Newest sorts by the place.
- Left as they are for an automatic update: it uses one of the 3 shares a day, a hidden share stays hidden, and a share Anita marked Keep can be hidden by reports again (`Kept = false`, :1073), since the drawing is new.
- `docs/trainworld-api.md`: `replaces`, the 409 `gone` row, and Newest's order. `CLAUDE.md`, Community: one sentence.

## Changes: game, after T-8524 has landed
- `app/src/game/community.ts`: `makeShare` takes an optional `replaces` and puts it in `meta`. `lookDaily` passes the id and rev of the row it was given. `sendShare` passes nothing.
- `dailyShare.ts` needs no change. A 409 makes the send throw, which already means "nothing shown, look again in an hour". By then the player's list has no such share and nothing is sent.
- `docs/ui-windows.md` "Daily update": the update names the share it replaces, and the server keeps its place in Newest or refuses it.

## Existing rows and the order of deploying
- **Existing shares** need no conversion: no `placeAt` means the place is `at`, today's order.
- **Server first, games 0.5.2.1 or 0.6 without the field:** every upload counts as a button share, as today.
- **0.6 first, old server:** the field is ignored. Updates work and go to the top of Newest until the deploy. T-8524's own step for a share taken down during the upload still covers that case.
- **Server rolled back:** the older program drops `placeAt` at its next index write. Shares updated daily go up once. Nothing else is lost.
- deploy.ps1 builds from the whole folder, so this must be finished, tested and committed before the deploy, with nothing half-built beside it. T-8561 already waits for the deploy.

## Deletes
Nothing in this landing. Follow-up once the server is deployed: in dailyShare.ts, the step that deletes a share made by mistake (an answer with another id), `DailyDeps.remove`, its line in `lookDaily` and its test. The new server can't give that answer. Keep it until then, or 0.6 isn't safe on the old server.

## What the player will see
Newest in Community shows networks shared for the first time or shared again with the button. A network that updates itself once a day stays where it was in the list and gets its new drawing there. The friends' list keeps the same order. "Last shared" in the player's own Share network window still shows the time of the last update. If a player stops sharing on one device while another is sending an update, the network stays gone.

No player text. No changelog item: daily updates haven't been published, so no player has seen the old order.

## Edit time, derived state, goals, track rules
Nothing runs on an edit. No derived state: `placeAt` is stored once per upload. No goal is made less true. 0 rule rows added or removed.

## Tests
In `trainworld_community_test.go`, with `ctFixture`, `ctPlayer`, `ctShare`, `ctUpload` and a settable `s.now`:
1. Three people share in turn. The first one's automatic update keeps its place in Newest, with the new rev and the new `at`. A second automatic update still keeps it. The same share by the button then goes to the top, and an automatic update after that keeps the top place.
2. An automatic update for a share that was deleted answers 409 `gone`: no share is made, no file is left (`ctFiles`), and `left` in `mine` is unchanged. The same for one deleted and shared again (new id), and for an old rev, where the current drawing stays.
3. A share with no `placeAt` sorts by `at`, and the place is still right after the store is loaded again from disk (`newTwCommunity` on the same folder).
4. A `replaces` of the wrong type is 400 and changes nothing.

`TestCommunityNewestView` and `TestCommunityReplaceKeepsLikesAndId` must pass unchanged.

**How to run them**, in Git Bash (Go 1.26.10 is installed at `C:\Program Files\Go\bin`):
```
cd C:/Users/anita/projects/shonei-server
gofmt -l .
go vet ./...
go test -count=1 -run TestCommunity .
go test ./...
```
`gofmt` must print nothing. The Community tests took 25 s here, building included, and pass today. The tests answer requests inside the test program, so nothing reaches a server. The builder never runs `deploy\deploy.ps1`, ssh or scp.

For the game half: `npx --prefix trainworld/app tsc --noEmit`, `dailyShare.test.ts`, and one game run with T-8524's in-page account server (`artifacts/trainworld/scratch/t8524/setup.js`): the daily update's `meta` has `replaces` with the row's id and rev, and a share by the button has none.

## Done when
Both halves are committed, all Go tests pass, and the game run shows `replaces` on the daily update only. The task then waits for the deploy, on Anita's word.

## Server files
All in `C:/Users/anita/projects/shonei-server/`. They are not under the next heading because `tools/tasks.py` (`production_blocks`) refuses a launch that lists shonei-server paths there. T-8264 was split the same way.
- `C:/Users/anita/projects/shonei-server/trainworld_community.go`: `twShare`, its place method (new), `twShareWrite`, `commit`, `handleCommunityShare`, `selectLocked`
- `C:/Users/anita/projects/shonei-server/trainworld_community_test.go`
- `C:/Users/anita/projects/shonei-server/docs/trainworld-api.md`
- `C:/Users/anita/projects/shonei-server/CLAUDE.md`

## Production files
- `trainworld/app/src/game/community.ts#makeShare#lookDaily`
- `trainworld/docs/ui-windows.md`
- `trainworld/app/src/workers/clockPost.ts#postDiagram` (T-8566, same tree)
- `trainworld/app/src/diagram/view.ts` (T-8566)
- `trainworld/docs/ui-diagram.md` (T-8566)
- `trainworld/changelog/next.json` (T-8566)

## Time and builder
- Server half: about 30 minutes, Sonnet subagent in shonei-server. It can start now. It commits there only if its brief says so, by explicit path.
- Game half: about 15 minutes, after T-8524 lands. It can go in one landing with T-8566, which is also small and also waits for T-8524.
- These are estimates. T-8173, the last large server task, was planned at 50 minutes with ten test groups.

VERDICT: simplest

## After the check (orchestrator, 12-31; overrides the text above)

From `T-8557-check.md` (it could not read the server's code, so the server half gets its own review):
- With `replaces`, a **hidden** share is refused too: 409 `gone`, nothing changes. The game never updates a hidden share (dailyShare.ts `!row.hidden`), so this only closes the
  gap when it is hidden during the upload. One more test case. ("a hidden share stays hidden" above falls away.)
- A `replaces` with an empty id or a rev of 0 or less is 400 `bad-upload`.
- The share is found by account and game as today, never by `replaces.id`; missing, other id, other rev and hidden give the same answer.
- Anita's Keep is cleared by a daily update as by any upload: the drawing is new.
- Game half: the test command is `npm run test:ts --prefix trainworld/app -- src/game/dailyShare.test.ts`; the game run copies setup.js into its own scratch folder and logs `meta.replaces`.

**State 12-31 12:45:** the server half is committed in shonei-server (6c9e89f, test path a4b2ee0; not pushed, not deployed; all Go tests pass). Its Opus review runs after 13:00
(artifacts/trainworld/review/server8557-opus.md). Left: the game half, with T-8566, after T-8524 lands.

**Server review, 12-31 13:06: OK, nothing blocks the deploy** (artifacts/trainworld/review/server8557-opus.md). For the game half: `replaces` is a real id and rev or the
field is left out, never null (null counts as a button share), and the daily update keeps sending no name (the server saves a name before it can refuse).
