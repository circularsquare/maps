# T-8264 — Keep modded scores marked and hidden

**Call made mid-build, 12-29 11:19 (orchestrator, to t8264):** Neon's review (artifacts/trainworld/review/t8264-T-8264-final-20261229111530407422-neon.md) has two mends, both right. 1. A committed unit test beside account.ts for the relaxed cases and their neighbours: a modded game sends figures; modded plus sandbox or copy sends only the notice; the beta build sends nothing; 400 and 426 fall back once without retrying every 15 s; 403 stops that game; a delete drops only what was sent or shared. 2. After an account switch, a notice for the new account must not keep the former account's e.sent and e.at, in the send path and in gameForShare. Fix it at one place if you can. Then typecheck, the test, gates, report with Fate: done.

**Is this the simplest model that works?** Yes. Keep one current score per game, with its existing permanent `modded` mark. Give the two readers of stored figures one shared eligibility check. No second table, score history, migration job or new public setting.

Anita’s decision is in `maps/trainworld/TASKS.md:240–242`. Earlier decisions are in `maps/trainworld/notes/T-3707.md:24–32` and `maps/trainworld/notes/T-3377-plan.md:51,67`.

## Calls of 12-29 (orchestrator, after notes/T-8264-check.md; they win over the text below)

1. Deleting a modded game also deletes its figures on the server: `dropOnce` in account.ts must not skip a game whose figures were sent as modded.
2. A game that is both modded and sandbox or a copy sends what it sends today: the notice alone, no figures.
3. An answer 426 (unpublished build) or 400 (older server) to a modded submission falls back once to today's notice, so the game is still hidden. No retry every 15 s.
4. Earlier community shares keep their snapshot, as documented.
5. A new game id, or deleting and sending again, can lose the mark only for someone forging requests. Accepted, as in T-3707.
6. Two halves: the server's first (a Claude subagent in shonei-server, which commits there; Astra's allowlist doesn't reach it), then account.ts. The deploy waits for Anita's word.

## Production files

- `trainworld/app/src/game/account.ts`

**The server's half is built** (shonei-server a862be8, not deployed). What it answers: a modded submission gets 200 with `listed:false`; 403 only on a sandbox or copy latch; an older server answers 400. The old notice keeps the stored figures.

## What happens today

Paths below are relative to `shonei-server` unless prefixed with `maps/`. I reviewed server commit `fc8ce53`.

- The game calculates day, weekday points, city points, profit and city profit in `maps/trainworld/app/src/game/account.ts:479–502`.
- A modded game sends only `{mode:"sandbox",modded:true}` to `PUT /trainworld/score/<id>`. It remembers the notice locally and stops sending figures. Sharing can send the same notice separately. `maps/trainworld/app/src/game/account.ts:452–470,504–510,521–570`.
- I checked the 0.5.2.1 publication commit `8337b7575` too. Its `trainworld/app/src/game/account.ts:496–500,527–528` has that same behaviour.
- The server accepts the notice without checking the published build or figures. It replaces the previous score with an empty marked game. Every subsequent normal submission gets 403. `trainworld.go:637–647,731–747,761–778`.
- Normal submissions replace the current figures. Each account has one JSON file, capped at 20 games, with atomic writes and a shared disk budget. `trainworld.go:86–96,124–140,514–529,546–583,779–818`.

## Readers and a test for each

Use one player with a normal game worth 100 and a modded game worth 900, another with 500, and a third with only modded games. Give each distinct city and profit figures.

| Reader | Code and expected test |
|---|---|
| Points and profit boards | `trainworld.go:249–283,287–325`. World, continent, country, region and city all use 100 or its eligible local value. No marked-only place appears. |
| Ranks, ties, own row and total | `trainworld.go:921–959`. The 500 player ranks first, 100 second. The marked-only player has no `me` row. Count is two. Repeat with a tie. |
| Board counts | `trainworld.go:962–975`. Compare every key and count with the same fixture without marked games. |
| Cutoff and administrative counts | `trainworld.go:978–986,1056–1059,1085–1094`. Both `people` and `would` exclude marked-only players. Resetting the cutoff never restores them. |
| Restart and opting back in | `trainworld.go:477–490,578–581,844–854,896–898`. Reload files and toggle participation. Results stay identical. |
| Profile | `trainworld.go:696–714`. `/me` returns settings and friend badge only. Assert unchanged response. |
| Percentiles and records | I found no separate Trainworld percentile or record reader. The current best per board comes from `trainworld.go:246–283`. Test the lower eligible best and unchanged rank denominator. |
| Community shares | `trainworld_community.go:1320–1349,1591–1605,1729–1732,1884–1889,1911`. Newly shared marked games have zero points, no score cities or day and never enter Biggest. Check other views and direct links. |
| Friends at `fc8ce53` | `trainworld_friends.go:432–465,539–543,614–626` and `trainworld_community.go:1835–1844,1860–1871`. Friend rows count visible shares, not scores. Test friends’ cards have no marked figures and share counts still work. |
| Moderation inbox | `trainworld_community.go:2287–2289`. Report a marked share and verify zero points and day. |
| Latch repair tool | `trainworld_latch.go:79–85,127–141`, `maps/trainworld/tools/ops/latched.py:39–52`. Marked games stay absent from the repair list and unlatching returns 409. |
| Storage and deletion | `maps/trainworld/tools/ops/check_resources.py:184,612`, `trainworld_games.go:1345–1356`, `trainworld.go:589–615`. Stored bytes still count. Deleting the game or account removes its figures. |

Achievement counts continue skipping modded saves independently. Test the existing exclusion in `maps/trainworld/app/src/game/achievementCounts.ts:39`.

## Proposed change

- Add `mode:"modded"` for a full score submission. Send the same figures and build stamp as normal. An old server rejects this unknown mode with 400 instead of accidentally listing it (`trainworld.go:637–643`).
- Keep the existing mark-only notice for old clients and when figures are unavailable. Send it promptly on transition, including from an unpublished page. Do not wait for settled figures to hide a previously ranked game.
- On the new client, ignore the remembered sandbox notice when sending modded figures. Include the mode in the send signature, so unchanged figures are sent on transition. Keep normal throttling, beta exclusion and genuine sandbox/copy behaviour.
- Apply normal figure validation and the published-build check to the new mode. Keep the existing 426 response. A rejected build can still send the mark-only notice.
- Store the new figures with `Modded:true` and the existing `Sandbox:true` compatibility bit. `Modded` remains the permanent reason. Return 200 with `listed:false`. An unmarked submission cannot clear the mark.
- A legacy modded notice marks the existing game in place and preserves its figures. Repeated notices cannot erase newer figures. A game already refused has only its mark left. Accept its next marked submission under the same ID. Lost figures cannot be recovered.
- Introduce one `twGame` eligibility method and use it in `indexGames` and Community’s score copy. Keep the existing cutoff separate. No individual board, friend or profile filters.
- Test old notice → new figures → old notice → attempted normal submission, including restart. Test invalid figures, unpublished builds, genuine sandboxes, copies and the existing 20-game eviction rule.

**On the edge — earlier Community shares.** `docs/trainworld-api.md:594–597` explicitly makes a share a snapshot. An earlier clean share retains its earlier clean score even after the live game becomes modded. I would preserve that rule. Its live leaderboard score disappears immediately. I am unsure whether Anita also wants historical clean snapshots withdrawn. That would change the existing sharing contract.

## Files, both repos

Estimated changed lines, excluding tests.

| Repo | Repo-relative path | Lines |
|---|---|---:|
| maps | `trainworld/app/src/game/account.ts` | 35–50 |
| shonei-server | `trainworld.go` | 35–50 |
| shonei-server | `trainworld_community.go` | 2–4 |
| shonei-server | `docs/trainworld-api.md` | 12–18 |

About 72–104 production code lines, plus documentation and roughly 150–220 test lines. Extend `trainworld_builds_test.go:149–195`, `trainworld_latch_test.go:54–87` and `trainworld_community_test.go:421–445`.

## Deployment and undo

- No database migration. Existing JSON already has both flags and all figure fields. Existing marked entries remain hidden.
- Wait for Anita’s word. Deploy the server first with `deploy/deploy.ps1` (`deploy/README.md:25–35,65`). Verify old and new requests locally before release. Publish the game through `maps/trainworld/tools/deploy.py:3–6,26–27`.
- Undo the game first, then restore the previous server binary. Existing marked figures remain hidden because the old readers recognise `Sandbox`. Old notices can erase retained figures again, so preserve a pre-rollback copy of the score files if retention matters.
- No player text changes. Keep **“Modded games are not listed”** (`maps/trainworld/app/src/ui/Leaderboard.tsx:78–81`, `maps/trainworld/notes/T-3707.md:81`).

Read-only review. No files changed, tests run or server contacted. I could verify the release source locally, not the currently served bundle.

VERDICT: PASS - one existing game record, one permanent mark and one shared eligibility check.
