*Note on scope:* Direct `read_file` access to `C:\Users\anita\projects\shonei-server` was denied by the tool permission check in this run. Server-side claims were checked against the `fc8ce53` snapshot in [artifacts/trainworld/scratch/t8173/review/](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8173/review/) (identical file sizes to `shonei-server` except `trainworld_games.go`, +25 bytes for the 6 MiB / 2 GB/day limits documented in [T-8270-deploy.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8270-deploy.md#L13-L19)); `f485e5e` itself and `shonei-server/CLAUDE.md` could not be read directly.

**Priority questions:**
- **Can a non-friend, removed, blocked, or departed person read a map or learn it exists?** No, with the small fixes in item 6. Every read/list/limit goes through `access(me, map)` -> `twFriendWorld.relation` ([trainworld_friends.go](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8173/review/trainworld_friends.go#L491-L511)), where deleted accounts (`fact.gone`), bans (`fact.banned`), blocks (`twFriendBlock`, which calls `part`), unfriending (`part`), and turning friends off (`part`) all return `twRelNone` or `twRelBlocked` (!= `twRelFriend`), and `addedAt >= friendsSince(a, b)` prevents re-befriending from reviving old shares. All non-access cases, deleted games, unknown ids and malformed ids return identical `404 gone` bytes. Good privacy catch over [T-5138-design.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5138-design.md#L92): `withMe` omits `people` so mutually-blocked friends of the same owner don't learn about each other ([T-8561-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8561-plan.md#L26)).
- **With the switch off, does the server answer exactly as today?** Yes for every existing route and `/noritetsu/config` (`trainworldShared` is omitted from [handleConfig](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8173/review/noritetsu.go#L732-L784) when off, `/trainworld/me` is untouched, delete hooks are no-ops on empty/absent data). The only difference is that the 4 new `/trainworld/shared*` paths return JSON `404` instead of plain-text `404`, and no released game calls them.

1.
VERDICT: simplest
- Simpler than [T-5138-design.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5138-design.md#L82): drops the cross-store `part` hook (which cannot run under `friends.mu`) in favor of storing `addedAt` per person and comparing with `friendsSince(a, b)`. One new Go file, one JSON file, one access function, no fallback or second model.
- rule: you can open a map only while its owner is your friend and has you on that map's list; exceptions: none.

2. edit time ok
- Server-only Go code in `shonei-server`; zero game/WASM/app edits. Server-side work is bounded by 20,000 maps total (~5 MB) and at most 20 `readGamesIndex` calls for `withMe`.

3. derived state: none
- `shared.json` stores only `{owner, game, people: {acct: addedAt}}`. Display names, flags, bans, friendship status (`relation`), and game metadata/revs are read fresh at each call. `deleteGame` and `deleteAccount` only tidy primary records; access still ends without them.

4. visible: as asked; controls: none new
- Server-only behind `SHONEI_SHARED_MAPS=1` (off by default); matches Anita's 12-31 instruction in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L221). No UI, strings, changelog, or wiki changes.

5. limits: ok
- No fixed speed/memory stop rules, no loosened refusals or track rules. Server caps (5 people/map, 20 maps/person, 20,000 maps total, 4 KB body, per-IP rate limiters) are explicit.

6. gaps:
- **Unverified direct repo state:** `C:\Users\anita\projects\shonei-server` could not be read directly (permission denied); checked against `fc8ce53` in `artifacts/trainworld/scratch/t8173/review/` and [T-8270-deploy.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8270-deploy.md).
- **20-map per-friend cap on list edits ([T-8561-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8561-plan.md#L68)):** Specify that `PUT /trainworld/shared` excludes the map being edited (or only checks newly added people) when enforcing the 20-map limit; otherwise an owner cannot edit a map's list if an already-listed friend has 20 shared maps.
- **`friendsSince` 1-second granularity ([T-8561-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8561-plan.md#L47-L48)):** `twFriendWord.At` is Unix seconds ([trainworld_friends.go](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8173/review/trainworld_friends.go#L305), [L325](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8173/review/trainworld_friends.go#L325)). Sharing, unfriending, and re-befriending within the same Unix second satisfies `addedAt >= friendsSince`. Note this boundary and ensure `TestSharedAccessTable` advances `*clock` before re-befriending.
- **`mine` with a missing game ([T-8561-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8561-plan.md#L62-L63)):** Filter out maps whose game is missing from the owner's `gamesIndex` in `mine` as well as `withMe` (handles a crash or `handleGameDelete` / `PUT` race).
- **404 vs 405 ordering ([T-8561-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8561-plan.md#L113), [L141](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8561-plan.md#L141)):** Ensure `sharedOn()` runs before method checking on `/trainworld/shared/` (so off -> `404` for all methods), and when on, `PUT .../save` returns `405` before checking map existence (so it never leaks existence).
- **Step 5 suite run with switch on ([T-8561-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8561-plan.md#L132)):** `newTwServer` ([trainworld.go](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8173/review/trainworld.go#L396-L416)) does not attach `community` or `friends`, and `sharedOn()` requires `friendsOn()`. Attaching only `s.shared` in `newTwServer` leaves `sharedOn() == false` in `twFixture` tests and only turns it on in `frFixture` tests; state that explicitly.
- **Worker allowlist for `go` / `gofmt` ([T-8561-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8561-plan.md#L147-L158)):** [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L570-L579) does not allow `go` or `gofmt`. The manual builder launch noted at L158 must also allow `go` and `gofmt` (not only writing in `shonei-server`).
- Verified OK: lock order (`shared.mu` last, safe inside `handleGameDelete` at [trainworld_games.go](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8173/review/trainworld_games.go#L1355) and `deleteAccount` at [trainworld.go](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8173/review/trainworld.go#L589-L595)), and `TestTwEveryRouteIsRateLimited` math (`+11` -> `+12` for +3 `twRoutes` and +4 `calls`, [trainworld_test.go](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8173/review/trainworld_test.go#L413)).

## Goals
- No `GOALS.md` goal id in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L220-L222).
- goals: none further away

CHECK: PASS WITH FIXES
