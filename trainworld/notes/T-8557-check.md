Note: `read_file` on `C:/Users/anita/projects/shonei-server/trainworld_community.go` was refused by the workspace permission check, so all `shonei-server` line numbers, `At` readers, and `efc018b` compatibility claims in [T-8557-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8557-plan.md) could not be independently verified from server code.

1.
VERDICT: simplest
rule: Newest in Community sorts networks by when they were last shared with the Share button, while a daily automatic update refreshes the network in place without moving it up; exceptions: none.
- Storing one optional `placeAt` on the share (absent = `at`) avoids migrating existing rows and leaves `at` as the last upload time for [community.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/community.ts#L235) (`sharedWhen`) and [dailyShare.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8524/trainworld/app/src/game/dailyShare.ts#L73) (`DAY_MS`).
- Sending optional `replaces: { id, rev }` in `meta` is the minimum needed to distinguish daily updates, stop a stale second device or a mid-upload manual share from being overwritten, and prevent recreating a deleted share. The old mid-upload delete fallback ([dailyShare.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8524/trainworld/app/src/game/dailyShare.ts#L83-L85)) stays only until the server deploy and has a named follow-up deletion ([T-8557-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8557-plan.md#L58-L59)).

2. edit time ok
- Nothing runs on track or map edits; all work is in Community upload/list handlers and [community.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8524/trainworld/app/src/game/community.ts#L300-L376).

3. derived state: none
- `placeAt` is written once per upload and read directly (falling back to `at` when 0); nothing is cached or repaired after edits.

4. visible: as asked; controls: none new
- Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L208-L210); no new UI, strings, or changelog entry. `sharedWhen` is only shown on the player's own share ([Community.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Community.tsx#L443-L469)), so Newest cards show no date that could disagree with the sort.

5. limits: ok
- No fixed speed/memory stop rule, no removed penalty/limit, and 0 track rule rows touched.

6. gaps: three small plan fixes + unverified server code
- **Hidden share race in `commit`:** [T-8557-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8557-plan.md#L41-L43) lets an automatic update overwrite a hidden share ("a hidden share stays hidden"), whereas [dailyShare.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8524/trainworld/app/src/game/dailyShare.ts#L41) (`!row.hidden`) and [ui-windows.md](file:///C:/Users/anita/projects/maps/.tw-trees/t8524/trainworld/docs/ui-windows.md#L536) explicitly forbid updating hidden shares. If a share is hidden by reports or moderation between `runDaily`'s second `read()` and `commit`, the server would overwrite the reported drawing and spend a daily share. Fix: in `commit`, when `replaces` is set, also answer 409 `gone` if the share is hidden (and add a test case for it).
- **Empty/zero `replaces` fields & ownership check:** [T-8557-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8557-plan.md#L40-L41) relies on JSON type-checking for malformed `replaces`, which accepts `{"replaces":{}}` or `{"replaces":{"id":"","rev":0}}`. Explicitly reject `id == "" || rev <= 0` as 400 `bad-upload` in `handleCommunityShare`. Also note for the server worker (since `trainworld_community.go` could not be read here): keep `commit`'s lookup strictly by `(authenticated account, game)`—never by `replaces.id`—so only the owner can name a share, and return the same 409 `gone` for missing/wrong-id/wrong-rev/hidden so nothing leaks about other accounts' shares.
- **Game verification commands & mock script:** [T-8557-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8557-plan.md#L88) cites `dailyShare.test.ts` (give the exact allowlisted command `npm run test:ts --prefix trainworld/app src/game/dailyShare.test.ts`, per [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210)) and [setup.js](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8524/setup.js#L22), which currently logs `['POST', meta.title, meta.copy, ...]` and does **not** record `meta.replaces`. The game worker will need to copy `setup.js` into its own scratch folder and log `meta.replaces` there.
- **Deploy orders & two devices:** Both deploy orders with 0.5.2.1 ([community.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/community.ts#L311), [T-8270-deploy.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8270-deploy.md#L8-L18)) and two devices updating the same share (rev mismatch -> 409 `gone` -> [dailyShare.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8524/trainworld/app/src/game/dailyShare.ts#L90) backs off 1h then sees `at` < 24h) hold up, subject to verifying `efc018b`'s `meta` decode and `trainworld_community.go`'s `At` readers in `shonei-server`.

goals: none further away
- T-8557 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L208), and no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is affected.

CHECK: PASS WITH FIXES
