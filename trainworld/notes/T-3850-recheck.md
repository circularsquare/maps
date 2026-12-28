**Simplicity & 12-28 decisions**
The 1a/1b model is the simplest that works (one opt-in toggle, pair-stored friendships in `social/graph.json`, whole-name search, no friend codes, no Add friend on shares). However, [T-3850-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3850-plan.md) still carries Landing 2a/2b (`trainworldMessages`, `Messages.tsx`, `trainworld_messages.go`, `FeedbackPanel.tsx` thread reuse, message limits/wording) and unsettled Open Questions 1-2; strip those before building 1a/1b.

**Code & reference check**
- `shonei-server` (1a): outside the allowed workspace in this run, so `trainworld.go:526,583-611`, `trainworld_community.go:70`, `trainworld_names.go:237-290`, `noritetsu.go:719`, and `deploy/shonei-backup.sh:16` could not be re-verified.
- [community.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/community.ts): `ShareView` (L23), `!BETA_BUILD` in `available()` (L70), and `sig`/`lineage` (L49-50) match. `plain()` (L180) is unexported and share-specific; `reportShare()` (L445) is hardcoded to share reasons (`fake-score`).
- [Community.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Community.tsx): `Card` (L133), `Detail` (L166, needed to open a friend's shared network), and `ReportAsk` (L380, hardcoded to `community.reportTitle` and share reasons) are unexported and need exports/props. `CommunityButton` (L399) has 4 callers (`Leaderboard.tsx:215`, `SavesPanel.tsx:668`, `SettingsTab.tsx:84`, `StartMenu.tsx:253`).
- [account.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts): `AccountConfig` (L45), `setDisplayName()` (L356), `startAccount()` (L678) match; `startFeedbackWatch()` (L271) is unexported and feedback-specific (follow its pattern for a friends watcher).
- [privacy.html](file:///C:/Users/anita/projects/maps/trainworld/app/public/privacy.html): backup wording moved to L146-149 (was L130-132); deleting-account list at L159-160 also needs friends added.

**Unclear to a builder**
1. **1a API contract**: no routes, methods, JSON payloads, error `code` strings, or inbox endpoints/tab ([feedback-inbox/index.html](file:///C:/Users/anita/projects/maps/trainworld/tools/feedback-inbox/index.html#L106-L111)).
2. **First display name**: L54 requires `PUT /trainworld/name`, but switched-off UI (L48) has only two sentences and a button; `FlagSetting` ([Flag.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Flag.tsx#L42)) only renames existing names. Specify a name input when `!boardSetting.value?.name` (like `ShareAsk`, [Community.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Community.tsx#L424-L452)).
3. **1b poll interval**: L50 adds a request dot on `CommunityButton`, but only Landing 2 (L74) specifies polling cadence.
4. **Verification & allowlist**: still missing exact commands, budget row, and how `shonei-server` edits/`go test`/local server run outside `maps` ([T-3850-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3850-check.md#L22-L25)).

**1b player strings vs [text-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md)**
- **Keep (pass):**
  - Tab/headings: `Friends`; `Requests`, `Your friends`, `Shared by friends`, `Blocked`
  - Signed out / switched off: `Sign in to add friends`; `Friends can see each other's shared networks here. People with friends on can find you by your name and see your flag.`
  - Buttons/states: `Turn on friends`, `Turn off friends`, `Add friend`, `Accept`, `Decline`, `Remove friend`, `Block`, `Unblock`, `Report` (reused), `Asked`, `Reported` (reused)
  - Search/empty/hover: `Find by name`, `Type the whole name`, `Nobody found`, `No friends yet`, `Your friends haven't shared a network yet`, `New friend request`
  - Confirms/report: `Turn off friends? Your friends list and requests will be deleted.` (`Turn off` / `Keep on`); `Remove {name} from your friends?`; `Block {name}? They can't find you or send you requests.`; `Report {name}?` (`Offensive name`, `Bothering me`, `Something else` [reused], `Send report` [reused])
  - Errors: `That's 10 requests today. Try again tomorrow.` (matches `community.errDaily`); `You have 20 requests waiting. Try again when one is answered.`; `You have 100 friends. Remove one first.` (matches `community.errTooMany`); `This person can't be added right now.`; `You can't send requests right now.`; `Friends is down right now. Try again later.` (matches `community.errDown`)
  - Account delete (`en.json:58` minimal edit): `Delete your account? Its games, its leaderboard entries, its friends and its noritetsu rides go too. Games in this browser stay.`
  - Privacy (1b sentences only): `Friends is off until you turn it on. While it is on, other players with friends on can find you by your exact display name and see your flag and how many networks you share. We store your friends, requests, blocks and reports.`
- **Fix:**
  - `Maple 🇨🇦` / `3 shared networks` -> render flag via `Named` (no emoji; `llm-isms.md` P-d) and ICU plural `{count, plural, one {# shared network} other {# shared networks}}` (`docs/localization.md`).
  - `You can add friends after playing with an account for 60 minutes.` -> `You can turn on friends after playing with an account for 60 minutes.{known, select, yes { You've played {time}.} other {}}` (matches `community.errNewShare`/`errNewLike` in [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L4031-L4032) and the `Turn on friends` gate).
  - `Don't harass people, pretend to be someone else, or ask other players for personal details.` -> `Do not harass people, pretend to be someone else, or ask other players for personal details.` (matches `Do not` throughout [terms.html](file:///C:/Users/anita/projects/maps/trainworld/app/public/terms.html#L32-L54)).
  - Missing confirm buttons for Remove/Block dialogs: add `Remove friend`/`Cancel` and `Block`/`Cancel` (reusing `community.reportCancel`).

VERDICT: FIX strip 2a/2b and settled questions, add 1a API contract, first-name input on Turn on, 1b poll cadence, client exports (`Detail`/`Card`/`ReportAsk`/`plain`), verification commands/shonei-server workflow, and the 4 string fixes above (and re-verify `shonei-server` lines where accessible)
