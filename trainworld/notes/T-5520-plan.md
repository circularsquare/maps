# T-5520 · Plan

## Calls (12-29): a much smaller change; these replace "Smallest change", "Player text" and the file list below

The full version touches 15 files and the server for a message few players ever see. Two things help a player: the number of the limit, and what still works.

1. **Account.** `cloud.tooBig`: "This game is too big to keep on your account." -> "This game is too big to keep on your account. The limit is {limit}." with the limit formatted in code from `MAX_SAVE`. The cards, the crossed cloud and the yellow dot all show this translated text; two of the hovers put in raw English today, which goes.
2. **Sharing with a copy.** When only the copy is refused, new `community.errCopyTooBig`: "This game is too big for others to open a copy. You can still share the diagram." When the drawing itself is refused, `community.errTooBig` stays as it is.
3. **Nothing on the server**, no measured excess, no new field in a save or an answer. An unknown refusal keeps the general text.
4. Tests: the copy refusal and the drawing refusal give their own text; the dot's hover is translated. One screenshot of each new text.
5. T-8270 is on master (6 MiB). Both texts go on Anita's review list.
6. After the check (12-29): the account text gets a new key, `cloud.tooBigLimit`, and `cloud.tooBig` is dropped with `node trainworld/checks/l10n.mjs drop cloud.tooBig`, so no translation lacks {limit}. {limit} is `t("accountPanel.megabytes", { size: tNumber(MAX_SAVE / 1048576) })`.
7. The cards in SavesPanel.tsx show it beside `WHY_DAMAGED` and `WHY_NEWER`. The two hovers call `whyText()`; so an unreachable server reads "The server seems to be down" there too, as elsewhere: `checks/t2614-cloud-fail.mjs` and `checks/t988-cloud.mjs` expect the old raw English, their expected text changes with it (approved). `savesPanel.notSyncedWhy` in context.json no longer says it stays in English.
8. A server refusal of a shared upload (413) keeps the general text. Done when: typecheck, i18n.mjs, the unit tests, one screenshot of each new text.

**Simplest model:** Keep the existing checks. Where a check fails, carry its limit, measured value and what was measured to the message. No second measurement, new save format or change to what gets shared.

## Where a game is refused today
Paths below start at `trainworld/app/src/`. Server paths start at `C:/Users/anita/projects/shonei-server/`. English is in `i18n/messages/en.json`.

| Where | Key and exact text | Limit and source |
|---|---|---|
| Share or Share again, even without a copy | `community.errTooBig` “This network is too big to share.” (4138) | Drawing over 1,000 KiB packed or 8 MiB minus 1 KiB unpacked after all five attempts. `diagram/shared.ts:19-24,94-99`, `game/community.ts:270-273` |
| Share with a copy | Same `community.errTooBig` | Original game over 128 MiB unpacked, or trimmed copy over 4 MiB packed, 128 MiB unpacked, 32 MiB of header or 4,000,000 header values. `game/sharedSave.ts:25-31,81-111,130-138`, `game/community.ts:275-280` |
| Community upload, server 413 | Same `community.errTooBig` | Drawing 1 MiB packed, 8 MiB unpacked, 2,048 lines or colors, 40,000 stations, 2,097,152 path numbers, 80,000 station marks or passages. `trainworld_community.go:127-153,294-359,420-425`, `game/community.ts:196` |
| Community upload, remaining server checks | Same `community.errTooBig` | Copy 4 MiB packed or 128 MiB unpacked, metadata 4 KiB, whole request 5 MiB plus 68 KiB. `trainworld_community.go:106,134,483-493,1180-1217,1261-1262,1291-1302` |
| View a copy | `community.errCopyBad` “This copy can't be opened.” (4154) | Same four copy limits, including the download limit. `game/account.ts:168-179`, `game/community.ts:154-165`, `game/sharedSave.ts:99-111,156-158` |
| Save or add to account | `cloud.tooBig` “This game is too big to keep on your account.” (705) | Client still 4 MiB packed, 6 MiB in 0.6. Server already 6 MiB packed and 128 MiB unpacked. `workers/cloud.ts:68-88,329-331`, `trainworld_games.go:122-124,1059-1060`, `trainworld_savecheck.go:52,95-97` |
| Account server 413 | Same `cloud.tooBig` | Also picture 512 KiB, metadata 8 KiB, whole request 6 MiB plus 584 KiB. `trainworld_games.go:688-729,981-982`, `workers/cloud.ts:133-134,379` |
| Open a game, including a file or copy with trips | `memoryCheck.zones` “Not enough memory. This save covers {zones} zones. Each demand calculation needs about {gb} GB, and browsers allow 4.” (1792) | Separate memory check at an estimated 3.5 GB per worker. `game/memoryCheck.ts:37-38,81-85`, `workers/clockSaves.ts:172-175,247-262` |

**Unreachable:** The color refusal. The game keeps at most 256 colors, and each line contributes one color, so even the server's line check rules it out first. `diagram/shared.ts:19,33-38,58-67`, `trainworld_community.go:294-312`.
The client's byte checks normally catch oversized uploads first. Keep the viewer check because the server packs the copy again (`trainworld_community.go:483-493`). Admin restore is outside the player UI (`trainworld_restore.go:25-29,364-369`).
I can't identify the original refusal. Both measured saves fit (`trainworld/notes/T-5520.md:41-58`, `trainworld/TASKS.md:254-256,453-455`).

## Smallest change
- Return the last drawing attempt's measurements. Preserve the reason through `CopyRefused` and `forShare`. Distinguish an actual unpack limit from memory or codec failure (`workers/gzipCore.ts:13-18`, `game/sharedSave.ts:39-43`).
- Add optional limit details to existing server `too-big` answers. Read `ApiError.extra` (`game/account.ts:142,161`). Keep existing generic messages for older servers and records.
- Keep `WHY_TOO_BIG` and optional measurements on `SyncRecord` (`workers/saveFile.ts:773-795`). Show them on inactive cards, the playing game's crossed cloud and the dot. Both hovers currently insert raw English (`ui/SavesPanel.tsx:124,145-161`, `game/keepNudge.ts:42-50`, `ui/KeepDot.tsx:17-24`).
- Format numbers in code. Show exact excess where known, “at least” where reading stopped early. Never unpack further to count. Keep account 507 separate. Coordinate the 6 MiB client change with T-8270.

## Player text
Use one sentence per key. Reuse the existing action labels. Each reason below takes the applicable action on the next line (`trainworld/docs/text-style.md:23-37,126-137`).

| Key | Where | Old | Proposed | Why |
|---|---|---|---|---|
| `community.errTooBig` | Unknown share limit | This network is too big to share. | Keep | Older servers |
| `community.errCopyBad` | Damaged copy | This copy can't be opened. | Keep | Damage only |
| `cloud.tooBig` | Unknown account limit | This game is too big to keep on your account. | Keep | Older records |
| `size.over` | Known limit | New | {part} is {over} over the {limit} limit. | Name the part, including packed or unpacked |
| `size.atLeast` | Reading stopped | New | {part} is at least {over} over the {limit} limit. | Honest lower bound |
| `size.drawing` | Drawing or drawing counts | New | You can still save the diagram as a picture. | `diagramButton.savePicture` “Save picture” (890), `ui/DiagramButton.tsx:143` |
| `size.share` | Copy only | New | You can share the diagram without a copy. | Reuse `community.letCopy` “Let others open a copy” (4148), `ui/Community.tsx:482-485` |
| `size.view` | Viewer | New | You can still view the diagram. | The diagram opens separately |
| `savesPanel.download` | Account | Download as a file | Keep | Existing action (2096), `ui/SavesPanel.tsx:217-221` |
| `community.errSend` | Other share failures | This network could not be sent. Send feedback if it keeps happening. | Keep | Existing fallback (4126) |

Give `{part}` localized names for each measured field. For counts use the game's count/limit convention. For example, “Lines 2,051/2,048” and “3 over the limit”. For request overhead, offer a file or picture as appropriate.
**On the edge:** Leave `memoryCheck.zones` to a separate task. It estimates memory to calculate trips, independently of save size. The 3.5 GB check and displayed 4 GB deserve review. Viewing without trips bypasses it (`workers/clockSaves.ts:172-175`).

## Production files

- `trainworld/app/src/game/community.ts`
- `trainworld/app/src/workers/cloud.ts`
- `trainworld/app/src/ui/KeepDot.tsx`
- `trainworld/app/src/ui/SavesPanel.tsx`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/checks/t2614-cloud-fail.mjs`
- `trainworld/checks/t988-cloud.mjs`

## Of the full version, not built

**Tests:** Extend `trainworld/app/src/game/sharedSave.test.ts:22-23`, `trainworld/checks/t2614-cloud-fail.mjs:112-134` and Go handler tests. At each cap accept equality and refuse one over. Cover drawing fallback, copy off, viewer, 4–6 MiB, damaged data, memory failure, old responses, reload, successful retry and 507.
**Done when** every reachable save-size refusal identifies its part, cap, excess or truthful lower bound and available action. Verify translated hovers and run `checks/i18n.mjs`. Read-only review, no tests run or files changed.
**Changelog:** None. Diagnostic wording only (`trainworld/docs/changelog-style.md:11`).
VERDICT: PASS
