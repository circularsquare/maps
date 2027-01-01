# T-8650 plan: share a saved game with friends

The plan is `trainworld/notes/T-5138-A4-plan.md`, all of it; the wording of every text is in `trainworld/notes/T-5138-texts.txt`. This file holds only the files for the launch.

**From the last check (T-8650-check.md), taken whole; it wins over T-5138-A4-plan.md where they differ:** a run of pictures reads the account and `accountList` when it starts, not when it is asked for, and the queue starts afresh when the account changes. The start menu's pictures (`settleNow`) use the same queue. One test: a run waits, the account changes, and no picture is asked for under the new one. The count "as many `/games` as master" holds only while no second panel or delete question opens with pictures still coming: count it that way.

## Production files
- `trainworld/app/src/game/withFriends.ts#*`
- `trainworld/app/src/ui/WithFriends.tsx#*`
- `trainworld/app/src/workers/cloud.ts#AccountList#listGames`
- `trainworld/app/src/game/accountGames.ts#refreshAccountGames#pictures#elsewhereAt#settleNow`
- `trainworld/app/src/game/accountGames.test.ts`
- `trainworld/app/src/game/account.ts#AccountConfig#FriendsState`
- `trainworld/app/src/game/friends.ts#friendError#call`
- `trainworld/app/src/ui/Friends.tsx#Confirm`
- `trainworld/app/src/ui/SavesPanel.tsx#SlotTitle#SlotActions#AccountActions#DeleteAsk#VersionDeleteAsk#Saves#SavesPanel`
- `trainworld/app/src/ui/StartMenu.tsx#*`
- `trainworld/app/src/ui/Dock.tsx#Dock`
- `trainworld/app/src/map/icons.tsx#Icon`
- `trainworld/app/src/ui/community.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-windows.md`
- `trainworld/docs/code-map.md`
