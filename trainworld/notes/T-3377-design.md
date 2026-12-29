## Mods for trainsworld

The simplest useful mod is a file of settings someone else has put together. You can share it, start a game with it and change the settings yourself afterwards.

I'd start there. We can see what people want to make before promising to keep more of the game open to mods.

**Loading a mod**

In New game, choose “Load a mod”, then “Open a file” or “Paste a link”.

You see the mod's name and what it changes before you start. For example,

> **Night buses**  
> New bus lines run every 10 min at night.  
> Modded games are not listed on the leaderboards.

Choose “Start game” or “Remove mod”.

A link downloads the file once. The author can put a newer version at the same address without changing anyone's existing game.

**What you can make**

To start with, you can set how often new buses, trams and ferries run at different times of day. Leave anything out to keep the game's usual settings.

Three examples

* **Night buses** gives new bus lines a bus every 10 minutes at night.
* **Frequent trams** gives new tram lines a tram every 5 minutes during the day.
* **Island ferries** gives new ferry lines a boat every 30 minutes by day and every hour at night.

One file per game. You can combine settings in the file yourself.

The modding guide would have all three files to download, with instructions for changing the numbers and sharing your own.

**Saved games**

The saved game shows “Modded” and the mod's name. The leaderboard says “Modded games are not listed”.

The settings belong to the save. You can change them in Timetables as usual. The game stays modded for good, including copies.

If the file is missing or the author's site goes away, your game still works.

If the file won't load, nothing changes. Show “Couldn't load this mod.” If a setting is wrong, say which one, for example “The time between buses at night must be a positive number.”

**What a mod can reach**

* A settings file contains numbers and names. The game checks them and runs none of the author's code. The author can't read your saves or use your account through the file. Their site can see a request when you load a link.
* A mod that runs someone else's code in the game page can read your saves, copy your sign-in details, change what you see and send requests as you. Giving it a short list of game controls doesn't stop that. I wouldn't offer this.
* We could run code separately, away from the game's page and account, and give it only the information it needs. We'd also have to restrict where it can send information. I'd wait until there's something people want to make that needs this.
* A modder can already host their own copy of the game. Their site can't directly read the saves or sign-in details on anita.garden. Anything you give their site is theirs to read.

**What we'd have to keep working**

The file format, what each setting means, its units and which new lines it affects. An old file should still give you the same settings.

I'd leave new cities and changes to how trips are calculated for later. A city needs several matching files, and a missing city could leave someone unable to play their save.

The smallest release I'd make is loading a local file of timetable settings, the permanent mark and the three examples. Links can follow.

**Ask Anita:** Would you want a game to lose its place on the leaderboards for importing settings the player can already enter manually? Your existing rule says yes. That's the one part I'd reconsider for these files.

--- for the orchestrator

**T-3377 · Read only design**

`trainworld/TASKS.md:300-303` and `trainworld/notes/T-3707.md:3-26,58-64` establish the scope and permanent ranking rule.

[ Alice's mod directory](https://trainsworld.org/mods/) leaves files with their authors and lists public repositories immediately. I couldn't verify her individual mod's implementation. Don't assume compatibility.

`trainworld/app/src/game/registryData.ts:1` imports the registry. `trainworld/app/src/game/dataBase.ts:1-16,27-32` fixes the pack location for the build.

`trainworld/app/src/workers/demandClientPacks.ts:792-810,1148-1155` loads matching city headers, binaries and market data. `trainworld/app/src/workers/packZip.ts:15-41` handles compressed arrays. Leave these alone.

`trainworld/app/src/game/modded.ts:22-30,34-49` exposes the permanent page mark and detects unofficial builds and hosts.

`trainworld/app/src/workers/clockClient.ts:259-263,639` carries that mark into subsequent workers. Calling it for a settings import would mark unrelated games.

`trainworld/app/src/workers/clockState.ts:120-123` already merges save reasons with page reasons. Give the new game its own reason here. Keep the public page mark for code mods.

`trainworld/app/src/game/bridge.ts:1-4,21-32` already exposes versioned reads and renames. Don't promise this whole interface to modders.

`trainworld/app/src/game/account.ts:1-3,133-148,281-285` confirms the shared sign-in token. Browser isolation reference [MDN](https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Elements/iframe).

**Proposed landings, estimated**

1. **60 min** Define version 1 JSON, short plain name, three named periods per supported mode, positive whole minutes within timetable limits. Reject unknown settings and oversized files. Reuse `trainworld/app/src/game/newLine.ts:25-52`.
2. **75 min** Carry validated settings through `trainworld/app/src/workers/saveFile.ts:424` and initialize them in `trainworld/app/src/workers/clockSaveOpen.ts:449-500`. Include the real network start path at lines 470-472.
3. **90 min** Add file selection, preview and removal in `trainworld/app/src/ui/NewGame.tsx:138-211`. Commit only on starting the game.
4. **75 min** Show the reason on save cards via `trainworld/app/src/workers/saveFile.ts:714-741`, `trainworld/app/src/workers/clockSaveOpen.ts:172-193` and `trainworld/app/src/ui/SavesPanel.tsx:106,347`.
5. **60 min** Write `trainworld/docs/modding.md` and three downloadable examples. Check export, import, sharing, missing files, rejected files and starting an ordinary game afterwards.
6. **60 min** Add HTTPS link import through the same reader, without credentials or referrer, with a download limit and no automatic refresh.

**Save contents**

Keep the existing `newHeadway` values in seconds and the mod name in `modded`. No second copy of the settings, source address, executable code or dependency list.

`trainworld/app/src/workers/saveFile.ts:83-98,202,220-222` and `trainworld/app/src/workers/clockSaveOpen.ts:43,411-419` already store and restore both.

`trainworld/app/src/game/sharedSave.ts:72-74` accepts both. `trainworld/app/src/game/account.ts:504-510,535-537` excludes marked games. `trainworld/app/src/game/achievementCounts.ts:39` skips them.

**On the edge.** Importing existing settings is useful, but permanently disqualifying a game for it may make the feature less useful than sharing ordinary timetable presets. No additional save model is needed either way.

No files changed. No game runs or benchmarks.
