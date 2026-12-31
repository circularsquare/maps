# T-8524 plan: shared games update themselves once a day

Written 12-31 against master 20e64d401 and shonei-server's clone. Nothing was run in the game or on the server.

**Where this differs from her words, so she knows:** the update runs only while the player is away: the tab hidden, or no click, key or pan for 3 minutes. Drawing is not free for play: on the largest real network measured (Japan, 9,075 stations) the game's clock worker is busy about 12 s building the graphs, edits wait for that, and the page itself does the save's part. So a player who never switches tabs or pauses, and then closes the game, gets no update that day. It goes at the next chance.

**No server deploy is needed.** One optional server change is at the end, under "Not asked for".

## Simplest model and invariant
- **Invariant: an automatic update only ever replaces the share it was turned on for, as the server lists it just before sending. It never makes a share.**
- Stored once, in this browser, in one new localStorage map: game id -> `{ share, edit }`.
  - An entry means the tick is on. No entry means off. So every game shared before this is off with no conversion.
  - `share` is the share's id. A share taken down and shared again elsewhere has a new id, so the old entry does nothing.
  - `edit` is the slot's `edit` (the time of the player's last change, already in every slot, T-2037) as it was when the last share's drawing began. The same value now means nothing changed.
- The rest is read, never stored: title, "Let others open a copy", hidden, time of last share and shares left all come from the server's `view=mine` list.
- **Why not simpler:** the existing `GameEntry` in account.ts looks like the place, but `sendScores` writes a whole entry back after a wait and could undo a tick. The server would be the best home (one tick on every device), but needs a deploy first.
- **Known limits:** the tick belongs to the browser. On a second device it shows off, and that device sends nothing by itself. "Changed" means any change the player made, so a changed fare also counts. The card's points follow fares, so that is right.

## When it sends
Looked at once a minute. The first group costs no request; any "no" ends the look.
1. Community is on, someone is signed in, the game is one this tab writes (`playingGameId`), it has an entry, and its slot's `edit` differs from the entry's.
2. The player is away (`awayIn() === 0`), trips are final (`scoreSettled` is not null), no share job is running.
3. Read `view=mine`. The game's row must have the entry's share id, not be hidden, and be 24 hours old or more, and at least 2 shares must be left today, so one is always left for the player.
4. Draw, pack, export, cut the save: the same steps as Share again, with the row's title and copy tick. After each step, stop if the player is back, the account or game changed, or a share job started.
5. Read `view=mine` again. Same id, `rev`, title and copy tick, still not hidden: send. Otherwise stop.
6. If the answer names another id, the owner took the share down during the upload and the server made a new one: delete that one at once and drop the entry.

After any stop or failure: nothing is shown, and the next look is an hour later (or when the row turns 24 hours old). A drawing already laid out is kept by its network, so the second try is quick.

**Two tabs:** `playingGameId` is null unless this tab holds the slot's lock (`writable`, slots.ts `writeBlock`), and null once another device took the game over. No new lock.
**Share or Stop sharing pressed meanwhile:** the player's job wins. The update stops at its next step; if its upload has begun, the job waits for that answer first. So Stop sharing always comes last.
**Gap left:** the seconds of the upload itself. A share stopped on another device then is public again until step 6 deletes it, and a title changed there then is overwritten. Closing the tab in those seconds would skip step 6. Only the server can close this (end of this file).

## Changes, by file
- `app/src/game/dailyShare.ts` (new): the map (read fresh from storage before each write, since two tabs can hold two games), `dailyOn`, `setDaily`, `dailyDue` (rules 1 and 3 as a plain function) and `runDaily` (steps 3 to 6 over functions passed in, so the test needs no page).
- `app/src/game/community.ts`:
  - `sendShare` splits into `makeShare` (draw, pack, export, form) and the send. Both the Share button and the update use `makeShare`; it takes a "still wanted" test asked after each step. The title is settled by the caller: the button keeps today's fallback to the game's name, the update sends exactly the row's.
  - `ShareTyped` gains the tick. A share by the button sets or removes the entry with the answer's id and the `edit` read before drawing.
  - `refreshMyShares` says whether the read worked. Today a failed read keeps the old list, which must not count as "still shared".
  - `runShareJob` waits for an update's upload in progress. `takeDown` removes the entry.
  - One interval, started once Community is on. The update never writes `shareJob` or `shareTick`, so there is no notice and an open Community page doesn't jump.
- `app/src/diagram/view.ts`: with the schematic closed, the clock worker is told to stop sending graphs as soon as the share's graphs arrive, not after the layout. Today every edit made during a share's layout builds the whole network's graphs again. A second asker during a layout asks for the graphs again, so Share again pressed then has the newest network. Only when the schematic is closed: "on" posts graphs, and posting it from their arrival would loop.
- `app/src/ui/Community.tsx` `ShareAsk`: the tick, under "Let others open a copy", copying it (same label class, same component). For a game not shared yet it is on and is used when Share network is pressed. For a shared game it shows the entry, and changing it acts at once.
- `app/src/ui/community.css`: only if two ticks in a row need spacing.
- `en.json`, `context.json`: one key. `docs/ui-windows.md` "Share network" and `docs/code-map.md`: the new rule and file.

## Readers of what changes (paths under app/src)
| Thing | Read at | Owner |
|---|---|---|
| `sendShare` | game/community.ts:284 | community.ts |
| `ShareTyped`, `shareGame` | game/community.ts:63, 69, 271, 284, 287; ui/Community.tsx:479 | community.ts |
| `refreshMyShares` | game/community.ts:315, 325; ui/Community.tsx:328, 455; ui/SavesPanel.tsx:681 (all ignore the answer) | community.ts |
| `runShareJob` | game/community.ts:284, 285 | community.ts |
| `diagramForShare` | game/community.ts:292 | diagram/view.ts:150 |
| `onDiagram` | workers/clockClient.ts:1192; set at diagram/view.ts:995 | diagram/view.ts |
| `kind: "diagram"` sent | diagram/view.ts:948, 959, 1271; handled in workers/clock.worker.ts:1180 | diagram/view.ts |
| `awayIn` | workers/demandClientMemory.ts:499 (`watchPlayer` starts in demandClient.ts:252) | game/playerAway.ts, unchanged |

## Deletes
- The Share button's own copy of the drawing steps inside `sendShare`: moved to `makeShare`, one copy for both.
- No old system is replaced, so nothing else goes. Track rules: 0 rows added, 0 removed.

## What the player will see
In the Share network window there is a second tick under "Let others open a copy". It is on when you share a game for the first time. A game you shared before has it off until you tick it. With it on, the shared network is replaced about once a day, while the game is open and you are in another tab or have not touched it for 3 minutes. Nothing pops up. "Last shared" shows the new time. A day without changes sends nothing. An update uses one of your 3 shares that day and never the last one.

**New text** (one string, new key `community.daily`):
- Tick: "Update once a day while you play". No hover. Plain verb first, like "Let others open a copy" and "Calculate trips".
- Changelog item, area community: "a shared network can update itself once a day while you play. new shares have this on; for one you already shared, tick it in the Share network window"

## Edit time
- Nothing runs on an edit. The minute's look reads one map entry and one slot field.
- One graph build a day at most per game, started only while the player is away. A player who comes back in that moment waits for it: about 12 s on the 9,075-station network, less on smaller ones (not measured on the typical save).
- The view.ts change removes work: edits during any share's layout no longer rebuild the graphs.

## Derived state
None. The entry's `edit` is a record of what was sent, not a copy to keep in sync.

## Goals
None made less true. It adds no refusal and undoes no edit.

## Production files
- `trainworld/app/src/game/dailyShare.ts#*` (new)
- `trainworld/app/src/game/dailyShare.test.ts#*` (new)
- `trainworld/app/src/game/community.ts#ShareTyped#refreshMyShares#runShareJob#shareGame#sendShare#makeShare#takeDown` (`makeShare` new, plus the interval)
- `trainworld/app/src/diagram/view.ts#sharer#onDiagram`
- `trainworld/app/src/ui/Community.tsx#ShareAsk`
- `trainworld/app/src/ui/community.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-windows.md`
- `trainworld/docs/code-map.md`
- `trainworld/changelog/next.json` (through `tools/changelog.py add`)

## Tests and done command
- `dailyShare.test.ts`, its comment citing docs/ui-windows.md "Community". With made-up lists and steps it must show:
  - nothing is sent with no entry, the same `edit`, a row under 24 hours old, a hidden row, 1 share left, a failed read, or no row;
  - a share gone, or with another title, `rev` or copy tick at the second read is not sent;
  - an answer with another id is deleted and the entry goes;
  - the player coming back between steps stops it, and a step that throws leaves the entry as it was.
- One game run on the typical save (`checks/player-saves.json`), own Vite, with the account server's calls answered inside the page (as T-8270's probe did), so nothing reaches the live server:
  1. tab made hidden, a row 25 hours old, one edit: exactly one POST, with the row's title, and no notice;
  2. again with no edit: no POST;
  3. Stop sharing pressed while it draws: one DELETE, no POST after it;
  4. an edit during the layout: no second graph message.
  If the answered-in-page account doesn't work in 2 tries, stop and report what it needs.
- One screenshot of the Share network window with both ticks.
- Done: `npm run test:ts --prefix trainworld/app src/game/dailyShare.test.ts`, then `npx --prefix trainworld/app tsc --noEmit`, then `node trainworld/checks/i18n.mjs`.

## Time and builder
About 60 to 70 minutes, one landing. An estimate: T-8483, a five-file app change guessed at 15 minutes, took 41 from launch to landing, and this has about twice the files and a game run. Builder: Sonnet; the plan settles the design calls.

## Not asked for
1. **Newest.** Community's Newest list sorts by the last upload, so every daily update goes to its top and a first share sinks sooner. About 11 games a day are shared for the first time now. Should Newest show recently updated networks, or only new shares and ones shared again with the button? The first needs nothing. The second needs a small server change (a follow-up task, about 30 minutes, which could go out with 0.6's server deploy): an update sends that it is automatic and which share and `rev` it replaces. The server then keeps the share's place in Newest, answers "gone" instead of making a new share, and gives the update time as its own field. That also closes the gap above. My pick: the server change with 0.6. The app works either way.

## Cost, for the record
1,391 shares and 446 MB on 12-27 (`artifacts/trainworld/ops/history.jsonl`), 0.32 MB each, about 11 new a day. 100 updates a day are about 32 MB up, against 65-69 GB a day of autosaves measured 11-18 and 11-19. A replaced share's drawing, save and picture are deleted (`commit` in trainworld_community.go), and the store has its own 2 GB limit. How many shared games are played on a day is written nowhere. Read-only count, tried on made-up files only, never on the server:

```python
import json,sys,time
R=sys.argv[1] if len(sys.argv)>1 else "/opt/shonei/trainworld"; now=time.time(); n=[0]*4; mb=0
S=json.load(open(R+"/community/index.json"))["shares"]
for s in S:
    try: at=json.load(open(f"{R}/games/{s['owner']}/index.json"))["games"][s["game"]]["savedAt"]
    except Exception: n[3]+=1; continue
    for i,d in enumerate((1,7,30)): n[i]+=now-at<d*86400
    if now-at<86400: mb+=(s["bytes"]+s.get("saveBytes",0))/1e6
print(len(S),"shares; game saved in the last 1, 7, 30 days:",n[:3],"; no such game on the account:",n[3],"; MB of the 1-day ones: %.0f"%mb)
```

VERDICT: simplest

## Settled after the check (12-31), overrides the text above
1. The last edit's time comes from the same value `markEdited()` writes, not from `slot.edit`, which lags until the next autosave. A save that never had an edit time is not updated; never fall back to `slot.at`.
2. Just before sending, the check of the player's own list also needs at least 2 shares left today; an unknown number stops it.
3. A second asker for a drawing (the player presses Share while a daily update draws) gets the newer drawing, never the one already under way.
4. Anita, 12-31: "sounds good for daily community updates." Tick: "Update once a day while you play". Newest's order is T-8557 (server, with 0.6's deploy).
