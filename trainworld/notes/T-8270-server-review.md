One fix: the daily upload limit. I found no other fault worth holding the deploy for. I read the diff, the surrounding server code and the game's account code in the current tree (not the v0.5.2.1 tag). I ran no tests.

**1. The daily upload limit undercuts the 6 MiB save** (`trainworld_games.go:137`, checked at `:1163`)
- **What the player does:** plays a 6 MiB game, signed in and still building. The game uploads at most every two minutes, plus each save by hand.
- **What happens:** 1 GiB a day is about 170 uploads, so the account stops taking saves after about 5 h 40 min. At today's 3.8 MiB that takes about 9 hours.
- **What they see:** "The server could not be reached" (`cloud.ts:133-134` has no case for 429). The account copy stays behind until midnight UTC or a server restart; the browser copy is safe.
- **It also wastes work:** the game retries every minute (`slots.ts:368`). Each retry sends the whole save, and the server unpacks it (`:998`) before refusing it.
- **How sure:** certain from the code. It only affects long building days on the biggest games. Deploying the server alone doesn't make it worse, because v0.5.2.1 never sends more than 4 MiB.
- **Smallest fix:** `MaxTwDailyUpload = 2 << 30`, and "1 GB" to "2 GB" in `docs/trainworld-api.md`. That gives over 11 hours at 6 MiB. Old revisions are replaced, so it adds no lasting disk use.

**What I checked and found sound**
- **Answers to v0.5.2.1:** score, notice and save requests get the same status codes and fields as before. The one change is that saves of 4-6 MiB are now accepted, and that game never sends them.
- **Normal scores:** none is newly hidden or lost. Only a request marked modded sets the mark.
- **Modded scores:** boards, ranks, counts, the cutoff, restart and opting back in all go through `indexGames`. New shares go through `listed()`. A share made before the game was modded keeps its old score, as already decided.
- **The mark:** a normal score gets 403, a plain sandbox notice keeps the mark, and the inbox repair tool refuses with 409. Only deleting the game or the existing 20-game limit removes it. After that limit drops it, the current game still sends no normal score for a modded game.
- **The old notice:** it keeps the stored figures. The one exception is a full score store, where the mark is saved alone, as intended.
- **Reading saves back:** downloads, backups, the pinned copy, undelete and the daily scan have no 4 MiB limit. The game's account download has none either.
- **Other limits:** the request body limit follows the save limit. One game with all its copies is about 30 MiB of the account's 256 MiB. Community stays at 4 MiB for both the part and the whole body.
- **Going back to the old binary:** modded games stay hidden because `Sandbox` is also set, though an old notice would then erase their figures. Saves over 4 MiB stay readable, but new uploads of them get 413 until the server is raised again.

**Memory: acceptable, not proven**
- Only one save is unpacked at a time, but nothing limits how many uploads wait. Twenty waiting at 6 MiB hold about 120 MiB, plus garbage from reading them.
- One unpack near the 128 MiB limit can briefly need about 300 MiB. That was already true.
- I don't know the live server's free memory. If it is tight, allow only a few uploads to be read at once.

**For the game half, not this deploy**
- The game gives up on an upload after 120 seconds, counting the time spent sending (`patientFetch.ts:12`). A 6 MiB save needs about 0.45 Mbit/s upload, up from about 0.3 for 4 MiB. Slower players would see "could not be reached" every time. Raise `CLOUD_STALL_MS` to about 180 seconds along with `MAX_SAVE`; the server allows 5 minutes.

VERDICT: FAIL — the daily upload limit cuts off long sessions at the new save size

FIX 1
