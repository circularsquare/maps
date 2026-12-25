# T-3821 and T-7596 (server half): one build plan (2026-12-25)
Written from the code at shonei-server 6270cea and the notes. Nothing was run on the server. Sizes are MiB and GiB.

## Recommendation
1. **Delete the old backups now** (Anita's yes of 12-23). It is small, needs no new file format, and goes first anyway.
2. **Grow the volume from 50 to 100 GB and raise the cap in the same deploy.** About EUR 2.6-2.9 a month more, 60-95 days of growth, no risk to saves.
3. **Hold packing.** After the deletion it frees about 2-3.6 GiB, 3 to 7 days of growth, and it is the only part that could lose saves. The design is below, ready to build. On 11-20 the choice was packing or dropping; the 30-day yes came later and takes over much of what packing was for. Holding it changes Anita's 11-20 choice, so she decides.

At 32 GiB only an alert goes out. Players are refused ("server-full") at 40 GiB: about Jan 17 at 767 MiB a day, Jan 29 at 500.

## 1. The figures
**Growth.** 767 a day covers a short, busy stretch. `ops/history.jsonl` gives 478 a day for 12-06 to 12-17, 523 for 12-17 to 12-22 and 826 for 12-22 to 12-25. So the alert falls between Jan 5 and Jan 13.

| Figure from 11-20 | Used for | Now |
|---|---|---|
| Backups are 55% of the store (recent 29, day 20, week 6) | everything in section 4 | measure again: week copies were still filling |
| Games idle 1+ day hold 53% of backup bytes | packing | measure again; I assume 55-75% |
| Games idle 7+ days held about half of what the store was a week before | deletion; I assume 30-60% for 30 days | measured directly by the probe |
| A difference is 16% of its size at zstd level 9 | packing | measure again: those were all 0.4 saves, and a 0.5 save against a 0.4 backup may do worse |
| Volume EUR 0.052-0.057 per GB a month | growing | sources disagree; the Cloud Console shows the real price before confirming |

**The probe** is at the end of this file. It writes nothing on the server and prints counts and sizes only. From Git Bash:

    cd /c/Users/anita/projects/maps; sed -n '/^# probe start/,/^# probe end/p' trainworld/notes/T-3821-plan.md | ssh root@5.161.112.237 "nice -n 19 ionice -c3 python3 -"

I ran it on 30 made-up accounts (Python 3.8, a stand-in for zstd). The real zstd options were checked apart, on Windows. Not between 03:00 and 06:00 UTC.

## 2. The 30-day deletion (T-7596)
**Rule, the browser's `oldBackups`:** a live game's backups saved over 30 days ago go together, once a save newer than all of them is a day old.
It deletes only when all of these hold. Otherwise the game keeps everything:
- The current save is the pinned copy, and its file, read again now, passes the check. So a damaged or unverified game loses nothing.
- **0.4 original:** the server has no mark for one. Its sign is the network mark `twCheckGameSave` already returns as `Track`: TWT4 to TWT6 is 0.4, TWT7 is 0.5. The newest backup with an older mark than the current save's stays. If the current save is itself 0.4, that is the original, and its old backups go. Without that half the rule would free almost nothing from idle games.
- The pinned copy (a damaged save's last good copy) and held deleted games are never touched.

**How:** a new `expireBackups`, called from `sweepDeletedLoop`. It picks games from the index, reads their files under `gamesMu`, checks them without it, then takes the lock again and stops if the game's rev or backups changed. Index first, then `removeLeftovers`, then `addGamesUsed`, as every other write does. At most 500 games an hour, 100 ms apart, none from 03:00 to 06:00 UTC. `TRAINWORLD_EXPIRE` is `count` by default (logs what it would delete) and `on` to delete.
**Two limits to know:** the server cannot see damage inside a save's network (the browser checks that before it uploads). And the ordinary rotation can still push a 0.4 original off the account after a week or more of play, as it does today; the browser keeps its own.

## 3. Packing (T-3821), if it goes ahead
**What is packed:** the day and week backups of a live game not saved for a day, whose current save is the pinned copy, passes the check when read again, and unpacks to 16 MB or less, as must the backup. **The recent backup stays whole**, so one damaged file can never take every copy. That costs about half the saving.
**Same bytes** means the unpacked save. Unpacking gzips it again, so the gzip around it differs; the game reads only what is inside.
**The rule for a base:** *a packed backup names the exact rev it was made against, and that rev's file is kept, never rewritten, for as long as any packed backup names it.*
So a new save has nothing to unpack: it writes a new file, and the old current save stays because `files()` names it. The next idle spell packs against the newer save and lets the old base go. This is simpler than the 11-20 idea of unpacking at the next write, which would hold every player's saves up while one game unpacks.
**In the index:** a backup gains `base` (a rev) and `stored` (bytes on disk); `bytes` stays the original size. The file is `<game>.r<rev>.on<base>.zst`. `files()` adds the packed file and its base; `bytes()` counts `stored`, and a base once.

| What changes or removes files | Why the base is safe |
|---|---|
| `storeGameLocked`: the player's save, and both admin restores through `storeRestoredLocked` | writes a new rev; removes only what `files()` does not name |
| the same, when a full account gives up its routine backup | the old current save is no backup then, but `base` still names it |
| `handleGameDelete`, `purgeDeleted`, `giveUpOldestHeld` | the whole entry moves or goes, base and all |
| `scanRun.pinNewest`, `expireBackups`, the packer | all end in `removeLeftovers(files())` |
| `handleGameClaim` | touches no file |

**Order of one pack:** write the packed file and flush it; read it and the base back from disk; unpack and compare every byte with the original; take the lock and stop if the game changed; write the index; remove the original. A power cut before the index leaves the original in use and a spare file. After it, the proven pack is in use and the original is the spare.
**Every reader** goes through one new `readRevLocked`, which reads the files under the lock and unpacks after it:
- `trainworld_games.go`: `handleGameGet` (backups, pinned, download); `findIntactLocked`; `revLevelLocked` (current save, always whole).
- `trainworld_restore.go`: `handleUndelete` (any rev of a held game); `handleLiveSave` (current, whole).
- `trainworld_scan.go`: `scanRev` (its size test must use `stored`), `quarantine` (gets the unpacked bytes), `pinNewest`, whose `have` must see the packed file and its base and must copy `base` and `stored` into the pin.
- Lists read only the index: `handleGamesList`, `handleLiveList`, `heldRevs`. `loadGames` and `usage` follow `bytes()`.
- `deploy/shonei-backup.sh` copies the whole folder, so packs and bases go along. Taking a packed rev out of it by hand needs a `zstd -d --patch-from` line in `restore_game.py`'s notes. The packer rests from 03:00 to 06:00 UTC, so the copy never sees half a change.

**Load:** one goroutine, one file at a time, at most 10 minutes an hour and 200 ms between files. The global lock is held only for reads and the index write. The 16 MB limit keeps it near 100-150 MB of memory; the server had about 1 GB free. `TRAINWORLD_PACK=off` stops it.
**Prove first:** with zstd 1.5.6 a plain dictionary (`-D`) found none of the repeats in a 3 MB test, while `--patch-from` cut it to 322 bytes. The Go library (`klauspost/compress`, `WithEncoderDictRaw`) needs a window as big as base plus backup. I have not tested that it finds them. If it doesn't, the packer runs the server's own `zstd`.
**Rollback:** an older server would drop the fields it doesn't know and delete packed files at the next save. Two guards:
- An index holding a packed backup writes its version as text, `"v": "2"`. Today's server cannot read that (tried with its Go types), so it refuses the account with 503 and changes nothing. Those players can't sync until a newer server is back, and nothing is lost.
- Reading ships at least a week before packing starts, so the normal way back is `TRAINWORLD_PACK=off` on a server that reads both.

## 4. What it saves (estimates until the probe runs)
| | Frees once | Growth a day after | Basis |
|---|---|---|---|
| Nothing | 0 | 500-770 | history above |
| Deletion | 1.5-3 GiB | 75-150 less, more as games age | store was 9.9 GiB on 11-29, 53% backups, 30-60% idle since |
| Deletion and packing | 3.6-6.6 GiB in all | 135-270 less | day and week half of what is left, 55-75% idle, 80% saved |
| Volume to 100 GB | about 46 GiB of room | same | EUR 2.6-2.9 a month |

From 23.1 GiB: about 20-21.6 after deletion, 16.5-19.5 with packing too. The nightly copies in R2 cost about $0.10 a month per GiB stored (7 copies), so a 70 GiB store adds about $5 a month there. Watch that job: it is stopped after 2 hours.

## 5. Landings
Times are an agent's, for code, tests and docs; the deploys and Anita's answers are on top. The games tests take 32 s.

1. **Deletion and room** (about 40 min). `expireBackups`, cap 40 to 85 GiB, alert 32 to 70 GiB, `trainworld-api.md`, `ops-checks.md`. Tests: an idle game loses its old backups; a returned player keeps them for a day; a 0.4 original stays; a damaged, unverified or missing current save deletes nothing; a save landing during the check stops it; a failed index write leaves every file. *Yes needed:* the volume (Cloud Console, then `resize2fs /dev/sdb`, no stop) **before** the deploy, then the deploy.
2. **Turn deletion on** (about 10 min), after a day of `count` lines that match the probe. *Yes needed:* the restart. For 7 days the nightly copies still hold what it deleted.
3. **Library trial** (about 20 min, no deploy), only if packing goes ahead: 20 saves from `checks/player-saves.json` and their edits, size and bytes back.
4. **Reading packed backups** (about 60 min), packing nothing. Tests: each reader above gives the same unpacked save, packed or whole; ten saves in a row, deletes, restores and pin moves never remove a named base; today's index type refuses `"v": "2"`. *Yes needed:* the deploy.
5. **The packer, off** (about 60 min), a week later. Tests: stop it after each step and reload, and every rev still reads; flip one byte in the written pack and the original stays; a save landing during a pack wins. *Yes needed:* the deploy, then `TRAINWORLD_PACK=on`.

## The probe
```python
# probe start: read-only; reads indexes and a sample of saves, holds them in memory, prints sizes and counts only
import gzip, json, os, random, struct, subprocess, sys, time
R = sys.argv[1] if len(sys.argv) > 1 else "/opt/shonei/trainworld/games"
now, D, M, c, out7, big, exp, pk = time.time(), 86400, 2**20, {}, [0]*8, 0, [], []
def add(k, n): c[k] = c.get(k, 0) + n
def p(a, g, r): return f"{R}/{a}/{g}.r{r}.save"
def raw(f):
    with open(f, "rb") as h: h.seek(-4, 2); return struct.unpack("<I", h.read(4))[0]
def old(m, t):  # the 30-day rule at time t: the backups that go
    b = [x for x in m.get("backups") or [] if x["savedAt"] < t-30*D]
    last = max([x["savedAt"] for x in b], default=0)
    keep = [m["savedAt"]] + [x["savedAt"] for x in m.get("backups") or []]
    ok = (m.get("pinned") or {}).get("rev") == m["rev"] and any(last < s <= t-D for s in keep)
    return b if ok else []
for a in os.listdir(R):
    try: ix = json.load(open(f"{R}/{a}/index.json"))
    except Exception: add("unreadable or no index", 1); continue
    add("held deleted MB", sum(m["saveBytes"] for m in (ix.get("deleted") or {}).values()) / M)
    for g, m in (ix.get("games") or {}).items():
        B, idle = m.get("backups") or [], now-m["savedAt"]
        add("games", 1); add("current MB", m["saveBytes"]/M); add("pictures MB", m.get("pictureBytes", 0)/M)
        for x in B: add((x.get("tier") or "recent")+" MB", x["bytes"]/M)
        if idle > D: add("backups of games idle 1+ day MB", sum(x["bytes"] for x in B)/M)
        gone = old(m, now)
        if gone: add("30-day rule frees MB", sum(x["bytes"] for x in gone)/M); add("30-day rule games", 1); exp.append((a, g, m, gone))
        for d in range(1, 8): out7[d] += sum(x["bytes"] for x in old(m, now+d*D))/M
        if idle > D and (m.get("pinned") or {}).get("rev") == m["rev"]:
            for x in B:
                if x.get("tier") and x not in gone:
                    try: n = max(raw(p(a, g, x["rev"])), raw(p(a, g, m["rev"])))
                    except OSError: add("missing files", 1); continue
                    if n > 16*M: big += x["bytes"]/M
                    else: add("packable day+week MB", x["bytes"]/M); pk.append((a, g, m["rev"], x["rev"]))
print({k: round(v, 1) for k, v in c.items()}); print("over 16 MB unpacked, not packed: %.0f MB" % big)
print("MB more the rule frees by each of the next 7 days:", [round(x-c.get("30-day rule frees MB", 0)) for x in out7[1:]])
def magic(b): return b[8+struct.unpack("<I", b[4:8])[0]:][:4]
n4 = nx = 0
for a, g, m, gone in random.sample(exp, min(200, len(exp))):
    try: cur = magic(gzip.open(p(a, g, m["rev"])).read()); nx += 1; n4 += cur == b"TWT7" and any(magic(gzip.open(p(a, g, x["rev"])).read()) != b"TWT7" for x in gone)
    except Exception as e: print("sample skipped:", type(e).__name__)
print(f"0.4 originals among the rule's games: {n4} of {nx} sampled")
Z = "zstd"; src = dst = 0
for a, g, r, x in random.sample(pk, min(300, len(pk))):
    try:
        base, bak = (gzip.open(p(a, g, q)).read() for q in (r, x)); f = os.memfd_create("base")
        with open(f, "wb", closefd=False) as h: h.write(base)
        o = subprocess.run([Z, "-9", "--long=25", "-q", "-c", f"--stream-size={len(bak)}", f"--patch-from=/proc/self/fd/{f}"], input=bak, pass_fds=[f], capture_output=True)
        os.close(f)
        if o.returncode == 0 and not o.stderr: src += os.path.getsize(p(a, g, x)); dst += len(o.stdout)
        else: print("zstd:", o.stderr[:120])
    except Exception as e: print("pack skipped:", type(e).__name__)
    time.sleep(.05)
print(f"packed size: {dst/max(src,1):.3f} of the stored gzip, {src/M:.0f} MB sampled")
# probe end
```
