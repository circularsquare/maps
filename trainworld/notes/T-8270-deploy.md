# T-8270: the server deploy that 0.6 needs

Read 2026-12-29 from the files on this PC only; the box was not contacted. Deploy the server before the game is published: a
new game on the old server gets 413 for a save over 4 MiB. The deploy waits for Anita's yes.

## What is live, and what the deploy carries

Live by this PC's evidence: `efc018b`. `shonei-server/shonei-market-linux`, the file the last deploy built, holds
`vcs.revision=efc018b`, unmodified (`go version -m`). Not checked on the box.

Not live, in order (none pushed on 12-29; look again before the deploy, `git log efc018b..HEAD`):

| Commit | What | Seen by today's players |
|---|---|---|
| fc8ce53 | Friends (T-8173), off until `SHONEI_FRIENDS=1` in `/opt/shonei/shonei.env` | nothing |
| 09ac3fc | Account saves up to 6 MiB; Community shares stay at 4 | nothing, 0.5.2.1 never sends more than 4 |
| a862be8 | A modded game's scores are kept, marked, never listed (T-8264) | nothing |
| f485e5e | 2 GB of uploads a day per account, up from 1 | long sessions on big saves are cut off later |

No change to `traders.json`, `go.mod`, the Caddyfile or the systemd unit since efc018b. Review:
`artifacts/trainworld/review/server-t8270-t8264-opus.md` (its one finding, the daily limit, is f485e5e).

## What `deploy\deploy.ps1` does, in order

1. `go vet ./...` and `go test ./...` here. A failure stops it with the live server untouched. Not run on 12-29.
2. Builds `shonei-market-linux` for Linux, **over the copy of the live version on this PC**.
3. `systemctl stop shonei` over ssh. **Down from here.** The program has no graceful stop: uploads under way are cut (the game tries again a minute later).
4. `scp` of the binary (16 MB) and `traders.json` to `/opt/shonei`, over the old binary. **No copy of the old one is kept on the box.**
5. Sets owner and mode, then `systemctl start shonei`.
6. Waits 2 s, asks `systemctl is-active` up to 3 times, prints the status. Anything but `active` is an error.

**Down**: steps 3 to 5, so the 16 MB upload plus the start. My guess is 10 to 30 s; no past deploy recorded it. All of
market.anita.garden is down with it: Shonei's market, noritetsu sign-in, the map games' leaderboards.
**If `scp` fails** the script stops there with the service still stopped: run it again, or put the old version back.
**If it hangs at "Starting remote service"**, don't rerun it: `ssh root@5.161.112.237 "systemctl is-active shonei"` first.
A restart also resets each account's upload count for the day.

## Commands

From the shonei-server folder, in PowerShell, on her yes. First keep the live version, as step 2 overwrites it:

    go version -m shonei-market-linux        # want vcs.revision=efc018b..., or whatever is live by then
    Copy-Item shonei-market-linux <a folder outside the repo>
    .\deploy\deploy.ps1
    git push

A copy of the efc018b build is in `artifacts/trainworld/scratch/repair0522/server-live/` (sha256 starts 821400ef). Scratch gets cleaned.

Check after: the script ends "Done - service active."; `https://market.anita.garden/noritetsu/config` has a `trainworldFriends`
field (the old version has none; `false` while friends is off); `journalctl -u shonei -n 30` shows
`[friends] N people on file, on=false, broken=false`.

## Going back

    ssh root@5.161.112.237 "systemctl stop shonei"
    scp <the kept shonei-market-linux> root@5.161.112.237:/opt/shonei/
    ssh root@5.161.112.237 "chmod +x /opt/shonei/shonei-market-linux && chown shonei:shonei /opt/shonei/shonei-market-linux && systemctl start shonei"

Stored data needs no change (from the review, and the code read here): modded games are also marked sandbox, so the old version leaves them
out, though an old notice would then erase their figures. Saves over 4 MiB stay readable, but new uploads of them are
refused until the limit is raised again. So if only the game is at fault, take back the game and leave the server.

## Left from the stopped 0.5.2.2

Branch `tw/r0522` (03ce70b68). Its `cloud.ts` and `patientFetch.ts` are the same as tree t8270's. gates and i18n passed; the
WASM build, typecheck, app tests, release build and smoke were never run. An unrun check that sends saves of 4 MiB + 1, 5 MiB, 6 MiB and
6 MiB + 1 through the game's own upload to a local server and reads them back:
`artifacts/trainworld/scratch/repair0522/big-upload.mjs` (reads its helpers from tree r0522).
