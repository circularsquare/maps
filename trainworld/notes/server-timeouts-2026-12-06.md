# Player report: ERR_CONNECTION_TIMED_OUT (12-06, 3:27 PM Eastern = 20:27 UTC)

**Conclusion.** Nothing on our side went down. The game server (Hetzner box) ran without a restart, crash,
memory kill or slow patch through the whole of 12-06, and the web hosts answer fast now. The timeouts are most
likely on the player's route to us: their network, or a country that throttles Cloudflare or Hetzner addresses.
It can't be settled without two facts from the player (below). Checked 12-07 03:20 UTC, read-only.

## Which host a browser talks to

| Host | What it serves | Behind | Now |
|---|---|---|---|
| anita.garden/trainsworld/ | the game page and code | Cloudflare, then GitHub Pages | 200, 0.12-0.19 s |
| data.anita.garden | city data | Cloudflare, then R2 | answers in 0.15 s |
| market.anita.garden | accounts, saves, leaderboards, feedback | Hetzner CPX11 Ashburn, Caddy, no Cloudflare; IPv4 only (no AAAA record) | 200 in 0.07-0.09 s, 5 of 5 |

ERR_CONNECTION_TIMED_OUT is Chrome's error for a connection that never opened. Shown as a full Chrome error page,
it is the page itself (anita.garden, Cloudflare), since the game never prints that code: a failed save or sign-in
inside the game shows the game's own message. In the developer console it could be any of the three.

## The Hetzner box

- Up 20 days; `shonei` running since 11-30 00:28 UTC with 0 restarts; Caddy up; no failed units.
- No out-of-memory kills in the kernel log since 12-02 (as far back as the journal goes).
- Memory 826 MB used of 1.9 GB, 1.1 GB available; disk 12% (root), 29% (games volume).
- 19:00-22:00 UTC 12-06 (sar): load 0.13-0.39 on 2 cores, CPU 93% idle, no blocked tasks, network about
  300 KB/s in. The server log writes about 18,200 lines an hour all day with no quiet minute, 20:00-21:00 included.
- Caddy logged 1 line in the 20:00 hour (a client disconnect). Its error bursts (04:00, 13:00, 23:30) are clients
  dropping requests, not the server.
- No host firewall (ufw off, no nft drop rules, no fail2ban). TCP counters since boot: 0 listen-queue overflows,
  0 SYN cookies, 1,581 listen drops out of 3.0 million connections (0.05%), far too few to explain repeated timeouts.
- The server's own rate limits answer with a refusal (logged as `[ratelimit]`), not silence, so they can't time out.
- Unrelated noise: about 3 score posts a minute refused for "no build stamp" (old clients retrying).

## Outside status pages

- Hetzner: no Ashburn incident or maintenance 12-01 to 12-07.
- Cloudflare: nothing active 20:00-21:00 UTC 12-06 (an R2 issue in Tel Aviv ended 19:25 UTC; a Western North
  America R2 error spell 12-05 21:28-22:13 UTC).

## What would decide it

Ask the player: which address the error page names (anita.garden, data.anita.garden or market.anita.garden), and
roughly what country they play from. If it is anita.garden or data.anita.garden, the box is not involved and the
cause is Cloudflare reachability from their network (some countries throttle Cloudflare). If it is
market.anita.garden from a country that throttles Hetzner ranges, the fix would be putting that host behind
Cloudflare (orange cloud plus a Caddy TLS change, a server change and her call). Nothing needs a restart now.
The player's message was not found in the feedback inbox or the last 14 hours of Discord.
