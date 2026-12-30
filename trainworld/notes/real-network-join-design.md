# Starting from any mix of real networks: cutting and joining (design, 2026-12-30)

Follows `real-network-map-design.md` and the window in `T-8472-plan.md`. **Read** = from the code, **counted** = a script over the 63 shipped
saves today, **guess** = not measured. No game, build or test was run.

**Her calls, 12-30:** "yeah everything gets cut off at edge". "people should be able to select all the built cities in the world if they want."
On size: "it'll probably juts crash their computer lol. thats their fault. wawnt themto have the option." So no limit, no refusal, no warning.

## The shape: one operation
**`add_network(save, dropped stations)`: put a built network into this one, as it is, without the named stations.**
- Cutting is dropping some stations. Joining is doing it again with the next save. Adding to a running game (T-750) is the same call on an open game.
- One network with nothing dropped doesn't go through it: the file opens as today. So the games people start now can't change.
- It runs in the clock worker before the game opens the result, which is an ordinary save. No new save format, and nothing downstream knows.
- **Invariant: a region belongs to exactly one built network.** The builder refuses a list where two networks claim one region. Nothing then
  has to be matched or merged between networks.

## Duplicates: there are almost none (counted)
- Only Taipei (243 stations) and Kaohsiung (78) are built twice, alone and in Taiwan. **Their own entries go**; picking Taipei cuts Taiwan's.
  Their files stay on the server for one update, for pages left open.
- Among the other 61, no station of one lies within 200 m of another's. Osaka and Nagoya share none (nearest 4.2 km); my earlier note guessed a few.
- One station lies in another network's region: Shanghai's Zhaofeng Road, in Suzhou. It stays. Every city network was cut at its edge when built
  (97-100% of stations inside), so **only a country network is ever cut in the game**. Japan as one network (T-8425) replaces its 7 cities the same way.
- **A line in both** is two lines that end at the border: Shanghai and Suzhou 4.4 km apart, Shenzhen and Hong Kong 480 m, Osaka and Nagoya
  4.2 km. Nothing is drawn across; the player can.

## Joining: what already does it, and what is missing
"Copy selection into another save" (`wasm/copy.rs`) already gives new ids to track, stations, lines, joins and links (read). It can't be used as it is:
everything arrives as blueprint, bridges become flat crossings, fares, groups and train periods are reset, buses and ferries are left out, and it goes
through the drawing checks, up to 32 rounds.
- **Split it in two:** renumbering the records (shared), and "make it blueprint" (copy only). `add_network` uses the first and writes straight into
  the network as reading a save does, with no drawing checks. Cost should be near that of reading the file (guess).
- **Ids:** new ones in order, network by network. It returns the new number of each line, since the names file finds lines by number.
- **Names:** files are joined with the line numbers replaced; stations match by place, unchanged. Two lines called "1" stay "1" and keep their symbols.
- **Header:** the builder's saves hold only fleet, fares, clock and cash (read, all 63). Fleets are added up; the rest is a new game's.
- **Settled train rates** can be kept for a network that isn't cut, as nothing of it touches another. A cut network settles again.
- **Proof that nothing is forgotten:** adding a network to an empty one and saving gives the same bytes, for all 61. New record types can't slip by.

## Cutting
**A line runs between its stops in the picked regions.** It ends at its last stop inside; one stop left, and it goes; a gap makes two lines.
Figures for Taiwan are in the first note (Taipei: 31 lines, 13 shortened; 52 possible new ends in all).
Order inside `add_network`, on the country network alone, before joining:
1. Split and shorten the lines (`line_without`), each with a turnback at its new end, as the builder lays them (`cycle_line`, today native only).
2. Keep the time between trains: number of trains worked out again from the shorter round trip.
3. Lines left with the same stops become one, trains added (Taipei keeps eight high speed patterns of 2-4 stops otherwise).
4. Remove the other stations and the track no line's run or turnback needs (`delete_parts`). Deleting first would leave lines unable to turn.
5. A line that can't turn at the edge ends one stop earlier. The builder tries all 52 ends before shipping and names each such case.

**Which region a station is in** comes from the builder: a small file beside the save (`tw.regions.json`, station order), used by its check and by
the game. Working it out in the game from the rough outlines could put a border station on the other side.

## The running side
Counted: 22 of the 61 keep left and 39 right, so any wide mix has both. Paris is on the right (my first note was wrong). Read: a network has one side
(`Network::right_hand`), but each track of a double can already store its own direction, saves keep it, and routes, platforms and capacity read it.

| Option | Takes | Player sees |
|---|---|---|
| **A. Tracks store their direction** (pick) | one function; no save change | every network runs as in reality |
| B. Turn a network round at the join (`flip_right_hand`) | exists | London on the right; some lines moved, some may break |
| C. A side per region | new saved field, about 35 sim files ask "which region", and track across a border has two answers | same as A |
| D. A side per line | two lines on one track could disagree | trains head on |

**A in full:** when a network whose side differs from the game's is added, each double stores the direction it already has. Nothing turns or moves.
The game's side is the start city's and from then on only decides new track on open ground.
- **Is it right for T-8405 too? Yes, the same model.** T-8405 turns the tram or train track first, then stores it; joining only stores it. Both need
  one shared function and T-8405's app fix, which puts waiting riders on the right platform (`platformCrowds.ts`, `stationLife.ts` read one side).
- **Where two sides meet:** never at a join, as networks share no track. A player linking Hong Kong to Shenzhen must swap sides, as in reality.
- **New track:** drawn from existing track it copies its direction (R68). On open ground in London, in a game begun in New York, it runs right. Same
  as in any world game today. A default by country for new track could come later and needs no change to A.
- **Settings' side switch** turns stored directions round too, so the networks stay opposite to each other.
- **Open for the track lead:** a few places still choose by the game's side, not the track's: which side a single track joins (`conns.rs`
  `preferred_side`), uneven track counts (`pair_window`), one-track stations (`stations.rs` 228, 608), passing tracks. The shipped networks
  store their joins, so these shouldn't be asked, but nobody has checked.
- **The check that decides it** (native, no game): load each of the 61, store its directions, switch the game's side, reload, and compare every
  line's path, round trip and trains with before. No difference: A is done. Differences name the readers to change to the track's own side.
- Small leftover: `busesOpposite` is one switch a game, so in a mix a one-way bus stop's dot may be filled on the wrong half in some countries. 
## Everything else
- **Start city** is the first region picked: the clock opens at 07:00 there, the game is named after it, and it is the origin the save records.
- **Fares and upkeep** already go by country in any game; currency is only display. A sandbox spends nothing and earns no goals, achievements or
  leaderboard places. Nothing to build.
- **Failed download:** if one of several fails, nothing starts and the message names it, as today.

## Size
All 61 are 28,033 stations and 3.4 MB as saves (counted), so a new one fits the account's 6 MB; Community takes 4. Measured: New York (1,756 stations)
has all trip figures in 66-117 s, Tokyo (2,411) in 93-138 s in most runs, the big player save (5,884) in 607-684 s at 5.5-5.7 GB. The saves list's formula gives
about 24 GB for all 61, so most computers will run out of memory. Nothing stops the player, as she wants.

## Landings (Astra; guesses from T-8215's 18-29 and T-8248's 34 and 76 minutes)
| | What | Minutes | A player can reach it |
|---|---|---|---|
| 1 | Directions stored on tracks, the check over 61 networks, waiting riders. Shared with T-8405, track lead | 40-60 | no |
| 2 | `add_network` without cutting: split of `copy.rs`, `realsave --join a,b,c`, the same-bytes proof | 70-100 | no |
| 3 | Cutting, the regions file, the builder's check of all ends | 80-120 | no |
| 4 | App: several downloads, names, the click rule and "Select all" in T-8472's window, Taipei's and Kaohsiung's entries out | 50-70 | yes, all at once |

- T-8472 goes first; 1 and 2 don't wait for each other. **No update is published between T-8472 and 4.**
- **After 2, one timing run:** `realsave --join` over all 61 and over Tokyo + Osaka + London, seconds for the join alone. If Tokyo + Osaka + London is
  over about 10 s, the join shows as a step on the loading card. It changes nothing else.
- **After 3:** the seconds to cut Taiwan down to Taipei, in the browser. My earlier guess was 2-10 s.
- **Highest risk:** 3, for ends with no room to turn. If it slips, 4 can ship with whole networks only, Taiwan as one pick.
- **T-750** afterwards: `add_network` on a running game, plus undo cleared and one rule for regions where the player already has track. New string in 4: `newGame.realAll` "Select all", a button.
