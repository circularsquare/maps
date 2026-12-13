# Lines taking long ways round: does 0.5.0.1 fix it? (12-12)

## For Anita

Short answer: mostly no. 0.5.0.1 gets more old lines running, but nothing in it changes which way a running line goes
(T-6342 only made stop clicks faster; it was checked to pick the same routes).
1. Most of the complaints (Noyaxae, weik, about 12 posts, 12-08 to 12-12): a line through a city loop with one-way or
   island stations shuffles its stops, runs the loop twice, or runs far past its last stop. Live 0.4.7 does it too, so
   it isn't new in the beta. Fix: T-6283 (outside exact mode, each stop edit puts the line in the quickest order found
   and a loop runs once; exact mode keeps your order). Not in 0.5.0.1; its first step can start now.
2. Old lines changing shape when a 0.4 save is converted (weik wants a warning if a line gets ~1% longer). T-6336,
   running now, mends lines that used to turn back partway, keeping their stops; not in 0.5.0.1. Nothing checks a
   converted line's length against 0.4 yet: a small task if you want one.
3. Smaller, neither in 0.5.0.1: lines turning back on planned track after loading (T-6285), and the route search
   pricing a turnaround differently from the line's round trip, so a stop click can pick a slower route (T-6348).

## Reports

Live = 0.4.7.x; beta = the 0.5 beta (up since 12-12 ~01:45). Discord ids are message ids in bug-reports unless said;
the 12-12 messages were read from Discord read-only for this note (14 days, bug-reports and general).

### A. Loops, one-way stations and stop order (T-6283)

| Id | Date | Build | What they saw |
|---|---|---|---|
| Noyaxae 1579783531318616094 (general) | 12-08 | live | one-way city loop section: the line goes through the loop twice, no reason given |
| Noyaxae 1581238422339723305 | 12-12 04:16 | live and beta | line through a city loop to a single terminus: fine with 1 loop station; with 2+ it turns around and runs track twice; with all 5 it runs about 100 km past its terminus to the end of built track; exact mode adds Balmoral a second time |
| Noyaxae 1581238914193039471 | 12-12 04:18 | beta | older lines did it too; rebuilding track sometimes fixed it; the update broke an older line into running the same track twice |
| Noyaxae 1581241400786165811 | 12-12 04:28 | beta | screenshot: after Richmond the line goes back round the city loop (Flinders St, Southern Cross, Flagstaff, Melbourne Central, Parliament), "11 stations passed" between stops, "even when in the correct order" |
| weik 1581255379097092198 | 12-12 05:24 | beta | "a lot more prone to going off on some loop on its own" |
| Noyaxae 1581258647567335520 | 12-12 05:37 | beta | "an 8 hour route instead of a 45 min route" |
| weik 1581293316354347183 | 12-12 07:55 | beta | the beta is bad at working out station order |
| Noyaxae 1581295324612403251 | 12-12 08:03 | beta | one-way or island stations make the line run tracks several times |
| Noyaxae 1581296051141214262 | 12-12 08:05 | beta (unsure) | runs through both platforms but can't stop at both |
| weik 1581297024035328060, 1581301243505156271 | 12-12 08:09, 08:26 | beta | intercity line: "x stations passed" add refused, "No track connects these stations in this order" (a refusal, not a detour; same order code) |
| 눅눅한밀크티 (nunuk-han milk tea) 1581228776186978305 | 12-12 03:38 | beta | long-distance lines: "sometimes the routing or stop order gets messed up" |
| Noyaxae 1581374730730999848 (Melbourne save) | 12-12 13:18 | beta | Williamstown "still passes on itself somewhere" |
| Demi 1576050245706719253 | 11-27 | live | shift-click to make a stop one way ignored, so the line takes long detours; that one-way stop fault was fixed on master (T-4714, T-4817, T-5900), so it is in the beta |

Cause (notes/T-6283-diagnosis.md, notes/T-6283-plan3.md): each stop edit re-decides which run (out or back) a station
on one-way track goes in, and keeps the click order, so stops on a loop with a choice of direction land out of order
and the line runs the loop again to reach them. Not reproduced yet: no save from Noyaxae's loop line or weik's
intercity line (the Melbourne save is a different set of lines).

Covered by T-6283 (P2), current goal from her 12-12 (DECISIONS.md Track): outside exact mode the click order doesn't
matter, each stop edit re-orders the line into the quickest order found, and a loop runs once; exact mode keeps the
clicked order. Landings L1 (hop table, no player change), L2 (drag and Sort stops go on normal lines), L3 (re-order on
every edit). L1 was waiting on T-6342 and T-6353; both have landed. **Not in 0.5.0.1.**

### B. Old lines change route when a 0.4 save converts (T-6336; a gap)

| Id | Date | Build | What they saw |
|---|---|---|---|
| weik 1581372935170433075, 1581373080192950333 | 12-12 13:11-13:12 | beta | asks that a converted line keep roughly its 0.4 shape, and that the game flag it if the line gets longer by more than ~500 m or 1% |
| Noyaxae 1581238914193039471 | 12-12 04:18 | beta | the update made an older line run the same track twice |
| Noyaxae 1581374730730999848 | 12-12 13:18 | beta | Eltham/Hurstbridge "re-broke with the update" |

Cause (notes/T-6337.md cause A): 0.4 let a line reverse partway along double track with no crossover; 0.5 refuses
that step, and the old-save mend never tried those lines. Where the router does find a way, it can only use the
moves 0.5 allows, so the path can differ from 0.4's. T-6332 (in 0.5.0.1) gives old two-way lines a newly routed return
run, which is another place a converted line's path can change.

Covered by T-6336 (P1, running since 18:53): old saves send every line failing the strict check through the mend, with
partway crossovers allowed, so those lines "run on their original stops". **Not in 0.5.0.1.** Gap: nothing compares a
converted line's length or path with what it was in 0.4, so a mended line that got longer passes silently. A check in
the mend (or after load) that reports lines whose round trip grew by more than a set share would answer weik's ask.

### C. Lines run on past where they should end

| Id | Date | Build | What they saw | Task |
|---|---|---|---|---|
| あざちゃん (Aza-chan) 1581209920160661577 | 12-12 02:23 | beta | 0.4.7 save: A-B built, B-C planned; after loading the line turns back at C | T-6285 (P2), not in 0.5.0.1 |
| her Tallinn line 4 (repeats.md) | 12-03 | master | runs well past Bastioni kaigud though a crossover is just past it | T-5348, done 12-09 (in the beta) |

The 100 km run past the terminus in Noyaxae's post sits in group A (it starts when loop stations are added).

Missing end crossovers (weik 1581196569003425995 real network starts, Max Xiong's conversion note, 佐々木マコ (Sasaki
Mako) 1581338265561080029) make lines stop, not take long ways round, so they're out of scope here; T-6299, T-6332,
T-6335 (0.5.0.1), T-6323 (lands after the 0.5.0.1 publish), T-6333 cover them.

### D. Two prices for one turnaround (T-6348)

No player report traced to it. From test t5348 (notes/T-6342-diag.md, -diag3.md): the route search charges a full
turnaround for a reversal that the stored round trip counts as the line end's own turn and charges nothing; ten such
differences in all. Effect: a stop click can rank a slower placement or route above a quicker one. T-6342 left picks
unchanged on purpose. T-6348 (P2, 3 landings, about 2.5 h) gives one price; **not in 0.5.0.1**, next track slot after it.

### Not about line routes: riders' trips

- 1795954868-c31de5ac, 11-29, live (Tokyo, Japanese): "in some places clearly roundabout routes are chosen". T-4718
  read the save: riders, not lines; an infrequent direct line loses riders to frequent changes (the random-arrival
  rule). Proposal left with her there (board group g217).
- weik 1578679298196242552, 12-05, live: riders change at Kuantan instead of staying on a through train. Rider
  choice, not line routing.

## What 0.5.0.1 holds (notes/plan-0.5.0.1.md, handoff)

T-6299, T-6332, T-6335, T-6353 (landed or landing), T-6342 (speed only, same picks), T-6349, T-6350, T-6300 (alert
and after-load retry; changes no route). T-6323 lands after the publish. T-6283, T-6336, T-6348, T-6285 are not in it.
