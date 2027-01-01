# Phones and "out of memory", December 31 (diagnosis, 2027-01-01, no code changed)

**In short:** a one-day rise in reports per play, with no new players behind it, and the first 11 hours of January 1 look normal again. The best
reading is one or a few saves opened over and over; that is likely, not proven. 0.6 is neither clearly better nor worse for phones.
Counts read from the server 01-01 10:46 UTC (same as the 12-31 19:05 copy for 12-31: days are UTC, so that day was already whole). Scripts: `artifacts/trainworld/scratch/phone-memory/` (`rates.py`, `hist.py`, `repeat.py`, `bursts.py`).
## 1. More phones, or more per play?
**Plays by phone aren't counted.** Stand-in: phone reports per 1,000 plays on *all* devices. A shift in the share of phones would be invisible.

| Day (UTC) | Live | All plays | New browsers | Phone reports | Per 1,000 |
|---|---|---|---|---|---|
| 12-12 to 12-20 | 0.4.7.4, 0.5 beta | 13,357-17,218 | 564-967 | 0-3 | not counted yet: 0.4.7.4 sends nothing |
| 12-21, 22, 23 | the same (betas 0.5.0.5, 0.5.0.6) | 13,589, 13,144, 12,047 | 641, 642, 523 | 105, 134, 78 | 7.7, 10.2, 6.5 (beta plays only: about 50) |
| 12-24, 25, 26 | 0.5.1, 0.5.1.1 | 14,486, 13,548, 13,479 | 588, 623, 533 | 730, 847, 742 | 50, 63, 55 |
| 12-27 | 0.5.2, then 0.5.2.1 | 15,350 | 738 | 131 | 8.5 |
| 12-28, 29, 30 | 0.5.2.1 | 14,273, 13,773, 13,476 | 717, 542, 441 | 95, 116, 109 | 6.7, 8.4, 8.1 |
| **12-31** | 0.5.2.1 | **12,772** | **429** | **222** | **17.4** |
| 01-01 to 10:46 | 0.5.2.1 | 6,158 | 217 | 28 | 4.5 (part of a day, other time zones) |

- December 31 had the fewest plays and new browsers since 12-24, so no holiday crowd and no post. Computers stayed level (25, usual 25-41).
- **"110 a day" is four days old and counts something new.** Up to 0.5.1.1 a phone had nothing lighter to try, so a dead tab went
  straight to the screen and was counted. Since 0.5.2 a save first reopens by itself, lighter, and **that is not counted**. Only games with no step left (or not in a slot yet) are. So 60 per 1,000 in
  0.5.1.1 against 9 in 0.5.2.1 doesn't say phones die less often.
## 2. Who
- **The row** is "page died last time, out of memory": 217 of the 222, on build my6djlg0. It means the tab vanished, not proven memory. It carries
  no phone model, browser, step or save size. One page load sends it once, so each Try again that dies adds one.
- **Signs of repeats (circumstantial):** plays starting in Vienna were 96 against a usual 14, and the extra 82 added no playing time at all.
  No other city had such a burst that day, nor Vienna in the 12 days before. Plays under a minute were about 140 over the 12-30 share. Play counts can't be tied to
  reports, and the burst could also be several people opening one shared game. Some 7 to 25 browsers a day open 30+ games anyway.
- **Feedback since 12-28** (71 reports, then the server answered "too many requests" and I stopped): two carry a died game, both Chrome on ARM graphics
  (Android by the look of it), one trip worker. One had 889 stations and died in play. The other had 2,644 stations and was still in its first calculation after 22 minutes.
  None of the few iPhone reports has one, so iPhone as the usual suspect is neither shown nor ruled out.
## 3. Where a phone's memory goes
Emulated iPhone, shipped Tokyo, November builds (notes/T-4086.md, T-3940.md); iOS kills a tab near 1.4-2 GB. No real phone was ever measured.

| Part | MB |
|---|---|
| Whole tab, highest / settled | about 1,390 / 1,250 |
| The one trip worker's WASM | 380-430, about 200 of it only while solving |
| Clock worker; the page | about 210; about 160 |
| Same save without trips, highest / settled | 1,004 / 612 |

- **Already limited on phones:** one trip worker that also does the side work, no trip cache, WASM grows 8 MB at a time, trips in less detail and
  intercity off by default, 12 map tiles kept per source (28 elsewhere), map drawn at 2x at most, outlines kept compact, a question before opening 1,600+ stations
  where the browser hides its memory. After a stop: map at 1x, then no trips (a phone has two steps). Past that, only map, track and clock worker are left.
## 4. What 0.6 changes for a phone (read and from desktop runs; nothing run as a phone)
- **Helps:** the first draw after a load or edit holds only track near the view (T-8206, graphics memory on big saves); the base map draws no buildings;
  the drives table takes 84 MB less once a trip panel or the travel time map needs it (T-8624).
- **Helps or hurts by save:** converting a 0.4 save, polska 167 -> 97 MB, game-day-324 608 -> 1,116 MB (T-8292; that one is out of a phone's reach anyway).
- **Hurts a little:** trip workers' WASM 548 against 484 MB on a computer with three workers; a phone has one, so perhaps 20-60 MB (a guess). The larger
  WASM file is 10.6 MB against 8.9. Loading takes 12% more processor time. The phone limits above are unchanged.
- Whole game on desktop: 1,808 against 1,803 MB settled. A phone at the edge could tip either way.
## 5. What I would do
- **For players this evening: nothing.** The live build hasn't changed since 12-27 and the rise didn't last; any memory change now would go out untested on a phone.
- **One small safe thing, about 30-45 minutes, no player text:** make the count say what happened. In `main.ts:219` add the step, and loading or playing, to the
  row; and send a row when a game reopens lighter. Without it 0.6 can't be judged on phones either. Keep "out of memory" in the line for the readers.
  Check the privacy page's sentence on what is sent first.
- **Later:** *A big save opens on a phone.* Context: some games probably die even on the last step (the count can't say how many). Goal: shipped Tokyo and a 2,000-station save open without trips on a real
  iPhone and an Android phone, with the highest memory known. Start by measuring 0.6 on the emulated phone (T-4086's driver).
- **The player today:** the page reloads; the game opens lighter with a notice, and past the last step a full screen says "Ran out of memory. Close other apps and tabs, then
  try again." with Try again. **The save is safe**: it is in the browser's storage and autosaves about every minute (up to three while building), so only the last minutes are lost. A new game not yet saved, or an unsaved file, can be lost.
