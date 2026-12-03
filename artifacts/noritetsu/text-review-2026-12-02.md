# noritetsu text sweep, 2026-12-02

Gemini 4 Neon (medium) read every visitor-facing string in noritetsu/dist and suggested rewordings
(raw answers: artifacts/noritetsu/gemini/out-index-a.md, out-index-b.md, out-other.md). It read
374 strings and suggested 111 changes. Below, each one with my pick:

- **take**: use Gemini's wording
- **mine**: use my edit of it (shown)
- **keep**: leave the current text (reason given)

Reply with the numbers you'd change ("all your picks, but 12 keep, 40 take"), or reword any line.
Nothing is applied yet.

One general call I made: the small grey action buttons (`close`, `expand`, `undo`, `remove`,
`delete`, `clear`, `fit`, `note`...) are lowercase everywhere in noritetsu, so I kept them lowercase
and skipped Gemini's ten "capitalise this" items. The bigger buttons (`Add ride`, `Export`,
`Poster`) stay sentence case.

## About panel and top bar (index.html)

1. `Travel tracker` -> `My rides` . **keep** (the two mode names may be yours)
2. `View all lines` -> `All lines` . **keep** (same)
3. `Track which trains you've ridden on!` -> `Track the trains you've ridden.` . **keep** (reads like your voice)
4. `To record a ride, click a line, then in the line diagram pick your start and end points, then click "Add ride". You can also record a ride by selecting a station and selecting "trace a journey".`
   -> `Click a line, pick your start and end stations in the diagram, and click "Add ride". Or click a station and pick "trace a trip".` . **take** (with "trip", see 19)
5. `If you don't have an account, rides are saved only in this browser. If you do, they are also saved online and can be opened from your other devices, and you can share your map with friends. Shared maps leave out ride dates and notes.`
   -> `Without an account, your rides stay in this browser. Sign in to sync them across devices and share your map. Shared maps leave out dates and notes.` . **take**
6. `Line data comes from each country's rail register and OpenStreetMap.` -> (remove) . **take** (the credit line under it says the same)
7. `Search a line or a station` -> `Search lines and stations` . **take**
8. `Loading the search index and the lines of Germany…` -> `Loading search and lines for Germany…` . **take**
9. `Could not save. Browser storage may be full or blocked.` -> `Could not save. Clear some browser storage or allow storage for this site.` . **mine:** `Couldn't save. Your browser's storage may be full, or blocked for this site.` (Gemini's version tells people to clear storage, which could wipe their rides)
10. `Could not load regions.json, so no country knows where it is. Run tools/build_regions.py.` -> `Couldn't load the country list. Try reloading the page.` . **take**
11. `That file does not look like a noritetsu export.` -> `Couldn't read that file. Choose a JSON file exported from noritetsu.` . **take**

## Lists and tabs (index.html)

12. `Click a line to start recording a trip!` -> `Click a line to add a ride.` . **take**
13. `3 rides not found in the current data.` -> `3 rides not in the current map data` . **take**
14. `Loading its lines…` / `loading its lines` -> `Loading lines…` / `loading lines` . **take**
15. `No operator started yet.` -> `No operators yet` . **mine:** `No operators ridden yet`
16. `No line started yet.` -> `No lines yet` . **mine:** `No lines ridden yet`
17. `unfinished longest first` (sort button) -> `sort by unfinished, longest first` . **take** (matches `sort by length`)
18. `and 120 older.` -> `and 120 older` . **take**

## Trips (index.html)

19. `trace a journey` / `trace a journey from here` / `Trace a journey` -> `trace a trip` / `trace a trip from here` / `Trace a trip` . **take** (the tab says Trips)
20. `Click the stations in the order you passed them, including every change of train.` -> `Click the stations in order, including where you changed trains.` . **take**
21. `No line calls at both.` -> `No line stops at both.` . **take**
22. `Add` (end of tracing) -> `Add trip` . **take**
23. `Added a journey to Cork, 3 rides` -> `Added trip to Cork (3 rides)` . **take**
24. `remove` (one leg, two places) -> `remove leg` . **take**
25. `delete` (whole trip, two places) -> `delete trip` . **take**
26. `Delete this trip, all 3 legs?` -> `Delete this 3-leg trip?` . **take**
27. `Removed a trip of 3 legs` -> `Removed a 3-leg trip` . **take**
28. `Changed the date of a trip` -> `Changed trip date` . **take**
29. `all` (a one-ride trip over a whole line) -> `whole line` . **take**

## Line view (index.html)

30. `rode all` (button) -> `mark whole line ridden` . **mine:** `mark all ridden`
31. `rode every line` (operator button) -> `mark every line ridden` . **take**
32. `Added all 12 lines of Luas` -> `Marked 12 Luas lines ridden` . **take** (also fixes "1 lines")
33. `operator not stated` -> `unknown operator` . **take**
34. `the line continues elsewhere` -> `continues elsewhere` . **take**
35. `continues round` (loop cap) -> `loops around` . **take**
36. `to Uchiko by the Uchiko Line` -> `to Uchiko on the Uchiko Line` . **take**
37. `Looking past the junction…` -> `Loading stops past the junction…` . **take**
38. `This line does not join those two.` -> `This line doesn't connect those two stops.` . **take**
39. `, the other way round` / `the other way round` (three places) -> `around` . **take**
40. route choices: `by the track drawn` -> `drawn track`; `by the other track` -> `other track`; `by the other track at X` / `between X and Y` -> `other track at X` / `between X and Y` . **mine:** `the drawn track`, `the other track`, `the other track at X`, `the other track between X and Y` (they sit beside "the short way")
41. `not via Dundrum` -> `skipping Dundrum` . **keep** ("skipping" reads as missing stops; this is a route choice)

## Account (account.js)

42. `Could not reach the server.` -> `Can't reach the server. Try again in a moment.` . **take**
43. `The server answered 500.` -> `Server error (500). Try again.` . **take**
44. `Not saved to your account: the server could not be reached.` -> `Not saved to your account. Can't reach the server.` . **take**
45. `Not saved to your account: another device was saving at the same time.` -> `Not saved because another device saved at the same time. Reload or edit again to retry.` . **mine:** `Not saved to your account. Another device saved at the same time, so reload and try again.`
46. `log in instead` / `log in` -> `sign in instead` / `sign in` . **take** (everything else says sign in)
47. `create an account` -> `create account` . **take**
48. `Signed in as anita.` / `Signed in with Google.` / `Signed in.` -> no full stops . **take**
49. `remove` (recovery email) -> `remove email` . **take**
50. `Delete your account? Your cloud saved trainsworld games, leaderboard entries and shared networks are deleted too. Local saves will stay.`
    -> `Delete your account? Your synced rides, leaderboard entries and cloud-saved trainsworld games and shared networks will be deleted too. Local saves stay.` . **take**
51. `keep it` -> `keep account` . **take**
52. `save` (new password) -> `save password` . **take**
53. `turn off` (share link) -> `turn off sharing` . **take**
54. `Google sign-in could not load.` (two places) -> `Couldn't load Google sign-in. Reload the page to try again.` . **take**
55. `Link copied.` / `Password changed.` -> no full stops . **take**
56. `Link sent.` (password reset) -> `Reset link sent` . **take**
57. `Share of a country` (leaderboard menu group) -> `By country` . **mine:** `% of a country`
58. `sign in to be listed` -> `sign in to join` . **take**
59. `name to show` (placeholder) -> `display name` . **take**
60. `join` -> `join leaderboards` . **take** (matches "leave the leaderboards")

## Poster and share links (poster.js, share.js)

61. `Loading the lines of Germany` -> `Loading Germany…` . **take**
62. `Working out the ridden lines` -> `Finding your ridden lines…` . **take**
63. `There are no rides to draw yet.` -> `No rides yet. Add a ride first.` . **take**
64. `The map for the image did not load.` -> `Map timed out while loading. Try again.` . **mine:** `The map didn't load. Try again.` (it isn't always a timeout)
65. `The browser could not make the image.` / `The image could not be made.` -> `Couldn't make the image. Try again.` . **take**
66. `Saved.` / `Copied.` -> no full stops . **take**
67. `2400 by 1600 px` -> `2400 × 1600 px` . **take**
68. `This browser cannot make a share link.` -> `This browser can't make a share link. Try another browser, or export your rides.` . **take**
69. `Copy this link.` -> `Copy this link` . **take**
70. `Shared rides. Open your own map` -> `Shared rides · Open your own map` . **take**
71. `This share link could not be read.` -> `Couldn't read this share link. Check that you copied the whole URL.` . **take**

## Privacy and terms

Gemini kept every promise as strong as it was; I checked each.

72. privacy intro: `noritetsu is a map of passenger railways that you can use to record the lines you have ridden. It is a hobby project run by one person, Anita. This page describes what it stores about you.`
    -> `noritetsu is a passenger rail map for logging lines you've ridden. It's a hobby project run by Anita.` . **take**
73. `Your rides are saved in your own browser and are never sent anywhere.` -> `Your rides stay in your browser and are never sent anywhere.` . **take**
74. `A summary of your rides (distance in total and per country, and per-country percentages), saved with your rides for the leaderboards.`
    -> `Your ride totals (overall distance, plus distance and percentage per country), saved for the leaderboards.` . **take**
75. share-link paragraph: one long sentence ending ", but not your ride dates, notes, or when you logged them" split into two, the second `They cannot see your ride dates, notes, or when you logged them.` . **take**
76. `There are no ads, and noritetsu does not use tracking cookies or sell or share your data. The server sees your IP address with each request and uses it to limit abuse; it is not kept with your account. The map itself loads from ...; those services see requests as they would from any website.`
    -> `There are no ads, no tracking cookies, and your data is never sold or shared. The server sees your IP address with each request to limit abuse, and doesn't store it with your account. The map loads from Cloudflare, OpenFreeMap, unpkg and jsDelivr, and the sign-in button loads from Google. Those services see requests the same as from any other website.` . **take**
77. `Saved rides are not currently backed up.` -> `Saved rides are not backed up.` . **take**
78. account deletion: `... from the server straight away, and your trainsworld games, scores, shared networks and feedback with them.` -> `That immediately deletes your rides, login details, email address and leaderboard entries from the server, along with your trainsworld games, scores, shared networks and feedback.` . **take**
79. terms intro: `By using it, you agree to the following.` -> `Using it means you agree to these terms.` . **take**
80. `You are responsible for keeping your password safe. A password account with no recovery email cannot be recovered if you forget the password.` -> `Keep your password safe. If you forget it and haven't set a recovery email, you won't be able to get back into your account.` . **take**
81. `Leaderboard numbers are reported by your own browser. Do not enter rides you have not taken to climb a leaderboard.` -> `Leaderboard numbers come from your browser. Don't log rides you haven't taken to climb a leaderboard.` . **take**
82. `Data handling is described on the privacy page.` -> `See the privacy page for what data is stored.` . **take**

Skipped as casing only (kept lowercase, see the top): close, expand, shrink, undo, note, remove
last stop, clear, poster close, fit.

## Habits Gemini saw across the site

For the noritetsu notes, so later text avoids them:

- **Stiff error lines with no next step**: "could not be made", "could not be read". Use "couldn't",
  and say what to try.
- **British rail register**: "calls at", "the other way round", "change of train", "straight away",
  "working out". Plain American: stops at, around, changed trains, right away.
- **One word per thing**: trip, not journey; sign in, not log in; display name, not name to show.
- **"the X of Y" in short status lines**: "the lines of Germany", "a trip of 3 legs". Fold it:
  "Germany's lines", "a 3-leg trip".
- **Bare verbs on buttons beside other buttons**: remove/delete in one card. Name the object.
- **Past tense on buttons**: "rode all". Buttons are commands: "mark all ridden".
- **Semicolons and colons doing a dash's job**: "Not saved: another device...". Two sentences.
- **Full stops on fragments**: "Link copied.", "Saved.".
