## 1. Strings to change

### noritetsu/dist/account.js:65
current: Could not reach the server.
suggested: Can't reach the server. Try again in a moment.
why: stiff uncontracted error, no next step

### noritetsu/dist/account.js:72
current: The server answered ${r.status}.
suggested: Server error (${r.status}). Try again.
why: quirky personification ("answered"), no next step

### noritetsu/dist/account.js:244
current: Not saved to your account: the server could not be reached.
suggested: Not saved to your account. Can't reach the server.
why: two-part colon line, passive voice

### noritetsu/dist/account.js:323
current: Not saved to your account: another device was saving at the same time.
suggested: Not saved because another device saved at the same time. Reload or edit again to retry.
why: two-part colon line, no next step

### noritetsu/dist/account.js:437
current: log in instead
suggested: sign in instead
why: synonym drift ("sign in" used everywhere else)

### noritetsu/dist/account.js:439
current: log in
suggested: sign in
why: synonym drift ("sign in" used everywhere else)

### noritetsu/dist/account.js:440
current: create an account
suggested: create account
why: inconsistent with "create account" on line 436

### noritetsu/dist/account.js:452
current: Signed in as <b>${esc(a.username)}</b>.
suggested: Signed in as <b>${esc(a.username)}</b>
why: period on a short fragment

### noritetsu/dist/account.js:453
current: Signed in with Google.
suggested: Signed in with Google
why: period on a short fragment

### noritetsu/dist/account.js:453
current: Signed in.
suggested: Signed in
why: period on a short fragment

### noritetsu/dist/account.js:462
current: remove
suggested: remove email
why: button should name the object it acts on

### noritetsu/dist/account.js:474
current: Delete your account? Your cloud saved trainsworld games, leaderboard entries and shared networks are deleted too. Local saves will stay.
suggested: Delete your account? Your synced rides, leaderboard entries and cloud-saved trainsworld games and shared networks will be deleted too. Local saves stay.
why: missing hyphen, omits synced rides, slightly clunky

### noritetsu/dist/account.js:482
current: keep it
suggested: keep account
why: vague pronoun on a confirmation button

### noritetsu/dist/account.js:489
current: save
suggested: save password
why: button should name the object it acts on

### noritetsu/dist/account.js:501
current: turn off
suggested: turn off sharing
why: button should name the object it acts on

### noritetsu/dist/account.js:530
current: Google sign-in could not load.
suggested: Couldn't load Google sign-in. Reload the page to try again.
why: stiff uncontracted error, no next step

### noritetsu/dist/account.js:531
current: Google sign-in could not load.
suggested: Couldn't load Google sign-in. Reload the page to try again.
why: stiff uncontracted error, no next step

### noritetsu/dist/account.js:592
current: Link copied.
suggested: Link copied
why: period on a short status fragment

### noritetsu/dist/account.js:633
current: Link sent.
suggested: Reset link sent
why: vague ("Link"), period on a fragment

### noritetsu/dist/account.js:653
current: Password changed.
suggested: Password changed
why: period on a short status fragment

### noritetsu/dist/account.js:778
current: Share of a country
suggested: By country
why: stiff phrasing for a dropdown group

### noritetsu/dist/account.js:799
current: sign in to be listed
suggested: sign in to join
why: synonym drift ("join" is used on line 805 and in privacy.html)

### noritetsu/dist/account.js:803
current: name to show
suggested: display name
why: synonym drift ("display name" is used in privacy.html and terms.html)

### noritetsu/dist/account.js:805
current: join
suggested: join leaderboards
why: button should name the object (matches "leave the leaderboards")

### noritetsu/dist/poster.js:769
current: Loading the lines of ${missing.length > 3 ? `${missing.length} countries` : missing.map(regionName).join(', ')}
suggested: Loading ${missing.length > 3 ? `${missing.length} countries` : missing.map(regionName).join(', ')}…
why: stiff "the lines of" phrasing

### noritetsu/dist/poster.js:772
current: Working out the ridden lines
suggested: Finding your ridden lines…
why: folksy/Claude-ish "Working out"

### noritetsu/dist/poster.js:774
current: There are no rides to draw yet.
suggested: No rides yet. Add a ride first.
why: wordy, no next step

### noritetsu/dist/poster.js:837
current: The map for the image did not load.
suggested: Map timed out while loading. Try again.
why: clunky phrasing, uncontracted, no next step

### noritetsu/dist/poster.js:984
current: The browser could not make the image.
suggested: Couldn't make the PNG. Try again.
why: stiff uncontracted error, no next step

### noritetsu/dist/poster.js:1026
current: close
suggested: Close
why: inconsistent casing with Preview, Download PNG, Copy image in the same dialog

### noritetsu/dist/poster.js:1108
current: Saved.
suggested: Saved
why: period on a one-word status

### noritetsu/dist/poster.js:1108
current: Copied.
suggested: Copied
why: period on a one-word status

### noritetsu/dist/poster.js:1108
current: ${res.w} by ${res.h} px
suggested: ${res.w} × ${res.h} px
why: folksy "by" instead of standard × for pixel dimensions

### noritetsu/dist/poster.js:1111
current: The image could not be made.
suggested: Couldn't make the image. Try again.
why: passive voice, uncontracted, no next step

### noritetsu/dist/poster.js:1124
current: fit
suggested: Fit
why: inconsistent casing with other buttons in the same dialog

### noritetsu/dist/share.js:65
current: This browser cannot make a share link.
suggested: This browser can't make a share link. Try another browser, or export your rides.
why: uncontracted, no next step

### noritetsu/dist/share.js:78
current: Link copied.
suggested: Link copied
why: period on a short status fragment

### noritetsu/dist/share.js:78
current: Copy this link.
suggested: Copy this link
why: period on a short label

### noritetsu/dist/share.js:122
current: Shared rides. <a href="${location.pathname}">Open your own map</a>
suggested: Shared rides · <a href="${location.pathname}">Open your own map</a>
why: period on a fragment used as a separator

### noritetsu/dist/share.js:136
current: This share link could not be read.
suggested: Couldn't read this share link. Check that you copied the whole URL.
why: passive voice, uncontracted, no next step

### noritetsu/dist/privacy.html:27
current: noritetsu is a map of passenger railways that you can use to record the lines you have
ridden. It is a hobby project run by one person, Anita. This page describes what it stores
about you.
suggested: noritetsu is a passenger rail map for logging lines you've ridden. It's a hobby project run
by Anita.
why: wordy "that you can use to", meta-signpost sentence ("This page describes...")

### noritetsu/dist/privacy.html:32
current: Your rides are saved in your own browser and are never sent anywhere. Clearing your
browser's site data deletes them.
suggested: Your rides stay in your browser and are never sent anywhere. Clearing your browser's site
data deletes them.
why: double passive ("are saved ... and are never sent"), filler "own"

### noritetsu/dist/privacy.html:44
current: A summary of your rides (distance in total and per country, and per-country
    percentages), saved with your rides for the leaderboards.
suggested: Your ride totals (overall distance, plus distance and percentage per country), saved for
    the leaderboards.
why: repetitive ("your rides ... your rides", "per country, and per-country")

### noritetsu/dist/privacy.html:53
current: Your rides are private. If you make a share link, anyone with that link can see the lines
and stations you have ridden, your distance and percentages, and the lists you have starred
or reordered, but not your ride dates, notes, or when you logged them. You can turn a share
link off at any time, and the old link stops working.
suggested: Your rides are private. Anyone with your share link can see your ridden lines and stations,
your distance and percentages, and your starred or reordered lists. They cannot see your ride
dates, notes, or when you logged them. You can turn a share link off at any time, and the
old link stops working.
why: long run-on sentence with a tacked-on ", but not..." clause

### noritetsu/dist/privacy.html:61
current: There are no ads, and noritetsu does not use tracking cookies or sell or share your data.
The server sees your IP address with each request and uses it to limit abuse; it is not
kept with your account. The map itself loads from Cloudflare, OpenFreeMap, unpkg and jsDelivr,
and the sign-in button from Google; those services see requests as they would from any
website.
suggested: There are no ads, no tracking cookies, and your data is never sold or shared. The server
sees your IP address with each request to limit abuse, and doesn't store it with your
account. The map loads from Cloudflare, OpenFreeMap, unpkg and jsDelivr, and the sign-in
button loads from Google. Those services see requests the same as from any other website.
why: back-to-back semicolons (dash substitute), filler "itself"

### noritetsu/dist/privacy.html:66
current: Saved rides are not currently backed up.
suggested: Saved rides are not backed up.
why: hedge word ("currently"), inconsistent with terms.html

### noritetsu/dist/privacy.html:69
current: You can delete your account from the account panel on the map. That removes your rides,
login details, email address and leaderboard entries from the server straight away, and your trainsworld
games, scores, shared networks and feedback with them.
suggested: You can delete your account from the account panel on the map. That immediately deletes
your rides, login details, email address and leaderboard entries from the server, along with
your trainsworld games, scores, shared networks and feedback.
why: British/Claude-ish "straight away", awkward trailing "with them"

### noritetsu/dist/terms.html:27
current: noritetsu is a free hobby project run by one person. By using it, you agree to the
following.
suggested: noritetsu is a free hobby project run by one person. Using it means you agree to these
terms.
why: boilerplate signpost ("agree to the following")

### noritetsu/dist/terms.html:35
current: Accounts are optional. You are responsible for keeping your password safe. A password
account with no recovery email cannot be recovered if you forget the password.
suggested: Accounts are optional. Keep your password safe. If you forget it and haven't set a recovery
email, you won't be able to get back into your account.
why: repetitive ("password" three times, "recovery ... recovered"), stiff passive

### noritetsu/dist/terms.html:41
current: Leaderboard numbers are reported by your own browser. Do not enter rides you have not
taken to climb a leaderboard. Display names must not be offensive or impersonate anyone.
Names, leaderboard entries or accounts that break these rules may be removed.
suggested: Leaderboard numbers come from your browser. Don't log rides you haven't taken to climb a
leaderboard. Display names must not be offensive or impersonate anyone. Names, leaderboard
entries or accounts that break these rules may be removed.
why: passive "are reported by", filler "own", stiff uncontracted "Do not ... have not"

### noritetsu/dist/terms.html:50
current: Data handling is described on the <a href="privacy.html">privacy page</a>.
suggested: See the <a href="privacy.html">privacy page</a> for what data is stored.
why: passive corporate phrasing ("Data handling is described")

---

## 2. Patterns

1. **Stiff, passive, uncontracted errors with no next step**
   - Example: `The image could not be made.` ([poster.js:1111](file:///c:/Users/anita/projects/maps/noritetsu/dist/poster.js#L1111))
   - Why it reads as machine-written: Passive "could not be made" / "could not be reached" / "could not be read" without contractions sounds like a template error, and leaves the user with nothing to do.
   - How to write it instead: Use contractions and active voice, and add the next step ("Couldn't make the image. Try again.").

2. **Synonym drift for the same action or concept**
   - Example: `Sign in` / `Signed in` throughout [account.js](file:///c:/Users/anita/projects/maps/noritetsu/dist/account.js), switching to `log in` and `log in instead` at [account.js:437-439](file:///c:/Users/anita/projects/maps/noritetsu/dist/account.js#L437-L439) (also `display name` vs `name to show`, `join` vs `be listed`).
   - Why it reads as machine-written: Models vary wording across files or sessions without noticing, which makes a UI feel stitched together.
   - How to write it instead: Pick one term per concept (`sign in`, `display name`, `join`) and check other files before naming a new control.

3. **Periods on short fragments and status labels**
   - Example: `Link copied.` ([account.js:592](file:///c:/Users/anita/projects/maps/noritetsu/dist/account.js#L592)), `Saved.` / `Copied.` ([poster.js:1108](file:///c:/Users/anita/projects/maps/noritetsu/dist/poster.js#L1108)).
   - Why it reads as machine-written: Punctuating one- and two-word UI statuses like prose makes small dialogs feel oddly stiff.
   - How to write it instead: Leave short labels, badges, and status fragments bare; put periods only on full sentences.

4. **Over-crafted "plain" phrasing (Claude-ese)**
   - Example: `Loading the lines of ...` ([poster.js:769](file:///c:/Users/anita/projects/maps/noritetsu/dist/poster.js#L769)), `${res.w} by ${res.h} px` ([poster.js:1108](file:///c:/Users/anita/projects/maps/noritetsu/dist/poster.js#L1108)), `The server answered ${r.status}.` ([account.js:72](file:///c:/Users/anita/projects/maps/noritetsu/dist/account.js#L72)).
   - Why it reads as machine-written: Trying too hard to sound plain or literary produces slightly unusual idioms that real web apps don't use.
   - How to write it instead: Use the ordinary, direct UI phrasing (`Loading …`, `×`, `Server error`).

5. **Vague single-word or pronoun buttons**
   - Example: `remove` ([account.js:462](file:///c:/Users/anita/projects/maps/noritetsu/dist/account.js#L462)), `keep it` ([account.js:482](file:///c:/Users/anita/projects/maps/noritetsu/dist/account.js#L482)), `turn off` ([account.js:501](file:///c:/Users/anita/projects/maps/noritetsu/dist/account.js#L501)).
   - Why it reads as machine-written: Generic verbs force the reader to re-read the surrounding box to be sure what clicking will do.
   - How to write it instead: Pair the verb with its object (`remove email`, `keep account`, `turn off sharing`).

6. **Semicolons and colons as two-part crutches**
   - Example: Two consecutive semicolons in [privacy.html:61-65](file:///c:/Users/anita/projects/maps/noritetsu/dist/privacy.html#L61-L65) and `Not saved to your account: another device was saving at the same time.` ([account.js:323](file:///c:/Users/anita/projects/maps/noritetsu/dist/account.js#L323)).
   - Why it reads as machine-written: When em dashes are avoided, Claude falls back on semicolons and colons that keep the same two-part cadence.
   - How to write it instead: Split into two short sentences or join plainly with "and" or "because".

7. **Mixed button casing in the same dialog**
   - Example: `Preview`, `Download PNG`, `Copy image` next to lowercase `close` and `fit` in [poster.js:1026-1038](file:///c:/Users/anita/projects/maps/noritetsu/dist/poster.js#L1026-L1038) and [poster.js:1124](file:///c:/Users/anita/projects/maps/noritetsu/dist/poster.js#L1124).
   - Why it reads as machine-written: Inconsistent capitalization within one panel looks assembled across separate prompts.
   - How to write it instead: Use one casing consistently across every button in a dialog.

---

## 3. Counts

Read 166 user-facing strings across the 5 files; suggested changes for 51.
