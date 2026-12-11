# Playtest 12-11 on 8800 (build 0fd3d81e): the Asahikawa share, "Try again", ?beta=optin

Read-only look; nothing fetched, nothing changed. See notes/asahikawa-load-2026-12-11.md for the hang itself (T-6179).

## 1. Which share, and where its bytes are

The diagnostics carry no share id, title or author. `diag-asahikawa-1334.json` holds three sessions:

| session | start (UTC) | what |
|---|---|---|
| c1807b47 | 18:26:15 | first Asahikawa open: clock-attached, then one heartbeat-gap (5.2 s) and nothing more |
| 897b96bc | 18:30:56 | Sydney, pick to final in about 7 s: where "Try again" landed (section 2) |
| 4ba88286 | 18:31:15 | second Asahikawa open: heartbeat-gap 5.9 s; `clock.diagnosis` "load step network into the track model, 221 s ago" |

The id is gone from her browser too: the share id rides the reload in sessionStorage `tw.community.viewed`
(app/src/game/community.ts:173) and is removed as the next page starts (community.ts:92-93); the save bytes ride in
IndexedDB `pending-load` and `takePending` deletes them as the worker starts (workers/saveFile.ts:1621-1626, called at
workers/clock.worker.ts:280).

Bytes: `openSharedView` (community.ts:152-177) fetches `trainworld/community/<id>/<rev>/save` (community.ts:155) from
`BASE` (game/account.ts:116: `https://market.anita.garden/` when the page's account choice is live, which Community on
8800 needs; `http://127.0.0.1:8083/` for a local server). Server: shonei-server docs/trainworld-api.md:62,
trainworld_community.go:2429. The body is the save gzipped (game/sharedSave.ts:99 gunzips it; the raw starts with the
save magic).

To find the id (list rows carry `id`, `rev`, `title`, `name`, `city`, `lines`, `stations`, `at`: community.ts:38-48):

- by place: `https://market.anita.garden/trainworld/community/list?view=newest&city=kmk&seed=x` (`kmk` is the
  Asahikawa zone, game/zone-names.json:63; one share per person, 12 a page, `&offset=12` for the next)
- by words: `https://market.anita.garden/trainworld/community/list?view=random&seed=x&q=asahikawa` (every match, title
  or display name; Latin folding only, so a Japanese title needs `q=旭川`; docs/trainworld-api.md:680-689)
- then `https://market.anita.garden/trainworld/community/<id>/<rev>/save`

## 2. "Try again" goes back to the previous save

`LoadingScreen.tsx:53` calls `reloadIntoGame(undefined, true)` (workers/clockSaves.ts:234-249). It reloads into
`?slot=<st.active>` whenever the saves state names an active slot that is stored (clockSaves.ts:239-240).

For a Community view (and any `?load=` open) the worker sets `msg.slot = pending.from`, the slot the player came from
(clock.worker.ts:287-288), takes that slot as `activeSlot` (clock.worker.ts:303) and publishes the saves state
(clock.worker.ts:308) **before** loading the view. `viewing` is set only after the load finishes (workers/slots.ts:288,
inside `intoView`). A load that hangs therefore leaves the page saying "active = Sydney's slot, not viewing", and Try
again opens Sydney. A plain reload would not retry either: the pending bytes are already deleted (saveFile.ts:1626) and
`choiceFromUrl` stripped `?load=` from the address (ui/StartMenu.tsx:60-65), so it would land on the start menu.

General cause: Try again means "reload into the game in hand", and until a load finishes the page has no record of
the choice it was trying; the slot it reports is the one the load came from. Every pending open has this: a Community
view, a save file (`importGame`, `fileChoice`), a backup restore (`backupChoice`), and a new game (`load=new`,
`next=new`, which falls to the start menu). `?slot=` opens retry correctly.

Fix shape: one owner for "what this page opened": keep the pending load in storage until the worker reports `loaded`
or `openFailed` (read, not take), and let `reloadIntoGame` reload with the page's own choice (`?load=file...` with the
pending still there) while no game is in hand, the same test `canReloadIntoGame` already uses (clockSaves.ts:222:
`gameStamp === 0 || st.game !== gameStamp`).

Other callers of the same path: `playWithoutIntercity` (ui/DemandStopped.tsx:11-14), offered on the failure screen
(LoadingScreen.tsx:59) and the demand-stopped note (DemandStopped.tsx:27): the same wrong slot when an opened view runs
out of memory while loading. Settings' cores reload (ui/SettingsTab.tsx:499) is guarded by `canReloadIntoGame`, which
refuses while viewing or before the saves state matches the game, so it is safe.

## 3. ?beta=optin shows no opt-in row

When it shows: `PREVIEW_OPTIN` is true on localhost with `?beta=optin` and a non-beta page (game/trackBuild.ts:19-27);
`checkBetaActive` then returns true at once, with no beta.json and ignoring the dismissed flag (ui/updates.ts:589-592).
The row is drawn only on the start menu's foot, and not while the New game sheet is open
(ui/StartMenu.tsx:120-134, 427). `?beta=optin` alone does open the start menu (`choiceFromUrl` returns null,
StartMenu.tsx:49-81). The preview is in 0fd3d81e (commit 37e5638df, 12-03, is an ancestor). No reload or storage key is
needed.

Where it sits: `.start-bottom` is fixed to the bottom with items to the right (ui/style-main.css:233-237); the update
row has expired (v0.4.7.2 at 12-05, shown 2 days: updates.ts:63, 565, 572), so the beta row is right above the foot
line, roughly 38-70 px up from the bottom, 12 px in from the right, up to 400 px wide, its button and x at its right
end. The diagnostics panel is fixed at bottom 8 px, right 8 px, z-index 10000, up to 300 px wide, a status line over
two buttons (game/freezeTrace.ts:79), about 55-65 px tall. It almost certainly covers the row's right end, button and x
included (estimated from the CSS, not seen). Recording stays on across pages through localStorage `tw-freeze-trace`
(freezeTrace.ts:57-59).

To see it: `http://localhost:8800/trainworld/?beta=optin&diagnostics=0` (turns recording off, so no panel); turn it
back on later with `?diagnostics=1`.

Moving the panel to the bottom left: its place is the inline style at freezeTrace.ts:79 (`bottom:8px;right:8px`).
In the bottom left it would cover:

- start menu: the foot line (build number, About, Submit feedback, language, gear: StartMenu.tsx:171-183,
  style-main.css:237-240) and the gear's settings panel, which opens upward from the left (style-main.css:247)
- in game: `#tools` at the map's bottom left, 10 px in (style-main.css:408-410), which holds notices, Ask prompts and
  achievement toasts (ui/ToolNotes.tsx:246-249); the no-intercity note across the bottom (style-main.css:153); the
  phone tool bar (style-screens.css:331)
- today, bottom right, it covers the trouble button (style-screens.css:265) and the map attribution
