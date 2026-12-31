# T-8504: every banner over the map can be closed

Orchestrator, 2026-12-30, read in the code on master. Anita, 12-30, on the banner "Chicago - Metra isn't saved." with its Save button: "oh also these banners sometimes iw anna just dismiss. all these banners should have a x to dismiss."

## Rule

**Every banner has the same x at its right end. It hides that banner until the banner has something else to say, or another game is opened.**

- All of them are `SaveNotice` in `ui/TopBar.tsx`: a network viewed from Community that isn't saved (with and without trips), a save without its trips, a save opened on lighter settings (the only one with an x today), and autosave off or failed (`state.reason`).
- One return, one x: work out which banner is due (text, buttons) and draw it in one place. `closed` holds what was closed (the banner's text and the game's `gameStamp`), in place of the boolean, so a new reason or another game shows its banner again and closing one doesn't hide another. A reload shows it again.
- **The text `isn't saved` with a new name, or autosave failing for a new reason, is something else to say.** The same reason coming again after autosave had worked in between also shows again: clear `closed` when no banner is due.
- "Calculate trips" is in the banner of a game opened without trips. Look whether it can be done elsewhere. If not, closing is still allowed: opening the game again brings it back. Say which in the report.
- Then look over the other notes that stay on the map until something happens (`BasemapNote`, `RetryNote`, `InstallBanner`, `WindowNotice`, `ToolNotes`): each that stays until the player acts gets the same x if it lacks one. Not the ones that go by themselves (progress, a tool's own instructions while it is on). List them in the report with yes or no.
- No question on closing, no new string (`modal.close` is there). Touch: the x is as big as the other icon buttons.

## Done

Typecheck, gates, one game run: a community network opened, its banner closed, still gone after an edit, back when another community network opens. One picture of the banner with its x. Changelog: one item, "banners can be closed". `docs/ui-panels.md` or wherever the banner is described: one sentence.

## Production files

- `trainworld/app/src/ui/TopBar.tsx#SaveNotice`
- `trainworld/app/src/ui/style-main.css`
- `trainworld/changelog/next.json`
