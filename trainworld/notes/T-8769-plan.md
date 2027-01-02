# T-8769 plan: taking turns, landing 4

Landing 4 of `T-5138-A5-plan.md`, which holds the rule (section 1), every way to lose work (2), stop sharing (4), the readers (6) and the proof (7).
Checked there with all four landings (`T-5138-A5-check.md`). On top of landing 3, on master as 2a2fcd023 (T-8720): read `T-8720.md` first, its "Left for
landing 4" is part of this task.

**Does**: all other slots and endings. The start menu and `settle`; leaving and closing; `gone`; stop sharing; sign-out; deleted account; second tab; rename
(the owner, with the turn only); delete. Each ends by the same pure function in `turn.ts`: no second rule beside it.
**Proof**: section 7's scenes for landings 3 and 4 that landing 3 left, with two browser profiles, and the second review by another model that looks for an order
of events that loses an edit. Sharing stays switched off: a player sees nothing. No changelog item.
**If landing 3 already does a part**, say so and leave it; if the plan and landing 3's code disagree, the code's rule stands unless it loses an edit.

VERDICT: simplest
## Production files
- `trainworld/app/src/workers/cloud.ts#*`
- `trainworld/app/src/workers/slots.ts#*`
- `trainworld/app/src/game/accountGames.ts#*`
- `trainworld/app/src/game/account.ts#*`
- `trainworld/app/src/game/turnCheck.ts#*`
- `trainworld/app/src/ui/SavesPanel.tsx#*`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/docs/architecture.md`
