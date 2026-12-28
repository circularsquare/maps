# T-8060 plan: tutorial and trip hovers say buses, boats and rides

From T-8022's plan, "Not asked for", and notes/T-8022.md. The vehicle already reaches both places.

1. The tutorial's crowding hover ("More trains would run mostly empty") takes the line's vehicle, as the line panel's texts do.
2. A trip's other routes: `ridesVehicle` in `trip.ts` falls back to "train" when no leg waits for room; it says "ride" then.

Strings follow the existing pattern for vehicles in docs/localization.md, in all languages; list each, old and new, for review. Read
docs/text-style.md first. Checks: typecheck, i18n --no-scan, gates, one picture of each hover on the typical save.

## Production files

- `trainworld/app/src/game/trip.ts#ridesVehicle`
- `trainworld/app/src/i18n/messages/en.json`
