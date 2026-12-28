# T-8067 plan: the Lines gear's Show icons take the mode colors

Anita 12-27: "these icons should be colored with the normal mode colors."

`LinesGear.tsx`: each Show icon takes its color from `MODE_ICON_COLOURS`, the way `ModeIcons` does on the track bar (its dark mode brightening
included). No second table. A mode that is off must still read as off at a glance: keep today's off look and dim the icon if it isn't enough.
Nothing else in the gear changes.

**Check:** typecheck, gates, one picture each in light and dark with some modes on and some off, in artifacts/trainworld/review/. No new strings;
no changelog item.

## Production files

- `trainworld/app/src/ui/LinesGear.tsx`
