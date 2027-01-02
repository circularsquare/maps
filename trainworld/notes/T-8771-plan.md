# T-8771: the greyed Tram button's hover names no wrong list

Written 2027-01-02 by the orchestrator from the reading done by T-8607's builder.

## The fault
Since T-8607 some tracks of a bundle can also become rubber-tired, monorail or maglev. With part of the tracks picked, the greyed
Tram button still says "You can set some of the tracks to regular or high speed." The buttons that aren't greyed already tell a
player what can be picked, so the line goes instead of growing.

## Rule
A greyed type button says only what makes it work: pick all the tracks.

## Change
- Blueprint.tsx, `typeOptions`: a greyed type's hover is its name and `blueprint.wholeTypeTip`. `someTracksCan` goes, and `perTrack`'s
  import with it if nothing else uses it.
- The key `blueprint.someTracksTip` leaves en.json, context.json and every language's messages and sources file.
- ui-building.md, the paragraph on partly picked pieces (about line 1069): say which type buttons act on the picked tracks and which are
  greyed, as `typeFits` decides it now.

## What the player will see
Tram, greyed, before: "Tram / Select all tracks to change to this type. / You can set some of the tracks to regular or high speed."
After: "Tram / Select all tracks to change to this type." No new words. Changelog: none.

## Left out, on purpose
T-8607's second review, finding 1: a platform on planned track is never charged when its station is constructed alone and the track is
then taken out as another type and constructed. It takes six clicks in one exact order, nobody has reported it, and it saves a
player about $40M once. The repair touches how platforms are stored and would charge some saves a station's base price twice. Look
again if a player reports it.

## Checks
Typecheck, `node trainworld/checks/i18n.mjs` (no fault for this key), gates, one screenshot of the hover over Tram with two of four tracks picked.
Derived state: none. Edit time: none. Track rules: none.

## Production files
trainworld/app/src/ui/Blueprint.tsx#typeOptions
trainworld/app/src/i18n/context.json
trainworld/app/src/i18n/messages/ar.json
trainworld/app/src/i18n/messages/ca.json
trainworld/app/src/i18n/messages/de.json
trainworld/app/src/i18n/messages/en.json
trainworld/app/src/i18n/messages/es.json
trainworld/app/src/i18n/messages/fr.json
trainworld/app/src/i18n/messages/id.json
trainworld/app/src/i18n/messages/it.json
trainworld/app/src/i18n/messages/ja.json
trainworld/app/src/i18n/messages/ko.json
trainworld/app/src/i18n/messages/pl.json
trainworld/app/src/i18n/messages/pt.json
trainworld/app/src/i18n/messages/ru.json
trainworld/app/src/i18n/messages/tr.json
trainworld/app/src/i18n/messages/zh-Hans.json
trainworld/app/src/i18n/messages/zh-TW.json
trainworld/app/src/i18n/sources/ar.json
trainworld/app/src/i18n/sources/ca.json
trainworld/app/src/i18n/sources/de.json
trainworld/app/src/i18n/sources/es.json
trainworld/app/src/i18n/sources/fr.json
trainworld/app/src/i18n/sources/id.json
trainworld/app/src/i18n/sources/it.json
trainworld/app/src/i18n/sources/ja.json
trainworld/app/src/i18n/sources/ko.json
trainworld/app/src/i18n/sources/pl.json
trainworld/app/src/i18n/sources/pt.json
trainworld/app/src/i18n/sources/ru.json
trainworld/app/src/i18n/sources/tr.json
trainworld/app/src/i18n/sources/zh-Hans.json
trainworld/app/src/i18n/sources/zh-TW.json
trainworld/docs/ui-building.md

## Estimate
About 15 minutes [guess]. Gemini Neon; no review beyond the orchestrator reading the diff.
