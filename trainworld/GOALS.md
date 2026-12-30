# Goals

## Track

1. A placed track stays exactly where it is unless you edit that track or its own station.
2. Laying or deleting a track only affects that track.
3. Train routes use only the track you can see, and turn back only where that track lets them.
4. A track you draw is refused only in these cases:
   - it overlaps another track that is between 0 and 1 track level apart
   - it runs directly over an identical track
   - it intersects with a platform
   - it would put more than 16 tracks side by side
   - it would branch off a ramp
   - it starts and ends at the same place
   - it goes more than 30 levels up or down, within 5 degrees of a pole, or across 180 degrees
   - passing tracks have no room to join the line, because a branch or another station is too close
   - it would connect kinds of track that don't connect: train, high-speed and tram track connect to each other, and any other kind only to its own
   - a cable car's cable would cross other track on the same level
   - a cable would branch, or join two cables that each have a line
   - curve too tight, slope too steep, ground track over water, not enough money
   - a viaduct or cut and cover over more than 30 km of open water
5. Drawing or extending track starts and ends on the track you actually clicked.
6. Anything you pick (a platform, a track, a station's size and side, a waypoint) stays as you picked it through later edits.
7. Every crossover mark is a real crossover you can select and delete.
8. The track rules list at most 120 rules, because the game handles more cases the same way. A rule merged into another, shortened, made vaguer or moved out of the page still counts, and an "except" or "unless" counts as its own rule. The rules still describe the whole track system completely after every change.
9. A station you place is refused only in these cases:
   - its platform runs into another station, a junction or the end of the track
   - its platforms need the tracks pushed apart, and another track or platform is in the way
   - it sits where more than two tracks meet, or where tram track meets rail
   - there is already a station there
   - the track there has a move that isn't constructed or discarded yet
   - the track is the wrong kind for it: train stations go on train and high-speed track, tram stops on tram track, bus stations on busways
   - an island platform on single track, or a platform where every track already has one
   - platform on a slope or across another track, track curves too tightly, platform shorter or longer than its kind allows, ground station over water, not enough money

## Lines and trains on the map

1. In Line view, a built line keeps one width along its way, unless other lines run beside it or you're close enough to see its two tracks.
2. A line's drawn path has no gaps at joins, on any save.
3. A line is drawn away from its track only to sit beside lines it would otherwise overlap. They are drawn as one bundle, in one steady order, until it can't cover all their tracks.
4. Trains are always drawn on the track they run on.

## Performance

2. Opening a save and calculating trips are each within 20% of 0.4.7, on players' big saves as well as the test saves. Converting an old save doesn't count.
3. The city you're looking at loads without waiting for the rest of the save.

## Saves

1. Every line that ran in a 0.4 save still runs after converting, or the game tells the player what to change.

## Demand and world data

1. Every country has a low-fidelity build.
2. A city's hover on the world map shows its inter-city trips.
3. Beaches and other attractions count as places people travel to.
5. An airport gets the trips of the city it serves, even across a city boundary.
6. Commutes and everyday trips across a border match real counts where they exist, in both directions.
