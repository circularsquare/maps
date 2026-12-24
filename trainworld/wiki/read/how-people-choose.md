# How people choose

Every trip can go on foot, by car, or on your network. Each way gets a cost in [perceived minutes](perceived-minutes.md). Cheaper wins more of the trips, smoothly, with no cliff edge.

**Walking goes first.** A walk's share depends on how many minutes it saves against the car and your network, with no head start. A walk ten minutes cheaper than the other ways takes about 73% of the trips. Walks over 10 km aren't on the menu.

**Some people won't walk far.** 10% of people never walk the whole way once it's over 800 m. They pick between your network and the car, and they'll take a train or bus even when walking would be quicker.

**Then train against car.** What's left is split by how many times cheaper one is than the other, so ten minutes matter a lot on a short trip and hardly at all on a long one. The train's share is one over one plus the cube of its cost over the car's, so equal costs split the trips in half and the share drops fast on either side. If the train costs twice as much as driving, only a small slice of people take it.

Past 3 times as dear, the train fades away, and from 4 times nobody takes it, so a pointless detour line gets nobody. The car fades the same way when it's the dear one.

**Nobody has a soft spot for trains.** Rail and the car are compared on time and money alone.

**Trains never lose to walking.** A train that takes longer than walking there isn't offered at all, counting real minutes on both sides. The people who won't walk far are the exception.

**Islands.** Where no road reaches, the car and the walk are off the table. Your ferry or train takes the trips, unless it costs far more than a drive over a bridge that isn't there. People on such an island can only use stations on it.

## A walk against a drive

Take a trip of one km in the slowest, densest streets, with free parking and no train. The walk is 13 minutes, and counts 19.5. The drive is only 4.7 minutes on the road, which count 6.3. Then come 7 for finding a space and 6.8 for the cost of owning the car, so the drive counts 20.1. About 52% of the people willing to walk do. At half a km it's 67%, at two km 23%, and at three km 8%.

## A fare against a car

Take a trip of ten km in the US. A new game's fare is US$4.50, which counts about 20 minutes. The car's money for ten km of road is US$3.47, which counts 10, plus 7 to find a space. Then each side adds its time on the way, and the car adds paid [parking](parking.md) where jobs are dense.

Parts of the cost live in [walking to stations](walking-to-stations.md), [waiting and changing](waiting-and-changing.md), [full trains](full-trains.md), [driving](driving.md) and [parking](parking.md).

Exact rule: `docs/demand-mode.md` "Cost and the rail-against-car curve" "Walking and land parts". This page is commutes and everyday trips. Between cities the plane joins in and walking is out: `docs/regional.md` "Mode choice".
In the code: **main** `sim/src/demand/kernel.rs` `car_choice`, which calls `ratio_share` for the train against car split; also `walk_trip_cost`, `bound_share` `sim/src/demand/kernel/mode.rs` `mode_choice_part`
