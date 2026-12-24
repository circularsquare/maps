# Parking

Parking is what makes people give up the car in a dense city. Every drive pays for it, in [[perceived-minutes]].

**Finding a space** takes {{sim/src/demand/kernel.rs:Params.park_min|0}} minutes on every trip, everywhere.

**Paying for it** only happens where jobs are packed in. Above {{sim/src/demand/kernel.rs:Params.park_paid_d0|0}} jobs a square km, the price climbs with density, up to {{sim/src/demand/kernel.rs:Params.park_paid_cap_min|0}} perceived minutes in the densest centres. The climb follows the logarithm of density, so doubling the jobs adds the same each time and the first rise is the steepest. Some drivers park free anyway, fewer the denser it gets.

**Congestion charges** (Manhattan, London) are added on top for drivers arriving there.

**Parking at home** counts too. Where people live densely the car costs something to keep there, {{sim/src/demand/kernel.rs:Params.home_park_f*100|0}}% of what parking costs at work by the same rule, counted on people living there. That is {{sim/src/demand/kernel.rs:Params.home_park_f*Params.park_paid_min*ln(10000/Params.park_paid_d0)|0}} minutes at ten thousand people a square km and {{sim/src/demand/kernel.rs:Params.home_park_f*Params.park_paid_min*ln(40000/Params.park_paid_d0)|0}} at forty thousand. This is why dense neighbourhoods take the train more.

**Poorer countries** pay less of both. Below ${{sim/src/demand/kernel.rs:PARK_INCOME_KNEE_USD|0}} a head the prices shrink with income: a country at a quarter of that pays {{sim/src/demand/kernel.rs:(1/4)**PARK_INCOME_E*100|0}}%. Above that they're full price.

If you drive to a station instead, see [[walking-to-stations]].

Exact rule: `docs/demand-mode.md` "Weights, ferry fans, driving and parking". Parking where you arrive applies to commutes, everyday trips and trips between cities. Parking at home applies to commutes and everyday trips only.
In the code: **main** `sim/src/demand/kernel.rs` `park_parts`, also `home_park_at`, `park_income_of`, `ride_station_end`
