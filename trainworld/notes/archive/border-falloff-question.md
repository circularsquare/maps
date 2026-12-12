# Should demand fall off at city borders? (for Anita, 2026-12-07)

Short answer: at the lines between two cities of one country (the ones we draw), the step can go, and any falloff left
should be a smooth distance one, as you wanted. That is feasible there and was never tried. At US state lines and
country borders a distance rule was tested or cannot work, and I would keep the step. "(est.)" marks my estimates.

## 1. What exists today, and why

Three kinds of line cut trips. At the first two only commutes are cut; errands, visits, school and long trips are not.
- **A US state line**, the first one, 10-12. Your memory is right that it was the Northeast: you said "people should
  not be commuting from downtown philly to camden", and the game sent 2-4 times the counted commuters across the New
  Jersey lines around Philadelphia and Manhattan, overfilling NJ Transit. Commutes across a state line now count 0.23
  (Washington 0.45). New York's share of commutes crossing one: 8.5% counted, 8.3% in the game, 23.9% without the
  cut. Long trips never had a cut inside a country; New York-Philadelphia's are still about 3 times high.
- **A line between two cities of one country.** Commutes count half (0.5). The number is Japan's: with no cut the
  game sent 1.9 times the census's commuters between Japan's metro areas. Every other country borrowed it. A list of
  353 pairs already lifts it where one built-up city spans the line (Guangzhou-Foshan has no cut today), and a fade
  near the line was built on 12-06 and is still switched off.
- **A country border.** Commutes and errands count 0.05 unless the pair has its own value (Mexico-US 0.08, closed
  borders 0); long trips 0.5 inside Europe's open-border area, 0.26 or less elsewhere. Set from counts of crossings.

Why agents pushed back on distance-only, as recorded (you doubted the state line then too). (a) In the US the same
distance gave different answers by the line: with no cut, Brooklyn to Manhattan (one state, across a river) came out
at 0.85 of its count, Hudson County to Manhattan at 1.7 times, and Rockland to Bergen (a land line, no river) at 1.9
times. Every distance curve tried left New York's cross-state share at 22-24% against 8.5%, and road distance over the
bridges closed a tenth of the gap. (b) Between countries, one number per pair can be set straight from a count.
(c) Japan's number was fitted as a line number because that was quick; no distance version was tried there.

## 2. What turning each off would do

- **City lines.** Commuters across them go up about 1.7-1.8 times (Japan's trial solves 868,000 to 1.53M;
  Guangzhou-Foshan 0.78M to 1.33M), and as many stop commuting inside their own city. Share of commuters with a job in
  another city zone today, from the shipped files: Japan 2.5%, France 6%, Italy 8%, Britain and Germany 10%,
  Netherlands 11%. After (est.): Japan about 4%, Germany about 17%. Gains: lines between neighbouring cities
  (Dortmund-Dusseldorf, Rotterdam-Amsterdam, Tokyo-Gunma). Losses: thin, mostly at each city's edges. What would
  look wrong: Japan's commuters between metro areas at about double the census. Europe and China were never checked;
  their zones are much smaller, so I expect no cut to fit better (a guess). Cost: one number, and the list and the
  fade can be deleted. The commute step reruns for every country with more than one city: about 5 hours of the
  machine for Europe, 75 minutes for Japan, 2.4 hours for China, two days for the world. No save or game code
  changes, and your New York save does not move. About 1-2 hours of one agent (est.).
- **US state lines.** New York would send nearly 3 times today's commuters across state lines, PATH's commuters would
  go from about 125,000 to 209,000 (October build), and your New York save would move a lot, away from the counts.
- **Country borders.** Up to 20 times the commuters (Hong Kong-Shenzhen now matches its count of about 600,000
  crossings a day), London-Paris long trips about double, closed borders open. This part would wreck things.

## 3. A smooth distance falloff in place of the step

- **City lines: yes, and the evidence leans your way.** The 12-06 plan found the half cut gets Japan's total right
  and its shape wrong: too few commuters right at the line, too many between far ends. A cut that grows with distance
  does the opposite, and it passes your test: moving a line moves no commuter. It meets the pushback like this: each
  country already has its own commute distance curve (fitted where a census exists, borrowed elsewhere), so the far
  end of that curve can be tuned per country on the same census, one number as now. Untested. It also changes long
  commutes inside a city a little, so Tokyo's own figures would move slightly (est.).
- **US state lines: no.** A rule that sees only distance cannot cut New Jersey to Manhattan without cutting Brooklyn
  to Manhattan the same. Dropping the step there means accepting the numbers in section 2.
- **Country borders: no.** San Diego and Tijuana are 25 km apart with a 12-fold cut. A closed border is not a distance.

## 4. The fitting you want first, and my recommendation

The fitting has three parts. Fitting a city-line number per country (Germany, France, Britain, Netherlands, Italy,
Japan) becomes a measurement: the same trial solves, which write nothing, run each country with no cut, and with no
cut plus a steeper far end, against its census (the second needs a trial switch in the solver, 1-2 hours of one
agent, est.). Fitting the near-line fade is dropped. Fitting country-border values inside Europe, and the counted
workers into Luxembourg, Switzerland and Macau, are unchanged. Europe is then re-solved once, after you decide.
I recommend: drop the step at city lines everywhere; where a census shows too many commuters between cities, steepen
that country's distance curve. Keep the state-line and country-border steps. Questions only you can answer:
1. Scope: only lines between cities of one country (my reading)? State lines can go only at the cost in section 2.
2. If no distance curve brings Japan near its census, accept about double between metro areas, or keep Japan's
   number as a local exception, as the US keeps its state-line number?
3. Is "within about 1.5 times the census" the right bar for calling a country fine with no cut?
4. OK to delete the near-line fade you approved on 12-06 (never switched on) and the continuous-city list?

Sources: notes/ T-463, T-171, T-809, T-4053, T-5549-state; notes/archive T-159, T-162, T-185, T-1163; data/work reports.
