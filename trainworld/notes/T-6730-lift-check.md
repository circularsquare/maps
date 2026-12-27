# T-6730: pairs that end far over their real figure (12-27)

Read from the final fit (`t7600/rows/work/f6/fit_final.npz`); scripts `t6730-plan/r18/over80.py` and `opts81.py`. Trips both ways on the average day,
last factor in. **Verdict: the rule does what it was meant to do. No change.**

## Why India - Bangladesh ends at 5.5 times real

- Real 16,222, with no border 2.18M: the border lets 0.7% through. The lift is 2.7% of the way for India's people and 2.5% for Bangladesh's.
  2.6% of 2.16M is 56,800, which is most of the result.
- The no border figure is nearly all nearby trips. The lift counts those whole, while the game makes 30% of them (section "The rule" in `T-6730-plan.md`, on purpose:
  the 0.3 is part of what a border does). So the lift comes to about 10% of the trips the game would make at a border number of 1.
- As behavior it is small: about 0.05 trips a year to India per person in Bangladesh. It falls 22% from today (115,015 to 89,969).

## Which pairs

A pair ends over 3 times real when its border lets less than share / (1.5 + share) through: under 1.8% for India, 4.8% at US income.
32 pairs over 1,000 a day, 254,000 trips together, 1.8% of the world's. All 32 are in `r18/over80.txt`.

| Kind | Pairs (final a day, times real) |
|---|---|
| India or China on one side, 15 pairs | India - Bangladesh 90,051 (5.6), China - India 37,855 (6.0), Russia - India 7,249 (4.0), China - Kazakhstan 5,726 (4.1), China - Bangladesh 5,723 (9.0) |
| Qatar and its neighbors, 3 pairs | Saudi Arabia 11,776 (11.9), Bahrain 5,351 (12.6), UAE 3,682 (6.0) |
| Hard borders | Turkey - Syria 12,153 (4.6), Jordan - Israel 11,147 (13.9), Iraq - Kuwait 4,978 (12.3), Iran with four neighbors 2,678 to 4,458 (3.5 to 5.9), Dominican Republic - Haiti 2,184 (6.5) |
| Others | Mexico - Guatemala 7,301 (5.1), Algeria - Spain 6,259 (5.3) |

Qatar's real figures are too low to judge by. Saudi Arabia's is GTMD for 2019, when these neighbors had closed their borders to Qatar (2017 to January 2021). Bahrain's and the UAE's are from flights; I did not check their year.
Closed borders have a real figure of 0 and get the lift alone, as she chose: India - Pakistan is the biggest, about 32,000.

## What she has said about it

- 12-23: "it is not necessarily bad thata our rule produces numbers tthat are high multiples of real. i think the issue is if we produce numbers that are
  high multiples of real + 5% no border". By that measure these pairs are right on.
- 12-23: India to China at about 80,000 a day "is fine in principle yeah". It is now 37,855 both ways.
- India to Bangladesh at 37,000 a day one way against 3,800 was told to her as a known miss (`T-6730-plan.md`, "What it gives").

## Changes sized, none proposed

Counted as 1.2 x (real + lift), which gives India - Bangladesh 87,682, not the game's 89,969.

| Lift | World | Over 3x | India - Bangladesh | China - India | Germany - Netherlands | US - Canada | China - Japan |
|---|---|---|---|---|---|---|---|
| as built | 13.77M | 32 | 87,682 | 37,855 | 214,654 | 372,396 | 107,835 |
| income^1 for ^0.5, constant 0.102 (same world total) | 13.77M | 29 | 51,803 | 27,318 | 231,236 | 395,674 | 107,983 |
| nearby at 30% in the lift too | 12.63M | 21 | 36,886 | 36,892 | 163,891 | 312,497 | 107,830 |
| the same, world total held | 13.77M | 86 | 63,569 | 81,779 | 181,383 | 350,842 | 146,662 |
| at most the real figure again | 13.39M | 0 | 38,932 | 15,174 | 214,654 | 372,396 | 106,170 |

- **The smallest change, if she ever wants these lower, is the first**: two constants in `border_fit.py`. It goes against her "mild shift" with income (12-23).
- The second takes 24% off Germany - Netherlands and 16% off US - Canada, borders she already found low.
- The last takes closed borders to 0 and ties the lift to real; her call was "nothing hard tied to real" (12-23).
