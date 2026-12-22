# T-7444: calls made while it was built (it had no plan)

- A train is held when its neighbour on its own line isn't one of the day's trains at these stops: a pause, the night or midnight. A pause is a period of the timetable with no trains, never a long gap.
- `GAP_CAP_S` goes entirely: the score is the plain squared gap, and the no-op reason counts a stop as shared when another line leaves there that day.
- After the review (finding 1, all-day lines at midnight): `Tr::edge` is set in `build_row` where neighbours are linked, not in `at_edge`; `at_edge` no longer looks for the first and last train at each stop. Two new tests; `the_games_shifts_stop_at_midnight` shares a setup helper.
