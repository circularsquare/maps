"""Turkey's inputs for any planned row, through tier0's hooks.

- **Population**: the 2022 address register by ilçe, with Syrians under temporary protection, from
  `admin_totals` config TR (`tools/country/turkey_census.py`).
- **Airports**: DHMI's year-end passenger totals in `airport_passengers.csv`
  (`tools/country/turkey_airports.py`), read by `enrich_airports` the same way as CAAC's bulletin.

Jobs stay the tier 0 proxy. TÜİK's portals have no table API, and Eurostat's NUTS employment
tables have no Turkey rows.
"""
def plan_hooks(row):
    """Population by ilçe for any planned Turkish row."""
    import admin_totals
    return {"admin_totals": admin_totals.hook("TR")}
