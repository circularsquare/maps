// T-2395: the all cities view, opened from the Cities tab's first row: that row's sums laid out as a
// city view's figures (CityDetails.tsx), with its home and go-to buttons. Totals only (Anita).

import { t as tr } from "../../i18n";
import { builtCities } from "../../game/worldTotals";
import { world } from "../../game/world";
import { WORLD_HOME } from "../../workers/saveFile";
import { allCitiesName, allCitiesTotals } from "../Cities";
import { locateAllCities } from "../locate";
import { Icon } from "../widgets";
import { PlacesFigures } from "./CityDetails";
import { HomeButton } from "./HomeButton";

export function AllCitiesView() {
  const w = world.value;
  if (!w) return null;
  return (
    <>
      <div class="title">
        <span class="name">{allCitiesName()}</span>
        <HomeButton place={WORLD_HOME} />
        <button class="btn icon" data-tip={tr("allCitiesView.goTo")} aria-label={tr("allCitiesView.goTo")} onClick={locateAllCities}>
          <Icon.locate />
        </button>
      </div>
      <PlacesFigures ids={new Set(builtCities().keys())} totals={allCitiesTotals()} name={tr("allCitiesView.allCities")} />
    </>
  );
}
