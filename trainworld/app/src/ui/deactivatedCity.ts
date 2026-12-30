import { cityById, type CityId } from "../game/cities";
import { t } from "../i18n";
import { tPlace } from "../i18n/places";

export function deactivatedCity(id: CityId) {
  return {
    text: t("cities.deactivatedHere", { city: tPlace(id, cityById(id).name) }),
    tip: t("cities.deactivatedHereTip"),
  };
}
