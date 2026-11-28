// The inspector shows whatever is selected, and is blank when nothing is (SPEC 8).

import { selection } from "../../game/ui";
import { AchievementsView } from "./AchievementsView";
import { CountryView } from "./CountryView";
import { AllCitiesView } from "./AllCitiesView";
import { CityInspector } from "./CityInspector";
import { CommutersInspector } from "./CommutersInspector";
import { LineInspector } from "./LineInspector";
import { GroupInspector } from "./GroupInspector";
import { BusStopInspector } from "./BusStopInspector";
import { TripInspector } from "./TripInspector";
import { JunctionInspector } from "./JunctionInspector";
import { BuildingInspector, StationInspector } from "./StationInspector";
import { TrackInspector } from "./TrackInspector";
import { TrainInspector } from "./TrainInspector";
import { effect } from "@preact/signals";
import { world } from "../../game/world";

// T-3333: a hidden twin's line picked (its train's chip, its track) is shown as the line it runs for
effect(() => {
  const s = selection.value, p = s?.kind === "line" ? world.value?.twins.get(s.line) : undefined;
  if (p) selection.value = { kind: "line", line: p };
});

export function Inspector() {
  const s = selection.value;
  let body = null;
  if (!s) body = null; // nothing selected: the area stays, empty
  else if (s.kind === "line") body = <LineInspector key={s.line} id={s.line} />;
  else if (s.kind === "group") body = <GroupInspector key={s.group} group={s.group} />;
  else if (s.kind === "busStop") body = <BusStopInspector stop={s.stop} at={s.at} />;
  else if (s.kind === "station") body = <StationInspector id={s.station} />;
  else if (s.kind === "building") body = <BuildingInspector key={s.id} id={s.id} />;
  else if (s.kind === "train") body = <TrainInspector line={s.line} profile={s.profile} dep={s.dep} />;
  else if (s.kind === "track") body = <TrackInspector edge={s.edge} />;
  else if (s.kind === "junction") body = <JunctionInspector node={s.node} />;
  else if (s.kind === "commuters") body = <CommutersInspector />;
  else if (s.kind === "city") body = <CityInspector key={s.city} id={s.city} />;
  else if (s.kind === "world") body = <AllCitiesView />;
  else if (s.kind === "country") body = <CountryView key={s.country} cc={s.country} />;
  else if (s.kind === "achievements") body = <AchievementsView />;
  else body = <TripInspector />;
  return <section id="inspector">{body}</section>;
}
