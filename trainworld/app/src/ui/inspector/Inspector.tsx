// The inspector shows whatever is selected, and is blank when nothing is (SPEC 8).

import { Component, type ComponentChildren } from "preact";
import { notePageError } from "../../game/diagnostics";
import { selection } from "../../game/ui";
import { t } from "../../i18n";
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
import { PickedTracksInspector, TrackInspector } from "./TrackInspector";
import { TrainInspector } from "./TrainInspector";

export function Inspector() {
  const s = selection.value;
  let body = null;
  if (!s) body = <PickedTracksInspector />; // nothing selected: the area stays, empty but for a pick of several pieces
  else if (s.kind === "line") body = <LineInspector key={s.line} id={s.line} />;
  else if (s.kind === "group") body = <GroupInspector key={s.group} group={s.group} />;
  else if (s.kind === "busStop") body = <BusStopInspector stop={s.stop} at={s.at} />;
  else if (s.kind === "station") body = <StationInspector key={s.station} id={s.station} />;
  else if (s.kind === "building") body = <BuildingInspector key={s.id} id={s.id} />;
  else if (s.kind === "train") body = <TrainInspector line={s.line} profile={s.profile} dep={s.dep} />;
  else if (s.kind === "track") body = <TrackInspector edge={s.edge} />;
  else if (s.kind === "junction") body = <JunctionInspector key={s.node} node={s.node} />;
  else if (s.kind === "commuters") body = <CommutersInspector />;
  else if (s.kind === "city") body = <CityInspector key={s.city} id={s.city} />;
  else if (s.kind === "world") body = <AllCitiesView />;
  else if (s.kind === "country") body = <CountryView key={s.country} cc={s.country} />;
  else if (s.kind === "achievements") body = <AchievementsView />;
  else body = <TripInspector />;
  return <section id="inspector"><PanelGuard sel={s}>{body}</PanelGuard></section>;
}

interface GuardState { failed: boolean; sel: unknown }
/** A panel that throws shows a message until the selection changes (back to the same one included) or Try again;
 * nothing else on the page is lost. A caught error reaches no window handler, so it is logged and noted for a
 * feedback report here. */
class PanelGuard extends Component<{ sel: unknown; children: ComponentChildren }, GuardState> {
  state: GuardState = { failed: false, sel: this.props.sel };
  static getDerivedStateFromProps(props: { sel: unknown }, state: GuardState): Partial<GuardState> | null {
    return props.sel === state.sel ? null : { failed: false, sel: props.sel };
  }
  componentDidCatch(err: unknown) {
    console.error(err);
    notePageError(err);
    this.setState({ failed: true });
  }
  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <p class="muted">
        {t("inspector.panelError")}{" "}
        <button class="btn" onClick={() => this.setState({ failed: false })}>{t("loadingScreen.tryAgain")}</button>
      </p>
    );
  }
}
