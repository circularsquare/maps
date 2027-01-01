// docs/track-and-service.md "Scheduling"
import { LANGS, formatDuration } from "../../i18n/intl";
import { boardOf, meets, type Course } from "./mareyMeet";
import { endStand, parseStopTime } from "./stopTime";

// docs/track-and-service.md "Scheduling"
function stopTimeRefreshesMeeting() {
  const course = (way: number, stand: number): Course => ({
    uses: [
      { stretch: way, way, a: 0, b: 2600, from: 0, to: 155 },
      { stretch: 1 - way, way, a: 2800, b: 5400, from: 155 + stand, to: 310 + stand },
    ],
    visits: [{ station: 2, node: 12, s: 2700, from: 155, to: 155 + stand, tracks: [way, way] }],
    posAt: () => 2700,
  });
  const board = boardOf([{ key: "back", dep: 0, c: course(1, 30) }]);
  const first = (stand: number) => meets(course(0, stand), board, "out", -3600, 3600)[0].from;
  if (first(30) !== -25 || first(240) !== -235) throw Error("stop time refreshes meeting");
}

// docs/track-and-service.md "Scheduling"
function stopTimeParsing() {
  const parse = (text: string) => parseStopTime(text, 30, 3600);
  for (const lang of LANGS) {
    for (const seconds of [30, 270, 300, 3600]) {
      const value = formatDuration(lang, seconds);
      if (parse(value) !== seconds) throw Error(lang + " " + value);
    }
  }
  for (const value of ["5m", "5:00", "300"]) {
    if (parse(value) !== 300) throw Error(value);
  }
  if (parse("1h 1s") !== "long" || parse("bad") !== "invalid") throw Error("stop time errors");
  if (parse("29s") !== "short" || parse("4m") !== 240 || parse("1:30") !== 90) throw Error("stop time limits");
}

// docs/ui-windows.md "Departures, timetable and chart"
function endStandIsWhatIsLeft() {
  const arrive = (p: number) => (p === 0 ? 600 : 660);
  const at = (...trips: [number, number, number][]) => String(endStand(trips.map(([p, dep, next]) => ({ p, dep, next })), arrive));
  if (at([0, 0, 720], [0, 300, 1020]) !== "120,120") throw Error("equal stands");
  if (at([0, 0, 720], [1, 300, 1260], [0, 600, NaN]) !== "120,300") throw Error("stands that differ");
  if (at([0, 600, NaN]) !== "null") throw Error("no next departure");
}

stopTimeRefreshesMeeting();
stopTimeParsing();
endStandIsWhatIsLeft();
