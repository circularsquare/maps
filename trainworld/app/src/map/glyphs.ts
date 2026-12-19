// Outline paths (16 x 16 viewBox) shared by the panels' icons and the glyphs drawn on the map.

import type { AttractionKind } from "../game/attractions";

/** A plane seen from above, nose to the right. */
export const PLANE_PATH = "M14.2 8c0-.6-.6-1-1.4-1H9.7L6.6 2.3H5.2L6.8 7H3.7L2.5 5.5h-1l.8 2.5-.8 2.5h1l1.2-1.5h3.1L5.2 13.7h1.4L9.7 9h3.1c.8 0 1.4-.4 1.4-1z";

/** Map mark silhouettes for each attraction kind (16 x 16 viewBox, nonzero winding for cutouts). */
export const ATTRACTION_GLYPHS: Record<AttractionKind, string> = {
  mosque: "M2.6 1 3.7 3.6V15H1.5V3.6ZM10.7 1.2a1.7 1.7 0 1 0 0 3.1 1.2 1.2 0 1 1 0-3.1ZM10 4.5C7 5.7 5.4 7.4 5.4 9.5H5V15h3.3v-2.8a1.7 1.7 0 0 1 3.4 0V15H15V9.5h-.4c0-2.1-1.6-3.8-4.6-5Z",
  church: "M7.1 1h1.8v1.2h1.7v1.6H8.9v1.3L14.2 9H13v6H9.8v-3.2a1.8 1.8 0 0 0-3.6 0V15H3V9H1.8L7.1 5.1V3.8H5.4V2.2h1.7Z",
  synagogue: "M8 1.1 14 11.45H2ZM8 14.9 2 4.55H14Z",
  temple: "M8 1l.9 1.6c1.1 1 2.7 1.7 4.6 1.8l-.6 1.4H11.5v1.8c1 .7 2.2 1.2 3.5 1.3l-.6 1.5H12.5V15H9.6v-3H6.4v3H3.5v-4.6H1.6L1 8.9c1.3-.1 2.5-.6 3.5-1.3V5.8H3.1L2.5 4.4c1.9-.1 3.5-.8 4.6-1.8Z",
  casino: "M4 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2ZM5 3.85a1.15 1.15 0 1 0 0 2.3 1.15 1.15 0 1 0 0-2.3ZM11 3.85a1.15 1.15 0 1 0 0 2.3 1.15 1.15 0 1 0 0-2.3ZM8 6.85a1.15 1.15 0 1 0 0 2.3 1.15 1.15 0 1 0 0-2.3ZM5 9.85a1.15 1.15 0 1 0 0 2.3 1.15 1.15 0 1 0 0-2.3ZM11 9.85a1.15 1.15 0 1 0 0 2.3 1.15 1.15 0 1 0 0-2.3Z",
  amusement: "M8 1.4a5.4 5.4 0 1 1 0 10.8 5.4 5.4 0 1 1 0-10.8ZM8 3.3a3.5 3.5 0 1 0 0 7 3.5 3.5 0 1 0 0-7ZM7.2 6.8h1.6l3.4 8.2h-2L8 9.6 5.8 15h-2ZM3.8 6.1h8.4v1.4H3.8ZM7.3 2.6h1.4v4.8H7.3Z",
  theatre: "M2.6 2.6Q8 1 13.4 2.6V7.6C13.4 11.4 10.9 14.4 8 14.4S2.6 11.4 2.6 7.6ZM4.4 6.4a1.25 1.15 0 1 0 2.5 0 1.25 1.15 0 1 0-2.5 0ZM9.1 6.4a1.25 1.15 0 1 0 2.5 0 1.25 1.15 0 1 0-2.5 0ZM11 9.4Q8 10.2 5 9.4 5.4 12.4 8 12.4 10.6 12.4 11 9.4Z",
  tower: "M8 1l.7 3.2h2.7l.8 1.3-.8 1.3H9.3L10.6 15H5.4L6.7 6.8H4.6L3.8 5.5l.8-1.3h2.7Z",
  castle: "M2 1.5h2.5v2.8h2.25V1.5h2.5v2.8h2.25V1.5H14v4.2l-.7.7V15H9.9v-3.7a1.9 1.9 0 0 0-3.8 0V15H2.7V6.4L2 5.7Z",
  ruins: "M2.4 3.4 4.6 2v10H2.4ZM6.9 5.8 9.1 7.4V12H6.9ZM11.4 9.2 13.6 8v4h-2.2ZM1.4 13h13.2v2H1.4Z",
  museum: "M8 1 15 5H1ZM2.5 6h2.2v6H2.5ZM6.9 6h2.2v6H6.9ZM11.3 6h2.2v6h-2.2ZM1 13h14v2H1Z",
  monument: "M8 1 9.6 3.2 10.4 12H12.5v1.3H14V15H2v-1.7h1.5V12h2.1l.8-8.8Z",
  nature: "M8 1 12.6 6.4H10.2L14 11.8H9.4V15H6.6v-3.2H2L5.8 6.4H3.4Z",
  other: "M1.4 3.8H14.6V6.2a1.8 1.8 0 0 0 0 3.6V12.2H1.4V9.8a1.8 1.8 0 0 0 0-3.6ZM11 5.6H9.6v4.8H11Z",
};
