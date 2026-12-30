interface Scale {
  gradient: string;
  marks: { at: string; label: string }[];
  marker?: string;
}

export function MapScale({ gradient, marks, marker }: Scale) {
  return (
    <div class="map-scale muted" dir="ltr">
      <i style={{ background: gradient }} />
      {marker && <svg><rect x={marker} width="2" height="10" /></svg>}
      {marks.map(({ at, label }) => <span key={at} style={{ left: at }}
        class={parseFloat(at) === 0 ? "start" : parseFloat(at) === 100 ? "end" : ""}>{label}</span>)}
    </div>
  );
}
