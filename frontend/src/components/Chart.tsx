import { lazy, Suspense } from "react";

const Plot = lazy(() => import("./PlotlyPlot"));

const AXIS = { gridcolor: "#222831", zerolinecolor: "#2d3440", linecolor: "#2d3440", tickfont: { size: 11 } };

type ClickHandler = (event: { points: { x: number; y: number; pointIndex: number; customdata?: unknown }[] }) => void;

// Dark, compact defaults shared by every chart in the app.
export function Chart({ data, layout = {}, height = 280, onClick }: {
  data: Plotly.Data[]; layout?: Partial<Plotly.Layout>; height?: number; onClick?: ClickHandler;
}) {
  const base: Partial<Plotly.Layout> = {
    height,
    margin: { l: 52, r: 16, t: 28, b: 40 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "Inter, system-ui, sans-serif", color: "#c4cad3", size: 12 },
    legend: { orientation: "h", y: 1.12, x: 0, font: { size: 11 } },
    hovermode: "x unified",
    hoverlabel: { bgcolor: "#1a1f27", bordercolor: "#2d3440" },
  };
  const merged = {
    ...base,
    ...layout,
    xaxis: { ...AXIS, ...(layout.xaxis ?? {}) },
    yaxis: { ...AXIS, ...(layout.yaxis ?? {}) },
  } as Partial<Plotly.Layout>;
  for (const k of Object.keys(layout)) {
    if (/^[xy]axis\d+$/.test(k)) (merged as Record<string, unknown>)[k] = { ...AXIS, ...layout[k] };
  }
  return (
    <Suspense fallback={<div className="animate-pulse rounded-lg bg-panel2/60" style={{ height }} aria-label="Loading chart" />}>
      <Plot data={data} layout={merged} onClick={onClick}
        config={{ displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] }}
        style={{ width: "100%" }} useResizeHandler />
    </Suspense>
  );
}
