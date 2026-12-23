interface SparklineProps {
  values: number[];
}

export function Sparkline({ values }: SparklineProps) {
  if (!values || values.length === 0) {
    return <span className="text-xs text-slate-400">—</span>;
  }

  const maxAbs = Math.max(0.01, ...values.map((v) => Math.abs(v)));
  const width = 96;
  const height = 22;
  const mid = height / 2;
  const barWidth = width / values.length;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      className="block shrink-0"
      role="img"
      aria-label="768-dimensional embedding vector distribution preview"
    >
      <line x1={0} y1={mid} x2={width} y2={mid} stroke="#e2e8f0" strokeWidth={1} />
      {values.map((v, i) => {
        const barH = Math.max(1.5, (Math.abs(v) / maxAbs) * (mid - 1));
        const y = v >= 0 ? mid - barH : mid;
        return (
          <rect
            key={i}
            x={i * barWidth + 0.5}
            y={y}
            width={Math.max(1, barWidth - 1)}
            height={barH}
            fill={v >= 0 ? '#1d4ed8' : '#94a3b8'}
            rx={0.5}
          />
        );
      })}
    </svg>
  );
}
