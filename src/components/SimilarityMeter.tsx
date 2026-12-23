import { CandidateComparison } from '../types';

interface SimilarityMeterProps {
  candidates: CandidateComparison[];
  threshold: number;
  currentLiveThreshold: number;
}

export function SimilarityMeter({
  candidates,
  threshold,
  currentLiveThreshold,
}: SimilarityMeterProps) {
  if (candidates.length === 0) {
    return (
      <p className="text-sm text-slate-500">
        No existing vector entries were available to compare during this lookup.
      </p>
    );
  }

  // Show cosine scores on a 0.0 -> 1.0 scale, making the threshold line unmistakable
  const markerPct = Math.max(0, Math.min(100, currentLiveThreshold * 100));
  const lookupMarkerPct = Math.max(0, Math.min(100, threshold * 100));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
        <span>Cosine similarity scale (0.00 to 1.00)</span>
        <span className="font-mono tabular-nums text-slate-700">
          Active threshold: {currentLiveThreshold.toFixed(2)}
        </span>
      </div>

      <div className="relative space-y-3 pt-4">
        {/* Reference axis ticks */}
        <div className="relative h-5 border-b border-slate-200 text-[11px] font-mono tabular-nums text-slate-400">
          {[0, 0.5, 0.75, 0.9, 1].map((tick) => (
            <span
              key={tick}
              className="absolute bottom-1 -translate-x-1/2"
              style={{ left: `${tick * 100}%` }}
            >
              {tick.toFixed(tick === 0 || tick === 1 ? 0 : 2)}
            </span>
          ))}
          <div
            className="absolute bottom-0 top-0 w-px bg-blue-700"
            style={{ left: `${markerPct}%` }}
            title={`Active threshold ${currentLiveThreshold.toFixed(2)}`}
          />
        </div>

        <div className="space-y-3">
          {candidates.map((cand) => {
            const clampedScore = Math.max(0, Math.min(1, cand.score));
            const widthPct = clampedScore * 100;
            const passesActive = cand.score >= currentLiveThreshold;
            const flipped = passesActive !== cand.passed;

            return (
              <div key={cand.id} className="space-y-1">
                <div className="flex items-baseline justify-between gap-4 text-xs">
                  <span className="text-slate-800 truncate" title={cand.normalizedQuery}>
                    {cand.normalizedQuery}
                  </span>
                  <div className="flex items-center gap-2 shrink-0 font-mono tabular-nums">
                    <span className={passesActive ? 'text-blue-700 font-semibold' : 'text-slate-600'}>
                      {cand.score.toFixed(4)}
                    </span>
                    <span aria-hidden="true" className="text-slate-300">
                      ·
                    </span>
                    <span className={passesActive ? 'text-blue-700' : 'text-slate-500'}>
                      {passesActive ? 'MATCH' : 'BELOW'}
                      {flipped ? ' (threshold moved)' : ''}
                    </span>
                  </div>
                </div>

                <div className="relative h-2 w-full rounded-sm bg-slate-100 overflow-hidden">
                  <div
                    className={`h-full transition-opacity duration-150 ${
                      passesActive ? 'bg-blue-700' : 'bg-slate-400'
                    }`}
                    style={{ width: `${widthPct}%` }}
                  />
                  {Math.abs(lookupMarkerPct - markerPct) > 0.2 && (
                    <div
                      className="absolute top-0 bottom-0 w-px bg-slate-500/70"
                      style={{ left: `${lookupMarkerPct}%` }}
                      title={`Threshold at lookup: ${threshold.toFixed(2)}`}
                    />
                  )}
                  <div
                    className="absolute top-0 bottom-0 w-0.5 bg-blue-900"
                    style={{ left: `${markerPct}%` }}
                    title={`Active threshold: ${currentLiveThreshold.toFixed(2)}`}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
