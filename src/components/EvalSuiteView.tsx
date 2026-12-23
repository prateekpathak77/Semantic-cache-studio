import { useMemo, useState } from 'react';
import {
  Play,
  Download,
  Loader2,
  AlertCircle,
  CheckCircle2,
  XCircle,
  ShieldCheck,
  Sliders,
  Save,
} from 'lucide-react';
import { CalibrationMetadata, EvalRunResponse, EvalSweepResponse, SweepPoint } from '../types';

interface EvalSuiteViewProps {
  similarityThreshold: number;
  contradictionGuard: boolean;
  savedCalibration: CalibrationMetadata | null;
  onToggleGuard: (enabled: boolean) => void;
  onSaveCalibratedThreshold: (threshold: number, point: SweepPoint, guardEnabled: boolean) => Promise<void>;
}

type FilterMode = 'all' | 'paraphrase' | 'adversarial' | 'failures';

function SweepChart({
  points,
  recommendedThreshold,
  savedThreshold,
}: {
  points: SweepPoint[];
  recommendedThreshold: number;
  savedThreshold: number;
}) {
  if (points.length === 0) return null;

  const width = 640;
  const height = 190;
  const padL = 44;
  const padR = 20;
  const padT = 16;
  const padB = 34;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const minT = Math.min(...points.map((p) => p.threshold));
  const maxT = Math.max(...points.map((p) => p.threshold));
  const spanT = Math.max(0.01, maxT - minT);

  const xOf = (t: number) =>
    points.length === 1 ? padL + innerW / 2 : padL + ((t - minT) / spanT) * innerW;
  const yOf = (pct: number) => padT + innerH - (Math.max(0, Math.min(100, pct)) / 100) * innerH;

  const toLine = (getter: (p: SweepPoint) => number) =>
    points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${xOf(p.threshold).toFixed(1)} ${yOf(getter(p)).toFixed(1)}`).join(' ');

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="inline-flex items-center gap-1.5 text-slate-700">
            <span className="w-3 h-0.5 bg-blue-700 inline-block" aria-hidden="true" />
            <span>Precision (%)</span>
          </span>
          <span className="inline-flex items-center gap-1.5 text-slate-700">
            <span className="w-3 h-0.5 bg-emerald-700 inline-block" aria-hidden="true" />
            <span>Recall (%)</span>
          </span>
          <span className="inline-flex items-center gap-1.5 text-slate-700">
            <span className="w-3 h-0.5 bg-red-600 inline-block" aria-hidden="true" />
            <span>Adversarial FP (%)</span>
          </span>
        </div>
        <span className="font-mono tabular-nums text-[11px]">
          Saved: {savedThreshold.toFixed(2)} · Recommended: {recommendedThreshold.toFixed(2)}
        </span>
      </div>

      <div className="overflow-x-auto">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full max-w-[760px] h-auto block"
          role="img"
          aria-label="Precision, recall, and adversarial false positive rate across similarity thresholds"
        >
          {[0, 25, 50, 75, 100].map((tick) => {
            const y = yOf(tick);
            return (
              <g key={tick}>
                <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#e2e8f0" strokeWidth={1} />
                <text
                  x={padL - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  fontSize={10}
                  fill="#64748b"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {tick}%
                </text>
              </g>
            );
          })}

          {/* Highlight recommended threshold column */}
          <line
            x1={xOf(recommendedThreshold)}
            y1={padT}
            x2={xOf(recommendedThreshold)}
            y2={padT + innerH}
            stroke="#1d4ed8"
            strokeDasharray="3 3"
            strokeOpacity={0.55}
            strokeWidth={1.2}
          />

          <path d={toLine((p) => p.precision)} fill="none" stroke="#1d4ed8" strokeWidth={2} />
          <path d={toLine((p) => p.recall)} fill="none" stroke="#047857" strokeWidth={2} />
          <path d={toLine((p) => p.adversarial_fp_rate)} fill="none" stroke="#dc2626" strokeWidth={2} />

          {points.map((p) => {
            const x = xOf(p.threshold);
            return (
              <g key={p.threshold}>
                <circle cx={x} cy={yOf(p.precision)} r={3} fill="#1d4ed8" />
                <circle cx={x} cy={yOf(p.recall)} r={3} fill="#047857" />
                <circle cx={x} cy={yOf(p.adversarial_fp_rate)} r={3} fill="#dc2626" />
                <text
                  x={x}
                  y={height - 10}
                  textAnchor="middle"
                  fontSize={10}
                  fontWeight={p.threshold === recommendedThreshold ? 700 : 400}
                  fill={p.threshold === recommendedThreshold ? '#1d4ed8' : '#475569'}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {p.threshold.toFixed(2)}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}

export function EvalSuiteView({
  similarityThreshold,
  contradictionGuard,
  savedCalibration,
  onToggleGuard,
  onSaveCalibratedThreshold,
}: EvalSuiteViewProps) {
  const [report, setReport] = useState<EvalRunResponse | null>(null);
  const [sweep, setSweep] = useState<EvalSweepResponse | null>(null);
  const [sweepInput, setSweepInput] = useState('0.82, 0.86, 0.90, 0.94');
  const [running, setRunning] = useState(false);
  const [sweeping, setSweeping] = useState(false);
  const [savingThreshold, setSavingThreshold] = useState<number | null>(null);
  const [savedBanner, setSavedBanner] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<FilterMode>('all');

  async function runEvaluation(overrideGuard?: boolean) {
    setRunning(true);
    setError(null);
    const guardToUse = overrideGuard !== undefined ? overrideGuard : contradictionGuard;
    try {
      const res = await fetch('/api/eval/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          threshold: similarityThreshold,
          guardEnabled: guardToUse,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || `Eval failed with status ${res.status}.`);
      }
      setReport(data as EvalRunResponse);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to execute evaluation.');
    } finally {
      setRunning(false);
    }
  }

  async function runThresholdSweep(overrideInput?: string, overrideGuard?: boolean) {
    setSweeping(true);
    setError(null);
    setSavedBanner(null);
    const rawList = (overrideInput ?? sweepInput)
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n) && n > 0 && n <= 1);

    if (rawList.length === 0) {
      setError('Enter at least one valid threshold between 0.01 and 1.00 (comma-separated).');
      setSweeping(false);
      return;
    }

    const guardToUse = overrideGuard !== undefined ? overrideGuard : contradictionGuard;
    try {
      const res = await fetch('/api/eval/sweep', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          thresholds: rawList,
          guardEnabled: guardToUse,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || `Sweep failed with status ${res.status}.`);
      }
      setSweep(data as EvalSweepResponse);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to execute threshold sweep.');
    } finally {
      setSweeping(false);
    }
  }

  async function handleSavePoint(point: SweepPoint) {
    if (!sweep) return;
    setSavingThreshold(point.threshold);
    setError(null);
    try {
      await onSaveCalibratedThreshold(point.threshold, point, sweep.guard_enabled);
      setSavedBanner(
        `Saved threshold ${point.threshold.toFixed(2)} to cache_config.json (Precision ${point.precision.toFixed(1)}% · Recall ${point.recall.toFixed(1)}% · FP ${point.adversarial_fp_rate.toFixed(1)}%).`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save threshold config.');
    } finally {
      setSavingThreshold(null);
    }
  }

  function downloadReportJson() {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `eval_report_t${report.threshold.toFixed(2)}_${report.guard_enabled ? 'guarded' : 'raw'}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const filteredRows = useMemo(() => {
    if (!report) return [];
    return report.results.filter((row) => {
      if (filter === 'paraphrase') return row.expected === 'HIT';
      if (filter === 'adversarial') return row.expected === 'MISS';
      if (filter === 'failures') return !row.passed;
      return true;
    });
  }, [report, filter]);

  const filterTabs: Array<{ id: FilterMode; label: string }> = [
    { id: 'all', label: 'All (32)' },
    { id: 'paraphrase', label: 'Paraphrases (14)' },
    { id: 'adversarial', label: 'Contradictions (18)' },
    {
      id: 'failures',
      label: `Failures (${report ? report.false_positives + report.false_negatives : 0})`,
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col xl:flex-row xl:items-end justify-between gap-4 border-b border-slate-200 pb-5">
        <div className="space-y-1 max-w-2xl">
          <h2 className="text-xl font-semibold tracking-tight text-slate-900">
            Paraphrase vs. Contradiction Eval &amp; Sweep
          </h2>
          <p className="text-sm text-slate-600">
            Evaluate all 32 pairs from <code className="font-mono text-xs text-slate-800">eval_pairs.json</code>{' '}
            and sweep cosine thresholds to persist the highest zero-leak value to{' '}
            <code className="font-mono text-xs text-slate-800">cache_config.json</code>.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <a
            href="/api/eval/download"
            download="eval_pairs.json"
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>eval_pairs.json</span>
          </a>

          {report && (
            <button
              type="button"
              onClick={downloadReportJson}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Export report</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => runEvaluation()}
            disabled={running || sweeping}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {running ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
            )}
            <span>{running ? 'Running 32 pairs...' : 'Run 32-pair eval'}</span>
          </button>
        </div>
      </div>

      {/* Contradiction guard toggle */}
      <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-start gap-2.5">
          <ShieldCheck className="w-4 h-4 text-slate-600 shrink-0 mt-0.5" aria-hidden="true" />
          <div className="space-y-0.5">
            <div className="text-xs font-semibold text-slate-900">
              Polarity &amp; entity contradiction guard
            </div>
            <p className="text-xs text-slate-600">
              Switch to <strong>Cosine only</strong> to see how high the raw threshold must climb
              to stop <em>admin vs. guest</em> leaks; enable to keep adversarial FP at 0% with high
              recall.
            </p>
          </div>
        </div>

        <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-800 whitespace-nowrap shrink-0 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={contradictionGuard}
            onChange={(e) => {
              const next = e.target.checked;
              onToggleGuard(next);
              if (report) runEvaluation(next);
              if (sweep) runThresholdSweep(undefined, next);
            }}
            className="w-3.5 h-3.5 accent-blue-700 rounded cursor-pointer"
          />
          <span>{contradictionGuard ? 'Guard enabled' : 'Cosine only'}</span>
        </label>
      </div>

      {/* Saved config readout */}
      {savedCalibration && (
        <div className="bg-white border border-slate-200 rounded-lg px-4 py-3 text-xs text-slate-700 flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className="font-semibold text-slate-900">Persisted config:</span>{' '}
            <code className="font-mono text-blue-700 font-semibold">
              similarityThreshold = {similarityThreshold.toFixed(2)}
            </code>{' '}
            <span className="text-slate-400">·</span> Precision{' '}
            <span className="font-mono tabular-nums text-slate-900">
              {savedCalibration.precision.toFixed(1)}%
            </span>{' '}
            <span className="text-slate-400">·</span> Recall{' '}
            <span className="font-mono tabular-nums text-slate-900">
              {savedCalibration.recall.toFixed(1)}%
            </span>{' '}
            <span className="text-slate-400">·</span> Adversarial FP{' '}
            <span className="font-mono tabular-nums text-slate-900">
              {savedCalibration.adversarialFpRate.toFixed(1)}%
            </span>
          </div>
          <span className="font-mono text-[11px] text-slate-500">
            cache_config.json · {savedCalibration.guardEnabled ? 'guarded' : 'cosine-only'}
          </span>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2.5 p-4 bg-red-50 border border-red-200 rounded-md text-sm text-red-800"
        >
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {savedBanner && (
        <div className="flex items-center gap-2 p-3.5 bg-emerald-50 border border-emerald-200 rounded-md text-xs font-medium text-emerald-800">
          <CheckCircle2 className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>{savedBanner}</span>
        </div>
      )}

      {/* Threshold Sweep section */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <Sliders className="w-4 h-4 text-slate-600" aria-hidden="true" />
              <h3 className="text-sm font-semibold text-slate-900">Similarity Threshold Sweep</h3>
            </div>
            <p className="text-xs text-slate-600">
              Replay all 32 pairs across candidate thresholds and save the highest zero-FP
              threshold backed by precision &amp; recall numbers.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              value={sweepInput}
              onChange={(e) => setSweepInput(e.target.value)}
              aria-label="Comma-separated similarity thresholds"
              className="px-3 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md w-52 focus:border-blue-700 focus:outline-none"
            />
            <button
              type="button"
              onClick={() => {
                const full = '0.78, 0.82, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98';
                setSweepInput(full);
                runThresholdSweep(full);
              }}
              disabled={sweeping}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-50 whitespace-nowrap shrink-0 cursor-pointer"
            >
              Full 9-point
            </button>
            <button
              type="button"
              onClick={() => runThresholdSweep()}
              disabled={sweeping || running}
              className="inline-flex items-center gap-1.5 px-4 py-1.5 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 disabled:opacity-60 whitespace-nowrap shrink-0 cursor-pointer"
            >
              {sweeping ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
              ) : (
                <Play className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              <span>{sweeping ? 'Sweeping...' : 'Run sweep'}</span>
            </button>
          </div>
        </div>

        {sweep && (
          <div className="space-y-5 pt-2 border-t border-slate-100">
            <SweepChart
              points={sweep.points}
              recommendedThreshold={sweep.recommended_threshold}
              savedThreshold={similarityThreshold}
            />

            {sweep.recommended_point && (
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-3.5 bg-slate-50 border border-slate-200 rounded-md text-xs">
                <div className="space-y-0.5">
                  <div className="font-semibold text-slate-900">
                    Recommended threshold:{' '}
                    <span className="font-mono text-blue-700">
                      {sweep.recommended_point.threshold.toFixed(2)}
                    </span>
                  </div>
                  <div className="font-mono tabular-nums text-slate-600">
                    Precision {sweep.recommended_point.precision.toFixed(1)}% · Recall{' '}
                    {sweep.recommended_point.recall.toFixed(1)}% · F1{' '}
                    {sweep.recommended_point.f1.toFixed(1)}% · Adversarial FP{' '}
                    {sweep.recommended_point.adversarial_fp_rate.toFixed(1)}%
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => handleSavePoint(sweep.recommended_point!)}
                  disabled={savingThreshold !== null}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-60 whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Save className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>
                    Save {sweep.recommended_point.threshold.toFixed(2)} to cache_config.json
                  </span>
                </button>
              </div>
            )}

            <div className="overflow-x-auto border border-slate-200 rounded-md">
              <table className="w-full text-left border-collapse min-w-[700px]">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                    <th className="py-2 px-3.5">Threshold</th>
                    <th className="py-2 px-3.5 text-right">Precision</th>
                    <th className="py-2 px-3.5 text-right">Recall</th>
                    <th className="py-2 px-3.5 text-right">F1</th>
                    <th className="py-2 px-3.5 text-right">Adversarial FP</th>
                    <th className="py-2 px-3.5 text-right">TP / FN / TN / FP</th>
                    <th className="py-2 px-3.5 text-right">Config</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-xs font-mono tabular-nums">
                  {sweep.points.map((pt) => {
                    const isRec = pt.threshold === sweep.recommended_threshold;
                    const isSaved = pt.threshold === similarityThreshold;
                    return (
                      <tr
                        key={pt.threshold}
                        className={isRec ? 'bg-blue-50/40' : 'hover:bg-slate-50/80'}
                      >
                        <td className="py-2.5 px-3.5 font-semibold text-slate-900">
                          {pt.threshold.toFixed(2)}
                          {isRec && (
                            <span className="ml-2 font-sans text-[11px] font-medium text-blue-700">
                              Recommended
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 px-3.5 text-right text-slate-800">
                          {pt.precision.toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3.5 text-right text-emerald-700">
                          {pt.recall.toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3.5 text-right text-slate-700">
                          {pt.f1.toFixed(1)}%
                        </td>
                        <td
                          className={`py-2.5 px-3.5 text-right font-semibold ${
                            pt.adversarial_fp_rate === 0 ? 'text-emerald-700' : 'text-red-700'
                          }`}
                        >
                          {pt.adversarial_fp_rate.toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3.5 text-right text-slate-500">
                          {pt.true_positives}/{pt.false_negatives}/{pt.true_negatives}/{pt.false_positives}
                        </td>
                        <td className="py-2.5 px-3.5 text-right font-sans">
                          <button
                            type="button"
                            onClick={() => handleSavePoint(pt)}
                            disabled={savingThreshold !== null}
                            className="text-xs font-medium text-blue-700 hover:underline disabled:opacity-50 whitespace-nowrap cursor-pointer"
                          >
                            {savingThreshold === pt.threshold
                              ? 'Saving...'
                              : isSaved
                                ? 'Re-save'
                                : 'Save to config'}
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      {report && (
        <div className="space-y-5">
          {/* Metrics summary */}
          <div className="bg-white border border-slate-200 rounded-lg grid grid-cols-2 lg:grid-cols-4 divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
            <div className="p-4 space-y-1">
              <div className="text-xs text-slate-500">Adversarial FP rate</div>
              <div
                className={`text-2xl font-display font-semibold tabular-nums ${
                  report.adversarial_fp_rate === 0 ? 'text-emerald-700' : 'text-red-700'
                }`}
              >
                {report.adversarial_fp_rate.toFixed(1)}%
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-500">
                {report.false_positives} / {report.adversarial_total} false positives
              </div>
            </div>

            <div className="p-4 space-y-1">
              <div className="text-xs text-slate-500">Paraphrase recall</div>
              <div className="text-2xl font-display font-semibold tabular-nums text-blue-700">
                {report.paraphrase_recall.toFixed(1)}%
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-500">
                {report.true_positives} / {report.paraphrase_total} expected HITs
              </div>
            </div>

            <div className="p-4 space-y-1">
              <div className="text-xs text-slate-500">Max contradiction score</div>
              <div className="text-2xl font-display font-semibold tabular-nums text-slate-900">
                {report.max_adversarial_score.toFixed(4)}
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-500">
                Cosine-only 0% FP: ≥ {report.recommended_zero_fp_threshold.toFixed(2)}
              </div>
            </div>

            <div className="p-4 space-y-1">
              <div className="text-xs text-slate-500">Run latency</div>
              <div className="text-2xl font-display font-semibold tabular-nums text-slate-900">
                {report.latency_ms.toFixed(0)} ms
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-500">
                {report.newly_embedded_count > 0
                  ? `${report.newly_embedded_count} embedded`
                  : 'Memoized vectors'}
              </div>
            </div>
          </div>

          {/* Filter bar */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
              {filterTabs.map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setFilter(tab.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    filter === tab.id
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <span className="text-xs text-slate-500 font-mono tabular-nums">
              {filteredRows.length} rows · min paraphrase {report.min_paraphrase_score.toFixed(4)}
            </span>
          </div>

          {/* Results table */}
          <div className="bg-white border border-slate-200 rounded-lg overflow-x-auto">
            <table className="w-full text-left border-collapse min-w-[820px]">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                  <th className="py-2.5 px-4">ID</th>
                  <th className="py-2.5 px-4">Query pair</th>
                  <th className="py-2.5 px-4 text-right">similarity_score</th>
                  <th className="py-2.5 px-4">expected</th>
                  <th className="py-2.5 px-4">actual</th>
                  <th className="py-2.5 px-4">Result / Guard</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs">
                {filteredRows.map((row) => (
                  <tr
                    key={row.id}
                    className={`align-top ${!row.passed ? 'bg-red-50/40' : 'hover:bg-slate-50/80'}`}
                  >
                    <td className="py-3 px-4 font-mono text-slate-500 whitespace-nowrap">
                      <div>{row.id}</div>
                      <div className="text-[11px] text-slate-400">{row.category}</div>
                    </td>
                    <td className="py-3 px-4 max-w-md space-y-1">
                      <div className="text-slate-900">A: {row.query_a}</div>
                      <div className="text-slate-600">B: {row.query_b}</div>
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-900 whitespace-nowrap">
                      {row.similarity_score.toFixed(4)}
                    </td>
                    <td className="py-3 px-4 font-mono text-slate-700 whitespace-nowrap">
                      {row.expected}
                    </td>
                    <td className="py-3 px-4 font-mono font-semibold whitespace-nowrap">
                      <span className={row.actual === 'HIT' ? 'text-blue-700' : 'text-amber-700'}>
                        {row.actual}
                      </span>
                    </td>
                    <td className="py-3 px-4 space-y-1">
                      <span
                        className={`inline-flex items-center gap-1 font-medium whitespace-nowrap ${
                          row.passed ? 'text-emerald-700' : 'text-red-700'
                        }`}
                      >
                        {row.passed ? (
                          <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                        ) : (
                          <XCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                        )}
                        <span>{row.passed ? 'PASS' : row.expected === 'MISS' ? 'FALSE_POS' : 'FALSE_NEG'}</span>
                      </span>
                      {row.guard_reason && (
                        <div className="font-mono text-[11px] text-slate-500">
                          {row.guard_triggered ? 'Blocked: ' : 'Noted: '}
                          {row.guard_reason}
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
                {filteredRows.length === 0 && (
                  <tr>
                    <td colSpan={6} className="py-8 px-4 text-center text-slate-500">
                      No rows match this filter.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
