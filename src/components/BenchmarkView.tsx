import { useMemo, useRef, useState } from 'react';
import {
  Play,
  Square,
  Download,
  Loader2,
  AlertCircle,
  CheckCircle2,
  XCircle,
  FileJson,
  FileSpreadsheet,
} from 'lucide-react';
import {
  BenchmarkGroupSummary,
  BenchmarkReport,
  BenchmarkSummary,
  CacheStatus,
} from '../types';
import { StatusLabel } from './StatusLabel';

interface BenchmarkViewProps {
  similarityThreshold: number;
  contradictionGuard: boolean;
  generationModel: string;
}

interface ProgressState {
  completed: number;
  total: number;
  hits: number;
  misses: number;
  lastStatus: CacheStatus | null;
  lastLatencyMs: number | null;
}

type LogFilter = 'all' | 'hits' | 'exact' | 'semantic' | 'misses';

function LatencyComparisonChart({ groups }: { groups: BenchmarkGroupSummary[] }) {
  const chartGroups = groups.filter(
    (g) =>
      g.count > 0 &&
      (g.label === 'Exact Hits' || g.label === 'Semantic Hits' || g.label === 'Misses')
  );
  if (chartGroups.length === 0) return null;

  const width = 680;
  const height = 210;
  const padL = 56;
  const padR = 24;
  const padT = 18;
  const padB = 42;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const maxMs = Math.max(10, ...chartGroups.flatMap((g) => [g.p50_ms, g.p95_ms])) * 1.15;
  const yOf = (ms: number) => padT + innerH - (ms / maxMs) * innerH;
  const tickCount = 4;
  const ticks = Array.from({ length: tickCount + 1 }, (_, i) => (maxMs / tickCount) * i);

  const slotW = innerW / chartGroups.length;
  const barW = Math.min(44, slotW * 0.28);
  const gap = 8;

  const barColors = (label: string) => {
    if (label === 'Exact Hits') return { p50: '#10b981', p95: '#047857' };
    if (label === 'Semantic Hits') return { p50: '#3b82f6', p95: '#1d4ed8' };
    return { p50: '#f59e0b', p95: '#b45309' };
  };

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="inline-flex items-center gap-1.5 text-slate-700">
            <span className="w-3 h-2.5 rounded-xs bg-slate-400 inline-block" aria-hidden="true" />
            <span>p50 latency</span>
          </span>
          <span className="inline-flex items-center gap-1.5 text-slate-700">
            <span className="w-3 h-2.5 rounded-xs bg-slate-800 inline-block" aria-hidden="true" />
            <span>p95 latency</span>
          </span>
        </div>
        <span className="font-mono tabular-nums text-[11px]">Lower is faster (ms)</span>
      </div>

      <div className="overflow-x-auto">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full max-w-[760px] h-auto block"
          role="img"
          aria-label="Bar chart comparing p50 and p95 latency across Exact Hits, Semantic Hits, and Misses"
        >
          {ticks.map((t, i) => {
            const y = yOf(t);
            return (
              <g key={i}>
                <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#e2e8f0" strokeWidth={1} />
                <text
                  x={padL - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  fontSize={10}
                  fill="#64748b"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {t >= 100 ? Math.round(t) : t.toFixed(0)}ms
                </text>
              </g>
            );
          })}

          {chartGroups.map((g, idx) => {
            const cx = padL + slotW * idx + slotW / 2;
            const colors = barColors(g.label);
            const p50Y = yOf(g.p50_ms);
            const p50H = Math.max(2, padT + innerH - p50Y);
            const p95Y = yOf(g.p95_ms);
            const p95H = Math.max(2, padT + innerH - p95Y);

            return (
              <g key={g.label}>
                <rect
                  x={cx - barW - gap / 2}
                  y={p50Y}
                  width={barW}
                  height={p50H}
                  rx={2}
                  fill={colors.p50}
                />
                <text
                  x={cx - barW / 2 - gap / 2}
                  y={Math.max(11, p50Y - 5)}
                  textAnchor="middle"
                  fontSize={10}
                  fill="#334155"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {g.p50_ms.toFixed(1)}
                </text>

                <rect
                  x={cx + gap / 2}
                  y={p95Y}
                  width={barW}
                  height={p95H}
                  rx={2}
                  fill={colors.p95}
                />
                <text
                  x={cx + barW / 2 + gap / 2}
                  y={Math.max(11, p95Y - 5)}
                  textAnchor="middle"
                  fontSize={10}
                  fontWeight={600}
                  fill="#0f172a"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {g.p95_ms.toFixed(1)}
                </text>

                <text
                  x={cx}
                  y={height - 20}
                  textAnchor="middle"
                  fontSize={11}
                  fontWeight={600}
                  fill="#1e293b"
                  fontFamily="DM Sans, sans-serif"
                >
                  {g.label}
                </text>
                <text
                  x={cx}
                  y={height - 7}
                  textAnchor="middle"
                  fontSize={10}
                  fill="#64748b"
                  fontFamily="JetBrains Mono, monospace"
                >
                  p50 · p95 (n={g.count})
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}

function escapeCsvCell(value: string | number | boolean | null): string {
  if (value === null || value === undefined) return '';
  const str = String(value);
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

function downloadBlob(content: string, filename: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function BenchmarkView({
  similarityThreshold,
  contradictionGuard,
  generationModel,
}: BenchmarkViewProps) {
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<ProgressState | null>(null);
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [logFilter, setLogFilter] = useState<LogFilter>('all');
  const abortRef = useRef<AbortController | null>(null);

  async function handleRunBenchmark() {
    if (running) return;
    setErrorMsg(null);
    setReport(null);
    setRunning(true);
    setProgress({
      completed: 0,
      total: 120,
      hits: 0,
      misses: 0,
      lastStatus: null,
      lastLatencyMs: null,
    });

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch('/api/benchmark/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          threshold: similarityThreshold,
          guardEnabled: contradictionGuard,
        }),
        signal: controller.signal,
      });

      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.error || `Benchmark request failed (${res.status}).`);
      }

      if (!res.body) {
        throw new Error('Streaming response body unavailable in this browser.');
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line) continue;
          const evt = JSON.parse(line);
          if (evt.type === 'start') {
            setProgress({
              completed: 0,
              total: Number(evt.total) || 120,
              hits: 0,
              misses: 0,
              lastStatus: null,
              lastLatencyMs: null,
            });
          } else if (evt.type === 'progress') {
            setProgress({
              completed: Number(evt.completed) || 0,
              total: Number(evt.total) || 120,
              hits: Number(evt.hits) || 0,
              misses: Number(evt.misses) || 0,
              lastStatus: evt.last_status as CacheStatus,
              lastLatencyMs: Number(evt.last_latency_ms),
            });
          } else if (evt.type === 'complete') {
            setReport({
              summary: evt.summary as BenchmarkSummary,
              rows: evt.rows,
            });
          } else if (evt.type === 'error') {
            throw new Error(evt.error || 'Benchmark encountered a server error.');
          }
        }
      }

      if (buffer.trim()) {
        const evt = JSON.parse(buffer.trim());
        if (evt.type === 'complete') {
          setReport({
            summary: evt.summary as BenchmarkSummary,
            rows: evt.rows,
          });
        } else if (evt.type === 'error') {
          throw new Error(evt.error || 'Benchmark encountered a server error.');
        }
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setErrorMsg('Benchmark stopped before completing all queries.');
      } else {
        setErrorMsg(err instanceof Error ? err.message : 'Unable to run benchmark.');
      }
    } finally {
      setRunning(false);
      abortRef.current = null;
    }
  }

  function handleStop() {
    abortRef.current?.abort();
  }

  function handleExportJson() {
    if (!report) return;
    downloadBlob(
      JSON.stringify(report, null, 2),
      'benchmark_report.json',
      'application/json; charset=utf-8'
    );
  }

  function handleExportCsv() {
    if (!report) return;
    const header = [
      'id',
      'intent',
      'cache_hit',
      'cache_status',
      'similarity_score',
      'latency_ms',
      'prompt_tokens',
      'completion_tokens',
      'saved_prompt_tokens',
      'saved_completion_tokens',
      'tokens_source',
      'prompt',
      'matched_query',
    ].join(',');
    const lines = report.rows.map((r) =>
      [
        r.id,
        r.intent,
        r.cache_hit,
        r.cache_status,
        r.similarity_score,
        r.latency_ms,
        r.prompt_tokens,
        r.completion_tokens,
        r.saved_prompt_tokens,
        r.saved_completion_tokens,
        r.tokens_source,
        r.prompt,
        r.matched_query,
      ]
        .map(escapeCsvCell)
        .join(',')
    );
    downloadBlob([header, ...lines].join('\n'), 'benchmark_rows.csv', 'text/csv; charset=utf-8');
  }

  const filteredRows = useMemo(() => {
    if (!report) return [];
    if (logFilter === 'hits') return report.rows.filter((r) => r.cache_hit);
    if (logFilter === 'exact') return report.rows.filter((r) => r.cache_status === 'EXACT_HIT');
    if (logFilter === 'semantic')
      return report.rows.filter((r) => r.cache_status === 'SEMANTIC_HIT');
    if (logFilter === 'misses') return report.rows.filter((r) => !r.cache_hit);
    return report.rows;
  }, [report, logFilter]);

  const progressPct =
    progress && progress.total > 0
      ? Math.min(100, Math.round((progress.completed / progress.total) * 100))
      : 0;

  const summary = report?.summary;

  return (
    <div className="space-y-6">
      {/* Header & Controls */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-4">
          <div className="space-y-1">
            <h1 className="text-xl font-semibold tracking-tight text-slate-900">
              Hit rate, latency &amp; cost benchmark
            </h1>
            <p className="text-sm text-slate-600 max-w-2xl">
              Replays a 120-query workload (exact repeats, paraphrases, novel misses, and
              contradictions) against a cold isolated cache instance using your saved threshold{' '}
              <span className="font-mono tabular-nums text-slate-900">
                {similarityThreshold.toFixed(2)}
              </span>{' '}
              · guard{' '}
              <span className="font-mono text-slate-900">{contradictionGuard ? 'on' : 'off'}</span>{' '}
              · model <span className="font-mono text-slate-900">{generationModel}</span>.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <a
              href="/api/benchmark/download"
              download="benchmark_workload.json"
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>workload.json</span>
            </a>

            {report && !running && (
              <>
                <button
                  type="button"
                  onClick={handleExportJson}
                  className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <FileJson className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Export JSON</span>
                </button>
                <button
                  type="button"
                  onClick={handleExportCsv}
                  className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <FileSpreadsheet className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Export CSV</span>
                </button>
              </>
            )}

            {running ? (
              <button
                type="button"
                onClick={handleStop}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-red-700 bg-white border border-red-300 rounded-md hover:bg-red-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Square className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Stop run</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={handleRunBenchmark}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Run 120-query replay</span>
              </button>
            )}
          </div>
        </div>

        {/* Live NDJSON Progress */}
        {running && progress && (
          <div className="pt-3 border-t border-slate-100 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="inline-flex items-center gap-2 font-medium text-slate-800">
                <Loader2 className="w-3.5 h-3.5 animate-spin text-blue-700" aria-hidden="true" />
                <span>
                  Replaying query{' '}
                  <span className="font-mono tabular-nums">{progress.completed}</span> of{' '}
                  <span className="font-mono tabular-nums">{progress.total}</span>
                </span>
              </div>
              <div className="flex items-center gap-2 font-mono tabular-nums text-slate-600">
                <span>Hits: {progress.hits}</span>
                <span aria-hidden="true" className="text-slate-300">
                  ·
                </span>
                <span>Misses: {progress.misses}</span>
                {progress.lastStatus && (
                  <>
                    <span aria-hidden="true" className="text-slate-300">
                      ·
                    </span>
                    <StatusLabel status={progress.lastStatus} compact />
                  </>
                )}
                {progress.lastLatencyMs !== null && (
                  <span>{progress.lastLatencyMs.toFixed(1)} ms</span>
                )}
              </div>
            </div>

            <div className="h-2 w-full bg-slate-100 rounded-full overflow-hidden">
              <div
                className="h-full bg-blue-700 transition-all duration-150"
                style={{ width: `${progressPct}%` }}
              />
            </div>
          </div>
        )}

        <p className="text-xs text-slate-500">
          Your Playground cache and history are untouched. Prefer running from CLI? Execute{' '}
          <code className="font-mono text-slate-700">python3 benchmark_cache.py</code> against the
          running server.
        </p>
      </section>

      {errorMsg && (
        <div
          role="alert"
          className="flex items-start gap-2.5 p-3.5 bg-red-50 border border-red-200 rounded-md text-sm text-red-800"
        >
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          <span>{errorMsg}</span>
        </div>
      )}

      {!report && !running && (
        <section className="bg-white border border-slate-200 rounded-lg p-8 text-center space-y-2">
          <p className="text-sm font-medium text-slate-900">No benchmark report yet</p>
          <p className="text-xs text-slate-500 max-w-md mx-auto">
            Click <span className="font-medium text-slate-700">Run 120-query replay</span> above to
            measure hit rate, p50/p95 latency for hits vs. misses, token savings, and spot-check
            semantic hit accuracy.
          </p>
        </section>
      )}

      {summary && report && (
        <>
          {/* Single-elevation KPI strip */}
          <section
            aria-label="Benchmark headline metrics"
            className="bg-white border border-slate-200 rounded-lg grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-slate-200"
          >
            <div className="p-4 space-y-1">
              <div className="text-xs text-slate-500">Hit rate</div>
              <div className="text-2xl font-display font-semibold tabular-nums text-slate-900">
                {summary.hit_rate.toFixed(1)}%
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-500">
                {summary.hit_count} / {summary.total_queries} ({summary.exact_hit_count} exact ·{' '}
                {summary.semantic_hit_count} semantic)
              </div>
            </div>

            <div className="p-4 space-y-1">
              <div className="text-xs text-slate-500">Hit p95 vs. Miss p95</div>
              <div className="flex items-center gap-2">
                <span className="text-2xl font-display font-semibold tabular-nums text-slate-900">
                  {summary.p95_speedup ? `${summary.p95_speedup.toFixed(1)}×` : '—'}
                </span>
                {summary.hit_p95_lt_miss_p95 ? (
                  <span className="inline-flex items-center gap-1 text-xs font-semibold text-emerald-700">
                    <CheckCircle2 className="w-3.5 h-3.5" aria-hidden="true" />
                    PASS
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 text-xs font-semibold text-red-700">
                    <XCircle className="w-3.5 h-3.5" aria-hidden="true" />
                    FAIL
                  </span>
                )}
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-500">
                {summary.hit_p95_ms.toFixed(1)} ms vs. {summary.miss_p95_ms.toFixed(1)} ms
              </div>
            </div>

            <div className="p-4 space-y-1">
              <div className="text-xs text-slate-500">Tokens saved</div>
              <div className="text-2xl font-display font-semibold tabular-nums text-blue-700">
                {summary.token_savings_pct.toFixed(1)}%
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-500">
                {summary.total_tokens_saved.toLocaleString()} of{' '}
                {summary.baseline_tokens.toLocaleString()} total
              </div>
            </div>

            <div className="p-4 space-y-1">
              <div className="text-xs text-slate-500">Est. cost saved</div>
              <div className="text-2xl font-display font-semibold tabular-nums text-emerald-700">
                ${summary.est_cost_saved_usd.toFixed(5)}
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-500">
                Used ${summary.est_cost_used_usd.toFixed(5)} on {summary.miss_count} misses
              </div>
            </div>
          </section>

          {/* Summary Table + Latency Chart */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
            <section className="xl:col-span-6 bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col">
              <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-900">Latency summary table</h2>
                <span className="text-[11px] font-mono tabular-nums text-slate-500">
                  hit p95 &lt; miss p95: {summary.hit_p95_lt_miss_p95 ? 'PASS' : 'FAIL'}
                </span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse min-w-[460px]">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                      <th className="py-2.5 px-4">Segment</th>
                      <th className="py-2.5 px-3 text-right">Count</th>
                      <th className="py-2.5 px-3 text-right">Share</th>
                      <th className="py-2.5 px-3 text-right">p50 ms</th>
                      <th className="py-2.5 px-3 text-right">p95 ms</th>
                      <th className="py-2.5 px-4 text-right">Mean ms</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 text-xs">
                    {summary.groups.map((g) => (
                      <tr
                        key={g.label}
                        className={g.label === 'Overall' ? 'bg-slate-50/70 font-medium' : ''}
                      >
                        <td className="py-2.5 px-4 text-slate-900">{g.label}</td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {g.count}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-500">
                          {g.share_pct.toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-800">
                          {g.p50_ms.toFixed(2)}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums font-semibold text-slate-900">
                          {g.p95_ms.toFixed(2)}
                        </td>
                        <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                          {g.mean_ms.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="px-5 py-3.5 border-t border-slate-100 mt-auto text-xs text-slate-600 space-y-1">
                <div className="font-mono tabular-nums text-[11px]">
                  Tokens used: {summary.prompt_tokens_used.toLocaleString()} in +{' '}
                  {summary.completion_tokens_used.toLocaleString()} out ={' '}
                  {summary.total_tokens_used.toLocaleString()} · Saved:{' '}
                  {summary.prompt_tokens_saved.toLocaleString()} in +{' '}
                  {summary.completion_tokens_saved.toLocaleString()} out
                </div>
                <div className="text-[11px] text-slate-500">
                  Illustrative pricing: ${summary.input_rate_per_m.toFixed(2)}/1M input · $
                  {summary.output_rate_per_m.toFixed(2)}/1M output. Token source across{' '}
                  {summary.miss_count} misses: {summary.api_token_misses} API usage metadata ·{' '}
                  {summary.estimated_token_misses} estimated (~chars/4).
                </div>
              </div>
            </section>

            <section className="xl:col-span-6 bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <h2 className="text-sm font-semibold text-slate-900">
                Percentile latency by resolution tier
              </h2>
              <LatencyComparisonChart groups={summary.groups} />
            </section>
          </div>

          {/* Spot-check accuracy table */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">
                  Spot-check answer accuracy
                </h2>
                <p className="text-xs text-slate-500">
                  Sampled semantic hits (and exact hits) so you can confirm cached responses match
                  incoming intent.
                </p>
              </div>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                {summary.spot_checks.length} samples
              </span>
            </div>

            {summary.spot_checks.length === 0 ? (
              <p className="p-5 text-xs text-slate-500">No cache hits occurred in this run.</p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse min-w-[780px]">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                      <th className="py-2.5 px-4">Status</th>
                      <th className="py-2.5 px-4">Incoming prompt</th>
                      <th className="py-2.5 px-4">Matched query</th>
                      <th className="py-2.5 px-3 text-right">Score</th>
                      <th className="py-2.5 px-4">Cached answer</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 text-xs align-top">
                    {summary.spot_checks.map((row) => (
                      <tr key={row.id} className="hover:bg-slate-50/60">
                        <td className="py-3 px-4 whitespace-nowrap">
                          <StatusLabel status={row.cache_status} compact />
                        </td>
                        <td className="py-3 px-4 text-slate-900 max-w-[200px]">{row.prompt}</td>
                        <td className="py-3 px-4 font-mono text-slate-600 max-w-[200px]">
                          {row.matched_query ?? '—'}
                        </td>
                        <td className="py-3 px-3 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                          {row.similarity_score !== null ? row.similarity_score.toFixed(4) : '—'}
                        </td>
                        <td className="py-3 px-4 text-slate-700 max-w-sm leading-relaxed">
                          {row.answer}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {/* Full 120-query replay log */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-sm font-semibold text-slate-900">
                Full replay log ({filteredRows.length})
              </h2>
              <div className="flex flex-wrap items-center gap-1.5 text-xs">
                {(
                  [
                    { id: 'all', label: 'All' },
                    { id: 'hits', label: 'Hits' },
                    { id: 'exact', label: 'Exact' },
                    { id: 'semantic', label: 'Semantic' },
                    { id: 'misses', label: 'Misses' },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setLogFilter(tab.id)}
                    className={`px-2.5 py-1 rounded-md font-medium whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
                      logFilter === tab.id
                        ? 'bg-slate-900 text-white'
                        : 'text-slate-600 hover:bg-slate-100'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto max-h-[480px] overflow-y-auto">
              <table className="w-full text-left border-collapse min-w-[840px]">
                <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                  <tr>
                    <th className="py-2.5 px-3 text-right">#</th>
                    <th className="py-2.5 px-3">Hit</th>
                    <th className="py-2.5 px-3">Status</th>
                    <th className="py-2.5 px-3">Prompt</th>
                    <th className="py-2.5 px-3">Matched query</th>
                    <th className="py-2.5 px-3 text-right">Score</th>
                    <th className="py-2.5 px-3 text-right">Latency</th>
                    <th className="py-2.5 px-3 text-right">In tok</th>
                    <th className="py-2.5 px-3 text-right">Out tok</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-xs">
                  {filteredRows.map((row) => (
                    <tr key={row.id} className="hover:bg-slate-50/70">
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-400">
                        {row.id}
                      </td>
                      <td className="py-2 px-3 font-mono text-slate-700">
                        {row.cache_hit ? 'true' : 'false'}
                      </td>
                      <td className="py-2 px-3 whitespace-nowrap">
                        <StatusLabel status={row.cache_status} compact />
                      </td>
                      <td className="py-2 px-3 text-slate-900 max-w-[230px] truncate" title={row.prompt}>
                        {row.prompt}
                      </td>
                      <td
                        className="py-2 px-3 font-mono text-slate-500 max-w-[210px] truncate"
                        title={row.matched_query ?? ''}
                      >
                        {row.matched_query ?? '—'}
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-700">
                        {row.similarity_score !== null ? row.similarity_score.toFixed(4) : '—'}
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-800 whitespace-nowrap">
                        {row.latency_ms.toFixed(2)} ms
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-600">
                        {row.prompt_tokens}
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-600">
                        {row.completion_tokens}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
