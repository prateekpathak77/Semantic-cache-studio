import { useState } from 'react';
import { Play, RotateCcw, Loader2, AlertCircle } from 'lucide-react';
import { CalibrationMetadata, QueryResponse, SweepPoint } from '../types';
import { StatusLabel } from './StatusLabel';
import { EvalSuiteView } from './EvalSuiteView';

interface TestSuiteViewProps {
  similarityThreshold: number;
  contradictionGuard: boolean;
  savedCalibration: CalibrationMetadata | null;
  onToggleGuard: (enabled: boolean) => void;
  onSaveCalibratedThreshold: (threshold: number, point: SweepPoint, guardEnabled: boolean) => Promise<void>;
  onRunQuery: (prompt: string) => Promise<QueryResponse>;
  onResetCache: () => Promise<void>;
}

interface TestCaseDefinition {
  id: string;
  step: number;
  title: string;
  prompt: string;
  expected: string;
  notes: string;
}

interface TestCaseResult {
  response: QueryResponse | null;
  error: string | null;
  running: boolean;
}

const SUITE_CASES: TestCaseDefinition[] = [
  {
    id: 'case-1',
    step: 1,
    title: 'Initial cache miss',
    prompt: 'How do I reset my password?',
    expected: 'MISS',
    notes: 'Cold cache lookup. Calls gemini-embedding-2 (768 dims) and fallback generation model, then persists the vector and response.',
  },
  {
    id: 'case-2',
    step: 2,
    title: 'Exact-match fast path',
    prompt: '   how do i reset my password?  ',
    expected: 'EXACT_HIT',
    notes: 'Normalized via strip().lower() and matched in the O(1) hash map, bypassing both embedding and generation API calls.',
  },
  {
    id: 'case-3',
    step: 3,
    title: 'Paraphrased semantic hit',
    prompt: 'I forgot my login password, how can I change it?',
    expected: 'SEMANTIC_HIT',
    notes: 'Misses exact hash map, embeds the prompt, and matches the stored password-reset entry when cosine similarity meets the threshold.',
  },
  {
    id: 'case-4',
    step: 4,
    title: 'Semantically distant query',
    prompt: 'What is the boiling point of liquid nitrogen in Celsius?',
    expected: 'MISS',
    notes: 'Unrelated domain produces a low cosine score well below similarity_threshold and safely triggers a fresh generation.',
  },
  {
    id: 'case-5',
    step: 5,
    title: 'Subtle-difference sensitivity',
    prompt: 'How do I reset my billing password?',
    expected: 'MISS (high precision)',
    notes: 'Shares heavy lexical overlap ("reset my ... password"). Lower thresholds risk a false-positive hit against the general login answer; raise similarity_threshold to 0.93–0.96 or enable the contradiction guard for billing/auth workflows.',
  },
];

export function TestSuiteView({
  similarityThreshold,
  contradictionGuard,
  savedCalibration,
  onToggleGuard,
  onSaveCalibratedThreshold,
  onRunQuery,
  onResetCache,
}: TestSuiteViewProps) {
  const [mode, setMode] = useState<'eval' | 'flow'>('eval');
  const [results, setResults] = useState<Record<string, TestCaseResult>>({});
  const [runningSuite, setRunningSuite] = useState(false);
  const [suiteError, setSuiteError] = useState<string | null>(null);

  async function runSingle(tc: TestCaseDefinition) {
    setSuiteError(null);
    setResults((prev) => ({
      ...prev,
      [tc.id]: { response: null, error: null, running: true },
    }));
    try {
      const response = await onRunQuery(tc.prompt);
      setResults((prev) => ({
        ...prev,
        [tc.id]: { response, error: null, running: false },
      }));
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Request failed.';
      setResults((prev) => ({
        ...prev,
        [tc.id]: { response: null, error: message, running: false },
      }));
    }
  }

  async function runAll() {
    setSuiteError(null);
    setRunningSuite(true);
    setResults({});

    try {
      // Clear first so Scenario 1 reliably executes as a cold MISS
      await onResetCache();

      for (const tc of SUITE_CASES) {
        setResults((prev) => ({
          ...prev,
          [tc.id]: { response: null, error: null, running: true },
        }));
        try {
          const response = await onRunQuery(tc.prompt);
          setResults((prev) => ({
            ...prev,
            [tc.id]: { response, error: null, running: false },
          }));
        } catch (err) {
          const message = err instanceof Error ? err.message : 'Request failed.';
          setResults((prev) => ({
            ...prev,
            [tc.id]: { response: null, error: message, running: false },
          }));
          setSuiteError(`Suite stopped on step ${tc.step}: ${message}`);
          break;
        }
      }
    } catch (err) {
      setSuiteError(err instanceof Error ? err.message : 'Failed to reset cache before suite.');
    } finally {
      setRunningSuite(false);
    }
  }

  const case5 = results['case-5']?.response;

  const switcher = (
    <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-md">
      <button
        type="button"
        onClick={() => setMode('eval')}
        className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
          mode === 'eval'
            ? 'bg-white text-slate-900 shadow-sm'
            : 'text-slate-600 hover:text-slate-900'
        }`}
      >
        Paraphrase vs. Contradiction (32 pairs)
      </button>
      <button
        type="button"
        onClick={() => setMode('flow')}
        className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
          mode === 'flow'
            ? 'bg-white text-slate-900 shadow-sm'
            : 'text-slate-600 hover:text-slate-900'
        }`}
      >
        5-Case Live Flow
      </button>
    </div>
  );

  if (mode === 'eval') {
    return (
      <div className="space-y-6">
        {switcher}
        <EvalSuiteView
          similarityThreshold={similarityThreshold}
          contradictionGuard={contradictionGuard}
          savedCalibration={savedCalibration}
          onToggleGuard={onToggleGuard}
          onSaveCalibratedThreshold={onSaveCalibratedThreshold}
        />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {switcher}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-slate-200 pb-5">
        <div className="space-y-1 max-w-2xl">
          <h2 className="text-xl font-semibold tracking-tight text-slate-900">
            5-Case Verification Suite
          </h2>
          <p className="text-sm text-slate-600">
            Mirrors the <code className="font-mono text-xs text-slate-800">__main__</code> test
            sequence inside <code className="font-mono text-xs text-slate-800">semantic_cache.py</code>{' '}
            against the live Gemini embedding and generation backend at threshold{' '}
            <span className="font-mono tabular-nums text-slate-900">
              {similarityThreshold.toFixed(2)}
            </span>
            .
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => {
              setResults({});
              setSuiteError(null);
            }}
            disabled={runningSuite}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Reset results</span>
          </button>
          <button
            type="button"
            onClick={runAll}
            disabled={runningSuite}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {runningSuite ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
            )}
            <span>{runningSuite ? 'Running suite...' : 'Clear cache & run all 5'}</span>
          </button>
        </div>
      </div>

      {suiteError && (
        <div
          role="alert"
          className="flex items-start gap-2.5 p-4 bg-red-50 border border-red-200 rounded-md text-sm text-red-800"
        >
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          <span>{suiteError}</span>
        </div>
      )}

      <div className="bg-white border border-slate-200 rounded-lg divide-y divide-slate-200 overflow-hidden">
        {SUITE_CASES.map((tc) => {
          const entry = results[tc.id];
          const res = entry?.response;
          const isSubtleFalsePositive =
            tc.id === 'case-5' && res && res.cache_status === 'SEMANTIC_HIT';

          return (
            <div key={tc.id} className="p-5 space-y-3">
              <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-4">
                <div className="space-y-1.5 min-w-0">
                  <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                    <span className="font-mono text-xs text-slate-400 tabular-nums">
                      0{tc.step}
                    </span>
                    <h3 className="text-sm font-semibold text-slate-900">{tc.title}</h3>
                    <span aria-hidden="true" className="text-slate-300">
                      ·
                    </span>
                    <span className="text-xs text-slate-500">
                      Expected: <span className="font-mono text-slate-700">{tc.expected}</span>
                    </span>
                  </div>

                  <p className="font-mono text-xs text-slate-800 bg-slate-50 border border-slate-200/80 rounded px-2.5 py-1.5 inline-block max-w-full break-all">
                    {JSON.stringify(tc.prompt)}
                  </p>
                  <p className="text-xs text-slate-600 leading-relaxed max-w-3xl">{tc.notes}</p>
                </div>

                <div className="flex items-center gap-4 shrink-0">
                  {entry?.running ? (
                    <span className="inline-flex items-center gap-1.5 text-xs text-slate-500 whitespace-nowrap">
                      <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
                      <span>Executing...</span>
                    </span>
                  ) : res ? (
                    <StatusLabel status={res.cache_status} />
                  ) : null}

                  <button
                    type="button"
                    onClick={() => runSingle(tc)}
                    disabled={runningSuite || entry?.running}
                    className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    Run step
                  </button>
                </div>
              </div>

              {entry?.error && (
                <p className="text-xs text-red-700 font-medium">{entry.error}</p>
              )}

              {res && (
                <div className="pt-2 space-y-2 border-t border-slate-100">
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs font-mono tabular-nums text-slate-600">
                    <span>
                      similarity_score:{' '}
                      <strong className="text-slate-900">
                        {res.similarity_score !== null ? res.similarity_score.toFixed(4) : 'N/A'}
                      </strong>
                    </span>
                    <span aria-hidden="true" className="text-slate-300">
                      ·
                    </span>
                    <span>
                      latency_ms:{' '}
                      <strong className="text-slate-900">{res.latency_ms.toFixed(2)} ms</strong>
                    </span>
                    <span aria-hidden="true" className="text-slate-300">
                      ·
                    </span>
                    <span>
                      matched_query:{' '}
                      <strong className="text-slate-900">
                        {res.matched_query ? `"${res.matched_query}"` : 'null'}
                      </strong>
                    </span>
                    {res.embedding_skipped && (
                      <>
                        <span aria-hidden="true" className="text-slate-300">
                          ·
                        </span>
                        <span className="text-emerald-700 font-sans font-medium">
                          Embedding API skipped
                        </span>
                      </>
                    )}
                  </div>

                  <p className="text-sm text-slate-700 leading-relaxed max-w-4xl">{res.answer}</p>

                  {isSubtleFalsePositive && (
                    <p className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded px-3 py-2">
                      False-positive warning: this query matched &ldquo;{res.matched_query}&rdquo;
                      with score {res.similarity_score?.toFixed(4)} at threshold{' '}
                      {res.threshold.toFixed(2)}. Raise <span className="font-mono">similarity_threshold</span>{' '}
                      in the sidebar above {res.similarity_score?.toFixed(2)} (for example{' '}
                      <span className="font-mono">0.94–0.96</span>) and re-run to isolate billing
                      credentials from standard login resets.
                    </p>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {case5 && case5.cache_status === 'MISS' && case5.similarity_score !== null && (
        <div className="p-4 bg-white border border-slate-200 rounded-lg text-xs text-slate-700 leading-relaxed">
          <strong className="text-slate-900">Threshold calibration summary:</strong> Step 5 scored{' '}
          <span className="font-mono tabular-nums text-slate-900">
            {case5.similarity_score.toFixed(4)}
          </span>{' '}
          against the closest cached prompt, staying below the active threshold of{' '}
          <span className="font-mono tabular-nums text-slate-900">
            {case5.threshold.toFixed(2)}
          </span>{' '}
          and correctly triggering a separate <span className="font-mono">MISS</span>. For
          production auth or billing routes, pairing a tighter threshold (0.93–0.96) with a
          lightweight domain/intent filter prevents silent answer cross-talk.
        </div>
      )}
    </div>
  );
}
