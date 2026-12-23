import { FormEvent, useCallback, useEffect, useState } from 'react';
import {
  Download,
  Send,
  Loader2,
  AlertCircle,
  SlidersHorizontal,
  Trash2,
  Clock,
  RefreshCw,
} from 'lucide-react';
import {
  ActiveTab,
  CacheConfig,
  CacheStateResponse,
  PythonSourceResponse,
  QueryResponse,
  SweepPoint,
} from './types';
import { StatusLabel } from './components/StatusLabel';
import { SimilarityMeter } from './components/SimilarityMeter';
import { TestSuiteView } from './components/TestSuiteView';
import { BenchmarkView } from './components/BenchmarkView';
import { EntriesView } from './components/EntriesView';
import { PythonCodeView } from './components/PythonCodeView';

const QUICK_PROMPTS = [
  { label: 'Password reset (seed)', text: 'How do I reset my password?' },
  { label: 'Exact match variant', text: '   how do i reset my password?  ' },
  { label: 'Paraphrase', text: 'I forgot my login password, how can I change it?' },
  { label: 'Subtle billing diff', text: 'How do I reset my billing password?' },
  { label: 'Distant query', text: 'What is the boiling point of liquid nitrogen in Celsius?' },
];

const DEFAULT_SYSTEM_PROMPT =
  'Respond concisely and clearly in 2 to 4 plain sentences so cached responses stay crisp and reusable.';

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('playground');
  const [state, setState] = useState<CacheStateResponse | null>(null);
  const [prompt, setPrompt] = useState('How do I reset my password?');
  const [tenantOrUserId, setTenantOrUserId] = useState('user-alice');
  const [systemPrompt, setSystemPrompt] = useState(DEFAULT_SYSTEM_PROMPT);
  const [toolState, setToolState] = useState('');
  const [bypassCache, setBypassCache] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [bypassSubmitting, setBypassSubmitting] = useState(false);
  const [latestResult, setLatestResult] = useState<QueryResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [pythonSource, setPythonSource] = useState<PythonSourceResponse | null>(null);
  const [pythonLoading, setPythonLoading] = useState(false);
  const [pythonError, setPythonError] = useState<string | null>(null);

  // Local draft controls for smooth sliding/typing
  const [thresholdDraft, setThresholdDraft] = useState(0.90);
  const [ttlDraft, setTtlDraft] = useState('3600');
  const [maxEntriesDraft, setMaxEntriesDraft] = useState('1000');
  const [configSaving, setConfigSaving] = useState(false);
  const [configFeedback, setConfigFeedback] = useState<string | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const fetchState = useCallback(async () => {
    try {
      const res = await fetch('/api/cache/state');
      if (!res.ok) throw new Error('Unable to load cache state.');
      const data: CacheStateResponse = await res.json();
      setState(data);
      setThresholdDraft(data.config.similarityThreshold);
      setTtlDraft(String(data.config.ttlSeconds));
      setMaxEntriesDraft(String(data.config.maxEntries));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Unable to connect to backend.');
    }
  }, []);

  useEffect(() => {
    fetchState();
  }, [fetchState]);

  // Refresh TTL countdowns gently while viewing Entries
  useEffect(() => {
    if (activeTab !== 'entries') return;
    const timer = window.setInterval(() => {
      fetchState();
    }, 5000);
    return () => window.clearInterval(timer);
  }, [activeTab, fetchState]);

  useEffect(() => {
    if (activeTab !== 'python' || pythonSource) return;
    let cancelled = false;
    setPythonLoading(true);
    setPythonError(null);
    fetch('/api/python/source')
      .then(async (res) => {
        if (!res.ok) throw new Error('Failed to load semantic_cache.py');
        return res.json() as Promise<PythonSourceResponse>;
      })
      .then((data) => {
        if (!cancelled) setPythonSource(data);
      })
      .catch((err) => {
        if (!cancelled) {
          setPythonError(err instanceof Error ? err.message : 'Unable to load source.');
        }
      })
      .finally(() => {
        if (!cancelled) setPythonLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeTab, pythonSource]);

  const updateConfig = useCallback(
    async (partial: Partial<CacheConfig>, feedbackLabel?: string) => {
      setConfigSaving(true);
      setErrorMsg(null);
      try {
        const res = await fetch('/api/cache/config', {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(partial),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || 'Failed to update configuration.');
        }
        await fetchState();
        if (feedbackLabel) {
          setConfigFeedback(feedbackLabel);
          window.setTimeout(() => setConfigFeedback(null), 1800);
        }
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Failed to update configuration.');
      } finally {
        setConfigSaving(false);
      }
    },
    [fetchState]
  );

  const handleSaveCalibratedThreshold = useCallback(
    async (threshold: number, point: SweepPoint, guardEnabled: boolean) => {
      await updateConfig(
        {
          similarityThreshold: threshold,
          contradictionGuard: guardEnabled,
          calibration: {
            savedAt: new Date().toISOString(),
            dataset: 'eval_pairs.json',
            guardEnabled,
            precision: point.precision,
            recall: point.recall,
            f1: point.f1,
            adversarialFpRate: point.adversarial_fp_rate,
            truePositives: point.true_positives,
            falsePositives: point.false_positives,
            paraphraseTotal: point.paraphrase_total,
            adversarialTotal: point.adversarial_total,
          },
        },
        `Saved threshold ${threshold.toFixed(2)}`
      );
    },
    [updateConfig]
  );

  const executeQuery = useCallback(
    async (queryText: string, forceBypass = false): Promise<QueryResponse> => {
      const res = await fetch('/api/cache/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: queryText,
          bypassCache: forceBypass,
          tenantOrUserId,
          systemPrompt,
          toolState,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || `Request failed with status ${res.status}.`);
      }
      setLatestResult(data as QueryResponse);
      await fetchState();
      return data as QueryResponse;
    },
    [fetchState, tenantOrUserId, systemPrompt, toolState]
  );

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!prompt.trim()) {
      setErrorMsg('Please enter a non-empty prompt.');
      return;
    }
    setSubmitting(true);
    setErrorMsg(null);
    try {
      await executeQuery(prompt, bypassCache);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Cache lookup failed.');
    } finally {
      setSubmitting(false);
    }
  }

  async function handleBypassRefresh() {
    if (!prompt.trim()) {
      setErrorMsg('Please enter a non-empty prompt.');
      return;
    }
    setBypassSubmitting(true);
    setErrorMsg(null);
    try {
      await executeQuery(prompt, true);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Bypass cache request failed.');
    } finally {
      setBypassSubmitting(false);
    }
  }

  async function handleDeleteEntry(id: string) {
    setErrorMsg(null);
    const res = await fetch(`/api/cache/entries/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      setErrorMsg(data.error || 'Unable to delete entry.');
      return;
    }
    await fetchState();
  }

  async function handlePruneExpired() {
    setErrorMsg(null);
    const res = await fetch('/api/cache/prune', { method: 'POST' });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      setErrorMsg(data.error || 'Unable to prune expired entries.');
      return;
    }
    setConfigFeedback(`Pruned ${data.removed ?? 0} expired · ${data.evicted ?? 0} LRU`);
    window.setTimeout(() => setConfigFeedback(null), 2200);
    await fetchState();
  }

  async function handleClearAll() {
    setErrorMsg(null);
    const res = await fetch('/api/cache/clear', { method: 'POST' });
    if (!res.ok) {
      setErrorMsg('Unable to clear cache.');
      return;
    }
    setLatestResult(null);
    setConfigFeedback('Cache cleared');
    window.setTimeout(() => setConfigFeedback(null), 1800);
    await fetchState();
  }

  const stats = state?.stats;
  const activeThreshold = state?.config.similarityThreshold ?? thresholdDraft;
  const navItems: Array<{ id: ActiveTab; label: string }> = [
    { id: 'playground', label: 'Playground' },
    { id: 'tests', label: 'Test Suite' },
    { id: 'benchmark', label: 'Benchmark' },
    { id: 'entries', label: 'Entries' },
    { id: 'python', label: 'Python Code' },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Strict 3-zone top bar contract */}
      <header className="sticky top-0 z-20 h-14 px-5 lg:px-6 bg-white border-b border-slate-200 flex items-center justify-between gap-8">
        <a
          href="#playground"
          onClick={(e) => {
            e.preventDefault();
            setActiveTab('playground');
          }}
          className="font-display text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
        >
          Semantic Cache Studio
        </a>

        <nav
          aria-label="Primary sections"
          className="hidden md:flex items-center gap-6 text-sm font-medium"
        >
          {navItems.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`h-14 px-0.5 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  active
                    ? 'border-blue-700 text-slate-900'
                    : 'border-transparent text-slate-500 hover:text-slate-900'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => setSidebarOpen((v) => !v)}
            className="lg:hidden inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-slate-700 border border-slate-300 rounded-md hover:bg-slate-50 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <SlidersHorizontal className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Config</span>
          </button>

          <a
            href="/api/python/download"
            download="semantic_cache.py"
            className="inline-flex items-center gap-1.5 px-4 py-1.5 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Download .py</span>
          </a>
        </div>
      </header>

      {/* Mobile tab strip */}
      <nav
        aria-label="Mobile sections"
        className="flex md:hidden items-center gap-1 px-4 py-2 bg-white border-b border-slate-200 overflow-x-auto"
      >
        {navItems.map((item) => {
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setActiveTab(item.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap shrink-0 cursor-pointer ${
                active
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:bg-slate-100'
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>

      {/* Workspace shell: fixed sidebar + main viewport */}
      <div className="flex-1 flex flex-col lg:flex-row">
        {/* Left configuration sidebar */}
        <aside
          className={`${
            sidebarOpen ? 'block' : 'hidden'
          } lg:block w-full lg:w-[272px] shrink-0 bg-white border-b lg:border-b-0 lg:border-r border-slate-200 p-5 space-y-6`}
        >
          <div className="space-y-1">
            <h2 className="text-xs font-semibold text-slate-900">Cache Parameters</h2>
            <p className="text-xs text-slate-500">
              Changes apply immediately to subsequent lookups.
            </p>
          </div>

          {/* Similarity Threshold */}
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="similarity-threshold" className="font-medium text-slate-700">
                Similarity threshold
              </label>
              <span className="font-mono font-semibold tabular-nums text-blue-700">
                {thresholdDraft.toFixed(2)}
              </span>
            </div>
            <input
              id="similarity-threshold"
              type="range"
              min={0.7}
              max={0.99}
              step={0.01}
              value={thresholdDraft}
              onChange={(e) => setThresholdDraft(Number(e.target.value))}
              onMouseUp={() =>
                updateConfig({ similarityThreshold: thresholdDraft }, 'Threshold updated')
              }
              onTouchEnd={() =>
                updateConfig({ similarityThreshold: thresholdDraft }, 'Threshold updated')
              }
              onKeyUp={() =>
                updateConfig({ similarityThreshold: thresholdDraft }, 'Threshold updated')
              }
              className="w-full cache-slider"
            />
            <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-slate-400">
              <span>0.70 broad</span>
              <span>0.90 default</span>
              <span>0.99 strict</span>
            </div>
            {state?.config.calibration && (
              <p className="text-[11px] text-slate-600 font-mono tabular-nums pt-0.5">
                Saved · P {state.config.calibration.precision.toFixed(1)}% · R{' '}
                {state.config.calibration.recall.toFixed(1)}% · FP{' '}
                {state.config.calibration.adversarialFpRate.toFixed(1)}%
              </p>
            )}
          </div>

          {/* TTL Seconds */}
          <div className="space-y-1.5">
            <label htmlFor="ttl-seconds" className="block text-xs font-medium text-slate-700">
              TTL (seconds)
            </label>
            <div className="flex items-center gap-2">
              <input
                id="ttl-seconds"
                type="number"
                min={5}
                max={604800}
                value={ttlDraft}
                onChange={(e) => setTtlDraft(e.target.value)}
                className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md focus:border-blue-700 focus:outline-none"
              />
              <button
                type="button"
                disabled={configSaving}
                onClick={() => updateConfig({ ttlSeconds: Number(ttlDraft) }, 'TTL updated')}
                className="px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md whitespace-nowrap shrink-0 cursor-pointer"
              >
                Apply
              </button>
            </div>
            <div className="flex items-center gap-2 text-[11px] text-slate-500">
              {[60, 3600, 86400].map((val) => (
                <button
                  key={val}
                  type="button"
                  onClick={() => {
                    setTtlDraft(String(val));
                    updateConfig({ ttlSeconds: val }, `TTL set to ${val}s`);
                  }}
                  className="hover:text-blue-700 underline underline-offset-2 font-mono tabular-nums cursor-pointer"
                >
                  {val}s
                </button>
              ))}
            </div>
          </div>

          {/* Max Entries */}
          <div className="space-y-1.5">
            <label htmlFor="max-entries" className="block text-xs font-medium text-slate-700">
              Max entries (LRU cap)
            </label>
            <div className="flex items-center gap-2">
              <input
                id="max-entries"
                type="number"
                min={1}
                max={10000}
                value={maxEntriesDraft}
                onChange={(e) => setMaxEntriesDraft(e.target.value)}
                className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md focus:border-blue-700 focus:outline-none"
              />
              <button
                type="button"
                disabled={configSaving}
                onClick={() =>
                  updateConfig({ maxEntries: Number(maxEntriesDraft) }, 'Capacity updated')
                }
                className="px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md whitespace-nowrap shrink-0 cursor-pointer"
              >
                Apply
              </button>
            </div>
          </div>

          {/* Generation Model */}
          <div className="space-y-1.5">
            <label htmlFor="generation-model" className="block text-xs font-medium text-slate-700">
              Fallback generation model
            </label>
            <select
              id="generation-model"
              value={state?.config.generationModel ?? 'gemini-helium'}
              onChange={(e) => updateConfig({ generationModel: e.target.value }, 'Model updated')}
              className="w-full px-2.5 py-1.5 text-xs font-mono bg-white border border-slate-300 rounded-md focus:border-blue-700 focus:outline-none"
            >
              <option value="gemini-helium">gemini-helium (live default)</option>
              <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite</option>
              <option value="gemini-3.8-flash">gemini-3.8-flash</option>
            </select>
            <p className="text-[11px] text-slate-500 leading-relaxed">
              The exported Python script defaults directly to{' '}
              <span className="font-mono text-slate-700">gemini-3.8-flash</span>.
            </p>
          </div>

          {/* Composite Cache Key Scope Context */}
          <div className="pt-4 border-t border-slate-200 space-y-3">
            <div className="space-y-0.5">
              <h2 className="text-xs font-semibold text-slate-900">Cache Key Scope</h2>
              <p className="text-[11px] text-slate-500">
                Changing any field isolates lookups into a separate key namespace.
              </p>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="tenant-id" className="block text-xs font-medium text-slate-700">
                tenant_or_user_id
              </label>
              <input
                id="tenant-id"
                type="text"
                value={tenantOrUserId}
                onChange={(e) => setTenantOrUserId(e.target.value)}
                placeholder="user-alice"
                className="w-full px-2.5 py-1.5 text-xs font-mono bg-white border border-slate-300 rounded-md focus:border-blue-700 focus:outline-none"
              />
              <div className="flex items-center gap-2 text-[11px] text-slate-500">
                {['user-alice', 'user-bob'].map((uid) => (
                  <button
                    key={uid}
                    type="button"
                    onClick={() => setTenantOrUserId(uid)}
                    className={`underline underline-offset-2 font-mono cursor-pointer ${
                      tenantOrUserId === uid ? 'text-blue-700 font-medium' : 'hover:text-blue-700'
                    }`}
                  >
                    {uid}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="system-prompt" className="block text-xs font-medium text-slate-700">
                system_prompt
              </label>
              <textarea
                id="system-prompt"
                rows={3}
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                className="w-full px-2.5 py-1.5 text-xs bg-white border border-slate-300 rounded-md focus:border-blue-700 focus:outline-none resize-y"
              />
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-500">
                <button
                  type="button"
                  onClick={() => setSystemPrompt(DEFAULT_SYSTEM_PROMPT)}
                  className="hover:text-blue-700 underline underline-offset-2 cursor-pointer"
                >
                  Concise
                </button>
                <span aria-hidden="true" className="text-slate-300">
                  ·
                </span>
                <button
                  type="button"
                  onClick={() =>
                    setSystemPrompt(
                      'Answer as a security auditor listing account protection risks first in 2-3 sentences.'
                    )
                  }
                  className="hover:text-blue-700 underline underline-offset-2 cursor-pointer"
                >
                  Security auditor
                </button>
              </div>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="tool-state" className="block text-xs font-medium text-slate-700">
                tool_state (optional JSON/text)
              </label>
              <input
                id="tool-state"
                type="text"
                value={toolState}
                onChange={(e) => setToolState(e.target.value)}
                placeholder='{"tier":"free"}'
                className="w-full px-2.5 py-1.5 text-xs font-mono bg-white border border-slate-300 rounded-md focus:border-blue-700 focus:outline-none"
              />
            </div>
          </div>

          {/* Read-only stack info */}
          <div className="pt-4 border-t border-slate-200 space-y-2 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Embedding</span>
              <span className="font-mono text-slate-800">gemini-embedding-2</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Dimensions</span>
              <span className="font-mono tabular-nums text-slate-800">768</span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-500">Backend</span>
              <span className="font-mono text-slate-800 text-right">Float32Array</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">Expired pruned</span>
              <span className="font-mono tabular-nums text-slate-800">
                {stats?.expiredPruned ?? 0}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-500">LRU evicted</span>
              <span className="font-mono tabular-nums text-slate-800">
                {stats?.lruEvicted ?? 0}
              </span>
            </div>
          </div>

          {/* Maintenance actions */}
          <div className="pt-4 border-t border-slate-200 flex flex-col gap-2">
            <button
              type="button"
              onClick={handlePruneExpired}
              className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors cursor-pointer"
            >
              <Clock className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Prune expired entries</span>
            </button>
            <button
              type="button"
              onClick={handleClearAll}
              className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-red-700 bg-white border border-red-200 rounded-md hover:bg-red-50 transition-colors cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Clear cache &amp; history</span>
            </button>

            {configFeedback && (
              <p className="text-[11px] text-center text-blue-700 font-medium pt-1">
                {configFeedback}
              </p>
            )}
          </div>
        </aside>

        {/* Main workspace content */}
        <main className="flex-1 min-w-0 p-5 lg:p-8 space-y-6 max-w-[1200px]">
          {/* KPI summary strip */}
          <section
            aria-label="Cache telemetry summary"
            className="bg-white border border-slate-200 rounded-lg grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 divide-y sm:divide-y-0 sm:divide-x divide-slate-200"
          >
            <div className="p-4 space-y-1">
              <div className="text-xs text-slate-500">Requests</div>
              <div className="text-2xl font-display font-semibold tabular-nums text-slate-900">
                {stats?.totalRequests ?? 0}
              </div>
            </div>
            <div className="p-4 space-y-1">
              <div className="text-xs text-slate-500">Hit rate</div>
              <div className="text-2xl font-display font-semibold tabular-nums text-slate-900">
                {(stats?.hitRate ?? 0).toFixed(1)}%
              </div>
            </div>
            <div className="p-4 space-y-1">
              <div className="text-xs text-slate-500">Exact hits</div>
              <div className="text-2xl font-display font-semibold tabular-nums text-emerald-700">
                {stats?.exactHits ?? 0}
              </div>
            </div>
            <div className="p-4 space-y-1">
              <div className="text-xs text-slate-500">Semantic hits</div>
              <div className="text-2xl font-display font-semibold tabular-nums text-blue-700">
                {stats?.semanticHits ?? 0}
              </div>
            </div>
            <div className="p-4 space-y-1">
              <div className="text-xs text-slate-500">Misses</div>
              <div className="text-2xl font-display font-semibold tabular-nums text-amber-700">
                {stats?.misses ?? 0}
              </div>
            </div>
            <div className="p-4 space-y-1">
              <div className="text-xs text-slate-500">Active entries</div>
              <div className="text-2xl font-display font-semibold tabular-nums text-slate-900">
                {stats?.activeEntries ?? 0}
                <span className="text-xs font-normal text-slate-400">
                  {' '}
                  / {state?.config.maxEntries ?? 1000}
                </span>
              </div>
            </div>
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

          {activeTab === 'playground' && (
            <div className="space-y-6">
              {/* Query composer */}
              <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                <div className="space-y-1">
                  <h1 className="text-xl font-semibold tracking-tight text-slate-900">
                    Test semantic cache lookup
                  </h1>
                  <p className="text-sm text-slate-600">
                    Identical normalized prompts resolve from the O(1) exact-match map without
                    calling the embedding model. Novel phrasing compares 768-dim{' '}
                    <code className="font-mono text-xs text-slate-800">gemini-embedding-2</code>{' '}
                    vectors against cached entries.
                  </p>
                </div>

                <form onSubmit={handleSubmit} className="space-y-3">
                  <div className="flex flex-col sm:flex-row gap-2.5">
                    <label htmlFor="cache-prompt-input" className="sr-only">
                      Query prompt
                    </label>
                    <input
                      id="cache-prompt-input"
                      type="text"
                      value={prompt}
                      onChange={(e) => setPrompt(e.target.value)}
                      placeholder="Ask a question to test exact hit, semantic hit, or miss..."
                      className="flex-1 px-3.5 py-2.5 text-sm bg-white border border-slate-300 rounded-md focus:border-blue-700 focus:outline-none"
                    />
                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        type="submit"
                        disabled={submitting || bypassSubmitting}
                        className="inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        {submitting ? (
                          <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
                        ) : (
                          <Send className="w-4 h-4" aria-hidden="true" />
                        )}
                        <span>{submitting ? 'Querying...' : 'Send query'}</span>
                      </button>

                      <button
                        type="button"
                        onClick={handleBypassRefresh}
                        disabled={submitting || bypassSubmitting}
                        className="inline-flex items-center justify-center gap-1.5 px-4 py-2.5 text-sm font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        {bypassSubmitting ? (
                          <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
                        ) : (
                          <RefreshCw className="w-4 h-4" aria-hidden="true" />
                        )}
                        <span>{bypassSubmitting ? 'Refreshing...' : 'Refresh / Bypass Cache'}</span>
                      </button>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-xs text-slate-500">
                      <span>Quick fill:</span>
                      {QUICK_PROMPTS.map((qp, idx) => (
                        <span key={qp.label} className="inline-flex items-center gap-3">
                          <button
                            type="button"
                            onClick={() => setPrompt(qp.text)}
                            className="text-slate-700 hover:text-blue-700 underline underline-offset-2 cursor-pointer"
                          >
                            {qp.label}
                          </button>
                          {idx < QUICK_PROMPTS.length - 1 && (
                            <span aria-hidden="true" className="text-slate-300">
                              ·
                            </span>
                          )}
                        </span>
                      ))}
                    </div>

                    <label className="inline-flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none whitespace-nowrap shrink-0">
                      <input
                        type="checkbox"
                        checked={bypassCache}
                        onChange={(e) => setBypassCache(e.target.checked)}
                        className="w-3.5 h-3.5 accent-blue-700 rounded cursor-pointer"
                      />
                      <span>Always bypass cache on send</span>
                    </label>
                  </div>
                </form>
              </section>

              {/* Latest observability response + cosine comparison */}
              {latestResult ? (
                <section className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
                  <div className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100">
                      <div className="flex items-center gap-2.5">
                        <StatusLabel status={latestResult.cache_status} />
                        {latestResult.bypassed && (
                          <>
                            <span aria-hidden="true" className="text-slate-300">
                              ·
                            </span>
                            <span className="font-mono text-xs text-slate-600">
                              bypassed
                            </span>
                          </>
                        )}
                      </div>
                      <div className="flex items-center gap-2.5 text-xs font-mono tabular-nums text-slate-500">
                        <span>{latestResult.latency_ms.toFixed(2)} ms</span>
                        <span aria-hidden="true" className="text-slate-300">
                          ·
                        </span>
                        <span>
                          {latestResult.embedding_skipped
                            ? 'Embedding skipped'
                            : 'Embedded (768d)'}
                        </span>
                      </div>
                    </div>

                    <div className="space-y-1.5">
                      <div className="text-xs font-medium text-slate-500">Response</div>
                      <p className="text-sm text-slate-900 leading-relaxed whitespace-pre-wrap">
                        {latestResult.answer}
                      </p>
                    </div>

                    <dl className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-3 border-t border-slate-100 text-xs">
                      <div className="space-y-0.5">
                        <dt className="text-slate-500">matched_query</dt>
                        <dd className="font-mono text-slate-900 break-words">
                          {latestResult.matched_query ?? 'null'}
                        </dd>
                      </div>
                      <div className="space-y-0.5">
                        <dt className="text-slate-500">similarity_score</dt>
                        <dd className="font-mono tabular-nums text-slate-900">
                          {latestResult.similarity_score !== null
                            ? latestResult.similarity_score.toFixed(6)
                            : 'null'}
                        </dd>
                      </div>
                      <div className="space-y-0.5">
                        <dt className="text-slate-500">ttl_seconds</dt>
                        <dd className="font-mono tabular-nums text-slate-900">
                          {latestResult.ttl_seconds}s
                        </dd>
                      </div>
                      <div className="space-y-0.5 sm:col-span-3">
                        <dt className="text-slate-500">scope_key (composite)</dt>
                        <dd className="font-mono text-[11px] text-slate-800 break-all bg-slate-50 border border-slate-200/80 rounded px-2 py-1">
                          {latestResult.scope_key}
                        </dd>
                        {latestResult.excluded_other_scopes > 0 && (
                          <p className="text-[11px] text-slate-500 pt-0.5">
                            {latestResult.excluded_other_scopes}{' '}
                            {latestResult.excluded_other_scopes === 1 ? 'entry' : 'entries'} from
                            other scopes excluded from this lookup.
                          </p>
                        )}
                      </div>
                    </dl>
                  </div>

                  <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-5 space-y-3">
                    <h2 className="text-sm font-semibold text-slate-900">
                      Candidate similarity vs. threshold
                    </h2>
                    <SimilarityMeter
                      candidates={latestResult.candidates}
                      threshold={latestResult.threshold}
                      currentLiveThreshold={activeThreshold}
                    />
                  </div>
                </section>
              ) : (
                <section className="bg-white border border-slate-200 rounded-lg p-6 text-sm text-slate-600">
                  Submit your first query above, or open{' '}
                  <button
                    type="button"
                    onClick={() => setActiveTab('tests')}
                    className="font-medium text-blue-700 hover:underline cursor-pointer"
                  >
                    Test Suite
                  </button>{' '}
                  to run all five verification cases in sequence.
                </section>
              )}

              {/* Recent lookup history */}
              <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-slate-900">Recent lookup log</h2>
                  <span className="text-xs font-mono tabular-nums text-slate-500">
                    {state?.history.length ?? 0} events
                  </span>
                </div>

                {!state?.history.length ? (
                  <p className="p-5 text-xs text-slate-500">
                    No lookups recorded yet in this session.
                  </p>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left border-collapse min-w-[680px]">
                      <thead>
                        <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                          <th className="py-2.5 px-4">Status</th>
                          <th className="py-2.5 px-4">Prompt</th>
                          <th className="py-2.5 px-4">Matched query</th>
                          <th className="py-2.5 px-4 text-right">Score</th>
                          <th className="py-2.5 px-4 text-right">Latency</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 text-xs">
                        {state.history.map((item) => (
                          <tr
                            key={item.id}
                            onClick={() =>
                              setLatestResult({
                                answer: item.answer,
                                cache_status: item.cacheStatus,
                                matched_query: item.matchedQuery,
                                similarity_score: item.similarityScore,
                                latency_ms: item.latencyMs,
                                embedding_skipped: item.embeddingSkipped,
                                bypassed: item.bypassed,
                                composite_key: item.compositeKey,
                                scope_key: item.scopeKey,
                                tenant_or_user_id: item.tenantOrUserId,
                                model_version: item.modelVersion,
                                system_prompt_hash: item.systemPromptHash,
                                tool_state_hash: item.toolStateHash,
                                ttl_seconds: item.ttlSeconds,
                                excluded_other_scopes: item.excludedOtherScopes,
                                candidates: item.candidates,
                                threshold: item.thresholdAtLookup,
                                record: item,
                              })
                            }
                            className="hover:bg-slate-50 cursor-pointer transition-colors"
                          >
                            <td className="py-2.5 px-4">
                              <div className="flex items-center gap-1.5">
                                <StatusLabel status={item.cacheStatus} compact />
                                {item.bypassed && (
                                  <span className="text-[11px] font-mono text-slate-400">
                                    (bypass)
                                  </span>
                                )}
                              </div>
                            </td>
                            <td className="py-2.5 px-4 text-slate-900 max-w-xs">
                              <div className="truncate">{item.prompt}</div>
                              <div className="font-mono text-[11px] text-slate-400 truncate">
                                {item.tenantOrUserId} · sys:{item.systemPromptHash.slice(0, 8)} · tool:{item.toolStateHash.slice(0, 8)}
                              </div>
                            </td>
                            <td className="py-2.5 px-4 font-mono text-slate-500 max-w-xs truncate">
                              {item.matchedQuery ?? '—'}
                            </td>
                            <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                              {item.similarityScore !== null
                                ? item.similarityScore.toFixed(4)
                                : '—'}
                            </td>
                            <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                              {item.latencyMs.toFixed(2)} ms
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>
            </div>
          )}

          {activeTab === 'tests' && (
            <TestSuiteView
              similarityThreshold={activeThreshold}
              contradictionGuard={state?.config.contradictionGuard ?? true}
              savedCalibration={state?.config.calibration ?? null}
              onToggleGuard={(enabled) =>
                updateConfig(
                  { contradictionGuard: enabled },
                  enabled ? 'Contradiction guard enabled' : 'Cosine-only mode'
                )
              }
              onSaveCalibratedThreshold={handleSaveCalibratedThreshold}
              onRunQuery={executeQuery}
              onResetCache={handleClearAll}
            />
          )}

          {activeTab === 'benchmark' && (
            <BenchmarkView
              similarityThreshold={activeThreshold}
              contradictionGuard={state?.config.contradictionGuard ?? true}
              generationModel={state?.config.generationModel ?? 'gemini-helium'}
            />
          )}

          {activeTab === 'entries' && (
            <EntriesView
              entries={state?.entries ?? []}
              maxEntries={state?.config.maxEntries ?? 1000}
              ttlSeconds={state?.config.ttlSeconds ?? 3600}
              onDeleteEntry={handleDeleteEntry}
              onPruneExpired={handlePruneExpired}
              onClearAll={handleClearAll}
            />
          )}

          {activeTab === 'python' && (
            <PythonCodeView
              source={pythonSource}
              loading={pythonLoading}
              error={pythonError}
            />
          )}
        </main>
      </div>
    </div>
  );
}
