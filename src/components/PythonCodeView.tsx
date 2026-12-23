import { useState } from 'react';
import { Copy, Check, Download, Terminal } from 'lucide-react';
import { PythonSourceResponse } from '../types';

interface PythonCodeViewProps {
  source: PythonSourceResponse | null;
  loading: boolean;
  error: string | null;
}

export function PythonCodeView({ source, loading, error }: PythonCodeViewProps) {
  const [copied, setCopied] = useState(false);

  async function handleCopy() {
    if (!source?.code) return;
    try {
      await navigator.clipboard.writeText(source.code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback ignored cleanly in restricted iframe contexts
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-slate-200 pb-5">
        <div className="space-y-1 max-w-2xl">
          <h2 className="text-xl font-semibold tracking-tight text-slate-900">
            Production Python Script
          </h2>
          <p className="text-sm text-slate-600">
            Self-contained <code className="font-mono text-xs text-slate-800">semantic_cache.py</code>{' '}
            using <code className="font-mono text-xs text-slate-800">google-genai</code>,{' '}
            <code className="font-mono text-xs text-slate-800">gemini-embedding-2</code> (768 dims),{' '}
            <code className="font-mono text-xs text-slate-800">gemini-3.8-flash</code>, SQLite WAL
            storage, and vectorized NumPy cosine similarity.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={handleCopy}
            disabled={!source?.code}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {copied ? (
              <Check className="w-3.5 h-3.5 text-emerald-700" aria-hidden="true" />
            ) : (
              <Copy className="w-3.5 h-3.5" aria-hidden="true" />
            )}
            <span>{copied ? 'Copied' : 'Copy script'}</span>
          </button>

          <a
            href="/api/python/download"
            download="semantic_cache.py"
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Download .py</span>
          </a>
        </div>
      </div>

      {/* Quickstart summary */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-1.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-900">
            <Terminal className="w-3.5 h-3.5 text-slate-500" aria-hidden="true" />
            <span>01. Install dependencies</span>
          </div>
          <code className="block font-mono text-xs text-slate-700 bg-slate-50 border border-slate-200/70 rounded px-2.5 py-1.5">
            pip install google-genai numpy
          </code>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-1.5">
          <div className="text-xs font-semibold text-slate-900">02. Configure environment</div>
          <code className="block font-mono text-xs text-slate-700 bg-slate-50 border border-slate-200/70 rounded px-2.5 py-1.5">
            export GEMINI_API_KEY=&quot;...&quot;
          </code>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-1.5">
          <div className="text-xs font-semibold text-slate-900">03. Execute test suite</div>
          <code className="block font-mono text-xs text-slate-700 bg-slate-50 border border-slate-200/70 rounded px-2.5 py-1.5">
            python semantic_cache.py
          </code>
        </div>
      </div>

      {/* Architecture matrix */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-200 bg-slate-50/70 text-xs font-semibold text-slate-800">
          Storage backend &amp; architecture decisions
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 divide-y md:divide-y-0 md:divide-x divide-slate-200 text-xs">
          <div className="p-4 space-y-1">
            <div className="font-semibold text-slate-900">Storage Backend</div>
            <p className="text-slate-600 leading-relaxed">
              SQLite (WAL mode) storing float32 vector BLOBs with NumPy cosine matrix math. Zero
              external services; persists across restarts.
            </p>
          </div>
          <div className="p-4 space-y-1">
            <div className="font-semibold text-slate-900">Exact-Match Fast Path</div>
            <p className="text-slate-600 leading-relaxed">
              Thread-safe hash map keyed by normalized text skips embedding and generation calls in
              sub-millisecond latency.
            </p>
          </div>
          <div className="p-4 space-y-1">
            <div className="font-semibold text-slate-900">TTL &amp; LRU Eviction</div>
            <p className="text-slate-600 leading-relaxed">
              Indexed <code className="font-mono">created_at</code> TTL pruning plus{' '}
              <code className="font-mono">last_accessed_at</code> eviction enforces{' '}
              <code className="font-mono">max_entries</code>.
            </p>
          </div>
          <div className="p-4 space-y-1">
            <div className="font-semibold text-slate-900">Edge-Case Guards</div>
            <p className="text-slate-600 leading-relaxed">
              Handles empty prompts, NaN/Inf embeddings, zero-norm vectors, dimension mismatches,
              and typed <code className="font-mono">APIError</code> exceptions.
            </p>
          </div>
        </div>
      </div>

      {/* Code block */}
      <div className="bg-slate-950 border border-slate-800 rounded-lg overflow-hidden">
        <div className="flex items-center justify-between px-4 py-2.5 border-b border-slate-800 text-xs text-slate-400 font-mono">
          <span>semantic_cache.py</span>
          <span className="tabular-nums">
            {source?.code ? `${source.code.split('\n').length} lines` : ''}
          </span>
        </div>

        {loading ? (
          <div className="p-6 text-xs text-slate-400 font-mono">Loading semantic_cache.py...</div>
        ) : error ? (
          <div className="p-6 text-xs text-red-400 font-mono">{error}</div>
        ) : (
          <pre className="p-4 overflow-x-auto text-xs leading-relaxed font-mono text-slate-100 max-h-[600px]">
            <code>{source?.code}</code>
          </pre>
        )}
      </div>
    </div>
  );
}
