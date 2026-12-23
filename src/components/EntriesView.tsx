import { useMemo, useState } from 'react';
import { Trash2, Search, Clock } from 'lucide-react';
import { CacheEntry } from '../types';
import { Sparkline } from './Sparkline';

interface EntriesViewProps {
  entries: CacheEntry[];
  maxEntries: number;
  ttlSeconds: number;
  onDeleteEntry: (id: string) => Promise<void>;
  onPruneExpired: () => Promise<void>;
  onClearAll: () => Promise<void>;
}

function formatTtl(seconds: number): string {
  if (seconds <= 0) return 'Expired';
  if (seconds < 60) return `${seconds}s`;
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  if (m < 60) return `${m}m ${s}s`;
  const h = Math.floor(m / 60);
  const remM = m % 60;
  return `${h}h ${remM}m`;
}

export function EntriesView({
  entries,
  maxEntries,
  ttlSeconds,
  onDeleteEntry,
  onPruneExpired,
  onClearAll,
}: EntriesViewProps) {
  const [search, setSearch] = useState('');
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return entries;
    return entries.filter(
      (e) =>
        e.normalizedQuery.includes(q) ||
        e.answer.toLowerCase().includes(q) ||
        e.tenantOrUserId.toLowerCase().includes(q) ||
        e.scopeKey.toLowerCase().includes(q)
    );
  }, [entries, search]);

  async function handleDelete(id: string) {
    setDeletingId(id);
    try {
      await onDeleteEntry(id);
      if (expandedId === id) setExpandedId(null);
    } finally {
      setDeletingId(null);
    }
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-slate-200 pb-5">
        <div className="space-y-1">
          <h2 className="text-xl font-semibold tracking-tight text-slate-900">
            Cached Vector Entries
          </h2>
          <p className="text-sm text-slate-600 tabular-nums">
            {entries.length} of {maxEntries} slots occupied · TTL window {ttlSeconds}s · LRU
            eviction active
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search
              className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
              aria-hidden="true"
            />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter query or scope..."
              aria-label="Filter cached entries"
              className="pl-8 pr-3 py-1.5 text-xs bg-white border border-slate-300 rounded-md w-48 focus:border-blue-700 focus:outline-none"
            />
          </div>

          <button
            type="button"
            onClick={onPruneExpired}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Clock className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Prune expired</span>
          </button>

          <button
            type="button"
            onClick={onClearAll}
            disabled={entries.length === 0}
            className="px-3 py-1.5 text-xs font-medium text-red-700 bg-white border border-red-200 rounded-md hover:bg-red-50 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Clear cache
          </button>
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="bg-white border border-slate-200 rounded-lg p-12 text-center space-y-2">
          <h3 className="text-sm font-semibold text-slate-900">
            {entries.length === 0 ? 'Cache is currently empty' : 'No matching entries'}
          </h3>
          <p className="text-xs text-slate-500 max-w-md mx-auto">
            {entries.length === 0
              ? 'Send a prompt from the Playground or execute the 5-Case Verification Suite to populate composite keys and 768-dimensional embeddings.'
              : 'Adjust or clear the filter text to inspect all stored vectors.'}
          </p>
        </div>
      ) : (
        <div className="bg-white border border-slate-200 rounded-lg overflow-x-auto">
          <table className="w-full text-left border-collapse min-w-[820px]">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                <th className="py-2.5 px-4">Normalized query &amp; scope</th>
                <th className="py-2.5 px-4">Vector preview (768d)</th>
                <th className="py-2.5 px-4 text-right">Norm</th>
                <th className="py-2.5 px-4 text-right">Hits</th>
                <th className="py-2.5 px-4 text-right">TTL remaining</th>
                <th className="py-2.5 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-xs">
              {filtered.map((entry) => {
                const isExpanded = expandedId === entry.id;
                return (
                  <tr
                    key={entry.id}
                    className="hover:bg-slate-50/80 transition-colors align-top"
                  >
                    <td className="py-3 px-4 max-w-md">
                      <button
                        type="button"
                        onClick={() => setExpandedId(isExpanded ? null : entry.id)}
                        className="text-left font-medium text-slate-900 hover:text-blue-700 transition-colors cursor-pointer"
                      >
                        {entry.normalizedQuery}
                      </button>
                      <div className="mt-1 font-mono text-[11px] text-slate-500 break-all">
                        {entry.tenantOrUserId} · {entry.modelVersion} · sys:{entry.systemPromptHash.slice(0, 8)} · tool:{entry.toolStateHash.slice(0, 8)}
                      </div>
                      {isExpanded ? (
                        <p className="mt-2 text-xs text-slate-600 leading-relaxed whitespace-pre-wrap">
                          {entry.answer}
                        </p>
                      ) : (
                        <p className="mt-0.5 text-slate-500 truncate max-w-md">
                          {entry.answer}
                        </p>
                      )}
                    </td>
                    <td className="py-3 px-4">
                      <Sparkline values={entry.sparkline} />
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-700">
                      {entry.embeddingNorm.toFixed(4)}
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-900 font-medium">
                      {entry.hitCount}
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-600">
                      {formatTtl(entry.ttlRemainingSeconds)}
                    </td>
                    <td className="py-3 px-4 text-right">
                      <button
                        type="button"
                        onClick={() => handleDelete(entry.id)}
                        disabled={deletingId === entry.id}
                        aria-label={`Delete cache entry ${entry.normalizedQuery}`}
                        className="inline-flex items-center justify-center p-1.5 text-slate-400 hover:text-red-700 disabled:opacity-40 transition-colors cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
