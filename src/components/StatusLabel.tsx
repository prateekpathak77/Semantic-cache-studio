import { CheckCircle2, Layers, Sparkles } from 'lucide-react';
import { CacheStatus } from '../types';

interface StatusLabelProps {
  status: CacheStatus;
  compact?: boolean;
}

export function StatusLabel({ status, compact = false }: StatusLabelProps) {
  if (status === 'EXACT_HIT') {
    return (
      <span className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold text-emerald-700 whitespace-nowrap shrink-0">
        <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
        <span>{compact ? 'EXACT' : 'EXACT_HIT'}</span>
      </span>
    );
  }

  if (status === 'SEMANTIC_HIT') {
    return (
      <span className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold text-blue-700 whitespace-nowrap shrink-0">
        <Layers className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
        <span>{compact ? 'SEMANTIC' : 'SEMANTIC_HIT'}</span>
      </span>
    );
  }

  return (
    <span className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold text-amber-700 whitespace-nowrap shrink-0">
      <Sparkles className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
      <span>MISS</span>
    </span>
  );
}
