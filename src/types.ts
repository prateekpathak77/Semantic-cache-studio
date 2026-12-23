export type CacheStatus = 'EXACT_HIT' | 'SEMANTIC_HIT' | 'MISS';

export type ActiveTab = 'playground' | 'tests' | 'benchmark' | 'entries' | 'python';

export interface CalibrationMetadata {
  savedAt: string;
  dataset: string;
  guardEnabled: boolean;
  precision: number;
  recall: number;
  f1: number;
  adversarialFpRate: number;
  truePositives: number;
  falsePositives: number;
  paraphraseTotal: number;
  adversarialTotal: number;
}

export interface CacheConfig {
  similarityThreshold: number;
  ttlSeconds: number;
  maxEntries: number;
  generationModel: string;
  contradictionGuard: boolean;
  calibration: CalibrationMetadata | null;
}

export interface CacheStats {
  totalRequests: number;
  exactHits: number;
  semanticHits: number;
  misses: number;
  bypasses: number;
  expiredPruned: number;
  lruEvicted: number;
  activeEntries: number;
  hitRate: number;
}

export interface CacheEntry {
  id: string;
  compositeKey: string;
  scopeKey: string;
  tenantOrUserId: string;
  modelVersion: string;
  systemPromptHash: string;
  toolStateHash: string;
  normalizedQuery: string;
  originalQuery: string;
  answer: string;
  embeddingDim: number;
  embeddingNorm: number;
  sparkline: number[];
  createdAt: number;
  lastAccessedAt: number;
  ttlSeconds: number;
  expiresAt: number;
  ttlRemainingSeconds: number;
  hitCount: number;
}

export interface CandidateComparison {
  id: string;
  normalizedQuery: string;
  score: number;
  passed: boolean;
}

export interface QueryHistoryItem {
  id: string;
  timestamp: number;
  prompt: string;
  normalizedQuery: string;
  cacheStatus: CacheStatus;
  matchedQuery: string | null;
  similarityScore: number | null;
  latencyMs: number;
  embeddingSkipped: boolean;
  bypassed: boolean;
  compositeKey: string;
  scopeKey: string;
  tenantOrUserId: string;
  modelVersion: string;
  systemPromptHash: string;
  toolStateHash: string;
  ttlSeconds: number;
  excludedOtherScopes: number;
  answer: string;
  candidates: CandidateComparison[];
  thresholdAtLookup: number;
}

export interface CacheStateResponse {
  embeddingModel: string;
  embeddingDim: number;
  storageBackend: string;
  config: CacheConfig;
  stats: CacheStats;
  entries: CacheEntry[];
  history: QueryHistoryItem[];
}

export interface QueryResponse {
  answer: string;
  cache_status: CacheStatus;
  matched_query: string | null;
  similarity_score: number | null;
  latency_ms: number;
  embedding_skipped: boolean;
  bypassed: boolean;
  composite_key: string;
  scope_key: string;
  tenant_or_user_id: string;
  model_version: string;
  system_prompt_hash: string;
  tool_state_hash: string;
  ttl_seconds: number;
  excluded_other_scopes: number;
  candidates: CandidateComparison[];
  threshold: number;
  record: QueryHistoryItem;
}

export interface PythonSourceResponse {
  filename: string;
  code: string;
  requirements: string;
}

export interface EvalPairResult {
  id: string;
  category: string;
  query_a: string;
  query_b: string;
  similarity_score: number;
  expected: 'HIT' | 'MISS';
  actual: 'HIT' | 'MISS';
  passed: boolean;
  guard_triggered: boolean;
  guard_reason: string | null;
}

export interface EvalRunResponse {
  threshold: number;
  guard_enabled: boolean;
  embedding_model: string;
  embedding_dim: number;
  total_pairs: number;
  paraphrase_total: number;
  adversarial_total: number;
  true_positives: number;
  false_negatives: number;
  true_negatives: number;
  false_positives: number;
  paraphrase_recall: number;
  adversarial_fp_rate: number;
  max_adversarial_score: number;
  min_paraphrase_score: number;
  recommended_zero_fp_threshold: number;
  newly_embedded_count: number;
  latency_ms: number;
  results: EvalPairResult[];
}

export interface SweepPoint {
  threshold: number;
  true_positives: number;
  false_negatives: number;
  true_negatives: number;
  false_positives: number;
  paraphrase_total: number;
  adversarial_total: number;
  precision: number;
  recall: number;
  f1: number;
  adversarial_fp_rate: number;
}

export interface EvalSweepResponse {
  guard_enabled: boolean;
  total_pairs: number;
  recommended_threshold: number;
  recommended_point: SweepPoint | null;
  newly_embedded_count: number;
  latency_ms: number;
  points: SweepPoint[];
}

export interface BenchmarkQueryRow {
  id: number;
  intent: string;
  prompt: string;
  cache_hit: boolean;
  cache_status: CacheStatus;
  matched_query: string | null;
  similarity_score: number | null;
  latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  saved_prompt_tokens: number;
  saved_completion_tokens: number;
  tokens_source: 'api' | 'estimated';
  answer: string;
}

export interface BenchmarkGroupSummary {
  label: string;
  count: number;
  share_pct: number;
  p50_ms: number;
  p95_ms: number;
  mean_ms: number;
}

export interface BenchmarkSummary {
  total_queries: number;
  threshold: number;
  guard_enabled: boolean;
  generation_model: string;
  hit_count: number;
  exact_hit_count: number;
  semantic_hit_count: number;
  miss_count: number;
  hit_rate: number;
  hit_p50_ms: number;
  hit_p95_ms: number;
  miss_p50_ms: number;
  miss_p95_ms: number;
  hit_p95_lt_miss_p95: boolean;
  p95_speedup: number | null;
  prompt_tokens_used: number;
  completion_tokens_used: number;
  total_tokens_used: number;
  prompt_tokens_saved: number;
  completion_tokens_saved: number;
  total_tokens_saved: number;
  baseline_tokens: number;
  token_savings_pct: number;
  est_cost_used_usd: number;
  est_cost_saved_usd: number;
  input_rate_per_m: number;
  output_rate_per_m: number;
  api_token_misses: number;
  estimated_token_misses: number;
  groups: BenchmarkGroupSummary[];
  spot_checks: BenchmarkQueryRow[];
}

export interface BenchmarkReport {
  summary: BenchmarkSummary;
  rows: BenchmarkQueryRow[];
}
