import crypto from 'crypto';
import dotenv from 'dotenv';
import express, { Request, Response } from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const EMBEDDING_MODEL = 'gemini-embedding-2';
const EMBEDDING_DIM = 768;
const DEFAULT_GENERATION_MODEL = 'gemini-helium';

type CacheStatus = 'EXACT_HIT' | 'SEMANTIC_HIT' | 'MISS';

interface CalibrationMetadata {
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

interface CacheConfig {
  similarityThreshold: number;
  ttlSeconds: number;
  maxEntries: number;
  generationModel: string;
  contradictionGuard: boolean;
  calibration: CalibrationMetadata | null;
}

const DEFAULT_SYSTEM_PROMPT =
  'Respond concisely and clearly in 2 to 4 plain sentences so cached responses stay crisp and reusable.';
const DEFAULT_TENANT_ID = 'user-default';
const DEFAULT_TOOL_STATE = '';

interface CacheScope {
  tenantOrUserId: string;
  modelVersion: string;
  systemPrompt: string;
  systemPromptHash: string;
  toolState: string;
  toolStateHash: string;
  scopeKey: string;
}

interface InternalCacheEntry {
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
  embedding: Float32Array;
  embeddingNorm: number;
  sparkline: number[];
  createdAt: number; // ms epoch
  lastAccessedAt: number; // ms epoch
  ttlSeconds: number;
  promptTokens: number;
  completionTokens: number;
  tokensSource: 'api' | 'estimated';
  hitCount: number;
}

interface CandidateComparison {
  id: string;
  normalizedQuery: string;
  score: number;
  passed: boolean;
}

interface QueryHistoryItem {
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

const CONFIG_FILE_PATH = path.resolve(__dirname, 'cache_config.json');

const DEFAULT_CONFIG: CacheConfig = {
  similarityThreshold: 0.90,
  ttlSeconds: 3600,
  maxEntries: 1000,
  generationModel: DEFAULT_GENERATION_MODEL,
  contradictionGuard: true,
  calibration: null,
};

function loadConfigFromDisk(): CacheConfig {
  try {
    if (!fs.existsSync(CONFIG_FILE_PATH)) {
      return { ...DEFAULT_CONFIG };
    }
    const raw = JSON.parse(fs.readFileSync(CONFIG_FILE_PATH, 'utf-8')) as Partial<CacheConfig>;
    const threshold =
      typeof raw.similarityThreshold === 'number' &&
      Number.isFinite(raw.similarityThreshold) &&
      raw.similarityThreshold > 0 &&
      raw.similarityThreshold <= 1
        ? Number(raw.similarityThreshold.toFixed(2))
        : DEFAULT_CONFIG.similarityThreshold;
    const ttl =
      typeof raw.ttlSeconds === 'number' &&
      Number.isFinite(raw.ttlSeconds) &&
      raw.ttlSeconds >= 5 &&
      raw.ttlSeconds <= 604800
        ? Math.round(raw.ttlSeconds)
        : DEFAULT_CONFIG.ttlSeconds;
    const maxEntries =
      typeof raw.maxEntries === 'number' &&
      Number.isFinite(raw.maxEntries) &&
      raw.maxEntries >= 1 &&
      raw.maxEntries <= 10000
        ? Math.round(raw.maxEntries)
        : DEFAULT_CONFIG.maxEntries;
    const allowedModels = ['gemini-helium', 'gemini-3.5-flash-lite', 'gemini-3.8-flash'];
    const generationModel =
      typeof raw.generationModel === 'string' && allowedModels.includes(raw.generationModel)
        ? raw.generationModel
        : DEFAULT_CONFIG.generationModel;
    const contradictionGuard =
      typeof raw.contradictionGuard === 'boolean'
        ? raw.contradictionGuard
        : DEFAULT_CONFIG.contradictionGuard;

    return {
      similarityThreshold: threshold,
      ttlSeconds: ttl,
      maxEntries,
      generationModel,
      contradictionGuard,
      calibration: raw.calibration ?? null,
    };
  } catch {
    return { ...DEFAULT_CONFIG };
  }
}

function saveConfigToDisk(config: CacheConfig): void {
  fs.writeFileSync(CONFIG_FILE_PATH, JSON.stringify(config, null, 2) + '\n', 'utf-8');
}

let cacheConfig: CacheConfig = loadConfigFromDisk();

// Tier 1 exact-match hash map: normalizedQuery -> InternalCacheEntry
const exactMap = new Map<string, InternalCacheEntry>();
// Memoized normalized text embeddings for fast threshold sweeping in eval runs
const evalEmbeddingMemo = new Map<string, Float32Array>();
// History log for workbench observability
const queryHistory: QueryHistoryItem[] = [];
const MAX_HISTORY = 50;

let stats = {
  totalRequests: 0,
  exactHits: 0,
  semanticHits: 0,
  misses: 0,
  bypasses: 0,
  expiredPruned: 0,
  lruEvicted: 0,
};

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured in the server environment.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

function normalizePrompt(prompt: string): string {
  return prompt.trim().toLowerCase().replace(/\s+/g, ' ');
}

function sha256Hex(value: string): string {
  return crypto.createHash('sha256').update(value, 'utf8').digest('hex');
}

function canonicalizeToolState(raw: unknown): string {
  if (raw === undefined || raw === null) return '';
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (!trimmed) return '';
    try {
      const parsed = JSON.parse(trimmed);
      return JSON.stringify(sortJsonKeys(parsed));
    } catch {
      return trimmed;
    }
  }
  return JSON.stringify(sortJsonKeys(raw));
}

function sortJsonKeys(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(sortJsonKeys);
  }
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(value as Record<string, unknown>).sort()) {
      out[key] = sortJsonKeys((value as Record<string, unknown>)[key]);
    }
    return out;
  }
  return value;
}

function buildCacheScope(params: {
  tenantOrUserId?: unknown;
  modelVersion: string;
  systemPrompt?: unknown;
  toolState?: unknown;
}): CacheScope {
  const tenantRaw =
    typeof params.tenantOrUserId === 'string' && params.tenantOrUserId.trim()
      ? params.tenantOrUserId.trim().slice(0, 128)
      : DEFAULT_TENANT_ID;
  const sysPrompt =
    typeof params.systemPrompt === 'string' && params.systemPrompt.trim()
      ? params.systemPrompt.trim().slice(0, 4000)
      : DEFAULT_SYSTEM_PROMPT;
  const toolCanonical = canonicalizeToolState(params.toolState).slice(0, 4000);

  const systemPromptHash = sha256Hex(sysPrompt).slice(0, 16);
  const toolStateHash = sha256Hex(toolCanonical).slice(0, 16);
  const scopeKey = `${tenantRaw}|${params.modelVersion}|sys:${systemPromptHash}|tool:${toolStateHash}`;

  return {
    tenantOrUserId: tenantRaw,
    modelVersion: params.modelVersion,
    systemPrompt: sysPrompt,
    systemPromptHash,
    toolState: toolCanonical,
    toolStateHash,
    scopeKey,
  };
}

const CONFLICT_GROUPS: Array<{ label: string; left: Set<string>; right: Set<string> }> = [
  {
    label: 'polarity_toggle',
    left: new Set(['enable', 'enabled', 'activate', 'on']),
    right: new Set(['disable', 'disabled', 'deactivate', 'off']),
  },
  {
    label: 'access_policy',
    left: new Set(['allow', 'permit', 'grant']),
    right: new Set(['block', 'deny', 'revoke']),
  },
  {
    label: 'inclusion',
    left: new Set(['include', 'with', 'add']),
    right: new Set(['exclude', 'without', 'remove']),
  },
  {
    label: 'visibility',
    left: new Set(['public']),
    right: new Set(['private']),
  },
  {
    label: 'direction',
    left: new Set(['increase', 'raise', 'upgrade', 'before']),
    right: new Set(['decrease', 'lower', 'downgrade', 'after']),
  },
  {
    label: 'lifecycle',
    left: new Set(['delete', 'drop']),
    right: new Set(['restore', 'recover']),
  },
  {
    label: 'role_scope',
    left: new Set(['admin', 'owner', 'superuser']),
    right: new Set(['guest', 'viewer', 'readonly']),
  },
  {
    label: 'access_mode',
    left: new Set(['read-only', 'readonly']),
    right: new Set(['write', 'read-write']),
  },
  {
    label: 'environment',
    left: new Set(['production', 'prod']),
    right: new Set(['staging', 'dev', 'development', 'sandbox']),
  },
  {
    label: 'auth_domain',
    left: new Set(['login']),
    right: new Set(['billing']),
  },
  {
    label: 'payment_direction',
    left: new Set(['refund']),
    right: new Set(['charge']),
  },
  {
    label: 'negation',
    left: new Set(['not', 'cannot', 'never', 'no']),
    right: new Set([]),
  },
];

function detectContradiction(a: string, b: string): string | null {
  const la = a.toLowerCase();
  const lb = b.toLowerCase();
  const tokensA = new Set(la.match(/[a-z0-9-]+/g) ?? []);
  const tokensB = new Set(lb.match(/[a-z0-9-]+/g) ?? []);

  for (const group of CONFLICT_GROUPS) {
    if (group.right.size === 0) {
      const negA = Array.from(tokensA).filter((t) => group.left.has(t));
      const negB = Array.from(tokensB).filter((t) => group.left.has(t));
      const keyA = negA.sort().join(',');
      const keyB = negB.sort().join(',');
      if (keyA !== keyB) {
        return `${group.label}: ${negA[0] ?? 'affirmative'} vs ${negB[0] ?? 'affirmative'}`;
      }
      continue;
    }

    const aLeft = Array.from(tokensA).filter((t) => group.left.has(t));
    const aRight = Array.from(tokensA).filter((t) => group.right.has(t));
    const bLeft = Array.from(tokensB).filter((t) => group.left.has(t));
    const bRight = Array.from(tokensB).filter((t) => group.right.has(t));

    if (
      (aLeft.length > 0 && bRight.length > 0 && !(aRight.length > 0 && bLeft.length > 0)) ||
      (aRight.length > 0 && bLeft.length > 0 && !(aLeft.length > 0 && bRight.length > 0))
    ) {
      const wordA = aLeft[0] ?? aRight[0];
      const wordB = bLeft[0] ?? bRight[0];
      return `${group.label}: ${wordA} vs ${wordB}`;
    }
  }

  const serviceA = la.match(/\bservice\s+([a-z0-9_-]+)\b/)?.[1];
  const serviceB = lb.match(/\bservice\s+([a-z0-9_-]+)\b/)?.[1];
  if (serviceA && serviceB && serviceA !== serviceB) {
    return `entity_id: service ${serviceA} vs service ${serviceB}`;
  }

  return null;
}

function isEntryExpired(entry: InternalCacheEntry, nowMs: number): boolean {
  return nowMs > entry.createdAt + entry.ttlSeconds * 1000;
}

function computeNorm(vec: Float32Array): number {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i];
    if (!Number.isFinite(v)) {
      return 0;
    }
    sumSq += v * v;
  }
  return Math.sqrt(sumSq);
}

function cosineSimilarity(a: Float32Array, aNorm: number, b: Float32Array, bNorm: number): number {
  if (aNorm === 0 || bNorm === 0 || a.length !== b.length) {
    return 0;
  }
  let dot = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
  }
  const raw = dot / (aNorm * bNorm);
  if (!Number.isFinite(raw)) {
    return 0;
  }
  return Math.max(-1, Math.min(1, raw));
}

function buildSparkline(vec: Float32Array, bins = 24): number[] {
  const result: number[] = [];
  const step = Math.max(1, Math.floor(vec.length / bins));
  for (let b = 0; b < bins; b++) {
    const start = b * step;
    const end = b === bins - 1 ? vec.length : Math.min(vec.length, start + step);
    let sum = 0;
    let count = 0;
    for (let i = start; i < end; i++) {
      sum += vec[i];
      count++;
    }
    result.push(count > 0 ? Number((sum / count).toFixed(4)) : 0);
  }
  return result;
}

function pruneExpired(now: number): number {
  let removed = 0;
  for (const [key, entry] of exactMap.entries()) {
    if (isEntryExpired(entry, now)) {
      exactMap.delete(key);
      removed++;
    }
  }
  stats.expiredPruned += removed;
  return removed;
}

function evictLruIfNeeded(): number {
  let evicted = 0;
  while (exactMap.size > cacheConfig.maxEntries) {
    let oldestKey: string | null = null;
    let oldestAccess = Infinity;
    let oldestCreated = Infinity;

    for (const [key, entry] of exactMap.entries()) {
      if (
        entry.lastAccessedAt < oldestAccess ||
        (entry.lastAccessedAt === oldestAccess && entry.createdAt < oldestCreated)
      ) {
        oldestAccess = entry.lastAccessedAt;
        oldestCreated = entry.createdAt;
        oldestKey = key;
      }
    }

    if (oldestKey === null) break;
    exactMap.delete(oldestKey);
    evicted++;
  }
  stats.lruEvicted += evicted;
  return evicted;
}

function serializeEntry(entry: InternalCacheEntry, now: number) {
  const expiresAt = entry.createdAt + entry.ttlSeconds * 1000;
  const ttlRemainingSeconds = Math.max(0, Math.round((expiresAt - now) / 1000));
  return {
    id: entry.id,
    compositeKey: entry.compositeKey,
    scopeKey: entry.scopeKey,
    tenantOrUserId: entry.tenantOrUserId,
    modelVersion: entry.modelVersion,
    systemPromptHash: entry.systemPromptHash,
    toolStateHash: entry.toolStateHash,
    normalizedQuery: entry.normalizedQuery,
    originalQuery: entry.originalQuery,
    answer: entry.answer,
    embeddingDim: entry.embedding.length,
    embeddingNorm: Number(entry.embeddingNorm.toFixed(4)),
    sparkline: entry.sparkline,
    createdAt: entry.createdAt,
    lastAccessedAt: entry.lastAccessedAt,
    ttlSeconds: entry.ttlSeconds,
    expiresAt,
    ttlRemainingSeconds,
    hitCount: entry.hitCount,
  };
}

function generateId(prefix: string): string {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

async function embedText(text: string): Promise<Float32Array> {
  const ai = getGeminiClient();
  const embedRes = await ai.models.embedContent({
    model: EMBEDDING_MODEL,
    contents: text,
    config: { outputDimensionality: EMBEDDING_DIM },
  });
  const values = embedRes.embeddings?.[0]?.values;
  if (!values || values.length === 0) {
    throw new Error('Embedding API returned an empty vector.');
  }
  const arr = new Float32Array(values);
  if (arr.length !== EMBEDDING_DIM) {
    throw new Error(`Expected ${EMBEDDING_DIM} embedding dimensions, received ${arr.length}.`);
  }
  return arr;
}

interface GenerationResult {
  text: string;
  promptTokens: number;
  completionTokens: number;
  tokensSource: 'api' | 'estimated';
}

function estimateTokens(text: string): number {
  return Math.max(1, Math.ceil(text.trim().length / 4));
}

function extractUsageTokens(
  interaction: unknown,
  promptText: string,
  systemInstruction: string,
  outputText: string
): { promptTokens: number; completionTokens: number; tokensSource: 'api' | 'estimated' } {
  if (interaction && typeof interaction === 'object') {
    const anyInt = interaction as {
      usage?: {
        total_input_tokens?: number;
        total_output_tokens?: number;
        input_tokens?: number;
        output_tokens?: number;
        prompt_tokens?: number;
        completion_tokens?: number;
      };
      usageMetadata?: {
        promptTokenCount?: number;
        candidatesTokenCount?: number;
      };
    };

    const u = anyInt.usage;
    const promptVal =
      u?.total_input_tokens ?? u?.input_tokens ?? u?.prompt_tokens ?? anyInt.usageMetadata?.promptTokenCount;
    const completionVal =
      u?.total_output_tokens ?? u?.output_tokens ?? u?.completion_tokens ?? anyInt.usageMetadata?.candidatesTokenCount;

    if (typeof promptVal === 'number' && Number.isFinite(promptVal) && typeof completionVal === 'number' && Number.isFinite(completionVal)) {
      return {
        promptTokens: Math.round(promptVal),
        completionTokens: Math.round(completionVal),
        tokensSource: 'api',
      };
    }
  }

  return {
    promptTokens: estimateTokens(`${systemInstruction}\n${promptText}`),
    completionTokens: estimateTokens(outputText),
    tokensSource: 'estimated',
  };
}

async function generateAnswer(
  prompt: string,
  model: string,
  systemInstruction: string
): Promise<GenerationResult> {
  const ai = getGeminiClient();
  const interaction = await ai.interactions.create({
    model,
    input: prompt,
    system_instruction: systemInstruction,
    store: false,
  });
  const text = interaction.output_text?.trim();
  if (!text) {
    throw new Error('Generation model returned an empty response.');
  }
  const usage = extractUsageTokens(interaction, prompt, systemInstruction, text);
  return { text, ...usage };
}

function sanitizeErrorText(text: string): string {
  const apiKey = process.env.GEMINI_API_KEY;
  let cleaned = text;
  if (apiKey && apiKey.length >= 6) {
    cleaned = cleaned.split(apiKey).join('[REDACTED]');
  }
  return cleaned.replace(/AIza[0-9A-Za-z_-]{20,}/g, '[REDACTED]');
}

function getReadableErrorMessage(err: unknown): { status: number; message: string } {
  if (err && typeof err === 'object') {
    const anyErr = err as { status?: number; message?: string; error?: { message?: string } };
    const status = typeof anyErr.status === 'number' && anyErr.status >= 400 && anyErr.status < 600
      ? anyErr.status
      : 500;
    const rawMessage = anyErr.message || anyErr.error?.message || 'Unexpected server error.';
    return { status, message: sanitizeErrorText(rawMessage) };
  }
  return { status: 500, message: 'Unexpected server error.' };
}

const app = express();
app.use(express.json({ limit: '1mb' }));

// GET current cache state, metrics, entries, and recent query history
app.get('/api/cache/state', (_req: Request, res: Response) => {
  const now = Date.now();
  pruneExpired(now);

  const entries = Array.from(exactMap.values())
    .sort((a, b) => b.lastAccessedAt - a.lastAccessedAt)
    .map((entry) => serializeEntry(entry, now));

  res.json({
    embeddingModel: EMBEDDING_MODEL,
    embeddingDim: EMBEDDING_DIM,
    storageBackend: 'In-memory Float32Array (Express)',
    config: cacheConfig,
    stats: {
      ...stats,
      activeEntries: exactMap.size,
      hitRate:
        stats.totalRequests > 0
          ? Number((((stats.exactHits + stats.semanticHits) / stats.totalRequests) * 100).toFixed(1))
          : 0,
    },
    entries,
    history: queryHistory,
  });
});

// UPDATE cache configuration and persist to cache_config.json
app.patch('/api/cache/config', (req: Request, res: Response) => {
  const {
    similarityThreshold,
    ttlSeconds,
    maxEntries,
    generationModel,
    contradictionGuard,
    calibration,
  } = req.body ?? {};

  if (similarityThreshold !== undefined) {
    const val = Number(similarityThreshold);
    if (!Number.isFinite(val) || val <= 0 || val > 1) {
      res.status(400).json({ error: 'similarityThreshold must be between 0.01 and 1.00.' });
      return;
    }
    cacheConfig.similarityThreshold = Number(val.toFixed(2));
  }

  if (ttlSeconds !== undefined) {
    const val = Number(ttlSeconds);
    if (!Number.isFinite(val) || val < 5 || val > 86400 * 7) {
      res.status(400).json({ error: 'ttlSeconds must be between 5 and 604800.' });
      return;
    }
    cacheConfig.ttlSeconds = Math.round(val);
  }

  if (maxEntries !== undefined) {
    const val = Number(maxEntries);
    if (!Number.isFinite(val) || val < 1 || val > 10000) {
      res.status(400).json({ error: 'maxEntries must be between 1 and 10000.' });
      return;
    }
    cacheConfig.maxEntries = Math.round(val);
  }

  if (generationModel !== undefined) {
    const allowed = ['gemini-helium', 'gemini-3.5-flash-lite', 'gemini-3.8-flash'];
    if (typeof generationModel !== 'string' || !allowed.includes(generationModel)) {
      res.status(400).json({ error: `generationModel must be one of: ${allowed.join(', ')}` });
      return;
    }
    cacheConfig.generationModel = generationModel;
  }

  if (contradictionGuard !== undefined) {
    cacheConfig.contradictionGuard = Boolean(contradictionGuard);
  }

  if (calibration && typeof calibration === 'object') {
    const c = calibration as Partial<CalibrationMetadata>;
    if (
      typeof c.precision === 'number' &&
      typeof c.recall === 'number' &&
      typeof c.adversarialFpRate === 'number'
    ) {
      cacheConfig.calibration = {
        savedAt: new Date().toISOString(),
        dataset: 'eval_pairs.json',
        guardEnabled: Boolean(c.guardEnabled),
        precision: Number(c.precision.toFixed(1)),
        recall: Number(c.recall.toFixed(1)),
        f1: Number((c.f1 ?? 0).toFixed(1)),
        adversarialFpRate: Number(c.adversarialFpRate.toFixed(1)),
        truePositives: Math.round(c.truePositives ?? 0),
        falsePositives: Math.round(c.falsePositives ?? 0),
        paraphraseTotal: Math.round(c.paraphraseTotal ?? 0),
        adversarialTotal: Math.round(c.adversarialTotal ?? 0),
      };
    }
  }

  try {
    saveConfigToDisk(cacheConfig);
  } catch {
    res.status(500).json({ error: 'Failed to persist cache_config.json.' });
    return;
  }

  const now = Date.now();
  const pruned = pruneExpired(now);
  const evicted = evictLruIfNeeded();

  res.json({
    config: cacheConfig,
    pruned,
    evicted,
  });
});

// Execute a semantic cache query scoped by composite key
app.post('/api/cache/query', async (req: Request, res: Response) => {
  const startedNs = process.hrtime.bigint();
  const body = req.body ?? {};
  const rawPrompt = typeof body.prompt === 'string' ? body.prompt : '';
  const bypassCache = body.bypassCache === true;

  if (!rawPrompt.trim()) {
    res.status(400).json({ error: 'Prompt must be a non-empty string.' });
    return;
  }

  const rawTtl = body.ttlSeconds ?? body.ttl_seconds;
  let effectiveTtl = cacheConfig.ttlSeconds;
  if (rawTtl !== undefined) {
    const parsedTtl = Number(rawTtl);
    if (!Number.isFinite(parsedTtl) || parsedTtl < 1 || parsedTtl > 604800) {
      res.status(400).json({ error: 'ttlSeconds must be between 1 and 604800.' });
      return;
    }
    effectiveTtl = Math.round(parsedTtl);
  }

  const scope = buildCacheScope({
    tenantOrUserId: body.tenantOrUserId ?? body.tenant_or_user_id,
    modelVersion: cacheConfig.generationModel,
    systemPrompt: body.systemPrompt ?? body.system_prompt,
    toolState: body.toolState ?? body.tool_state ?? DEFAULT_TOOL_STATE,
  });

  const trimmedPrompt = rawPrompt.trim();
  const normalizedQuery = normalizePrompt(trimmedPrompt);
  const compositeKey = `${scope.scopeKey}::${normalizedQuery}`;
  const now = Date.now();
  pruneExpired(now);

  // Count how many active entries belong to other scopes for observability
  let excludedOtherScopes = 0;
  for (const entry of exactMap.values()) {
    if (entry.scopeKey !== scope.scopeKey) {
      excludedOtherScopes += 1;
    }
  }

  try {
    // Tier 1: Exact-Match Fast Path keyed by compositeKey (rejects if now > createdAt + ttlSeconds * 1000)
    const exactEntry = !bypassCache ? exactMap.get(compositeKey) : undefined;
    if (exactEntry && !isEntryExpired(exactEntry, now)) {
      exactEntry.lastAccessedAt = now;
      exactEntry.hitCount += 1;

      const latencyMs = Number(process.hrtime.bigint() - startedNs) / 1e6;
      stats.totalRequests += 1;
      stats.exactHits += 1;

      const record: QueryHistoryItem = {
        id: generateId('qry'),
        timestamp: now,
        prompt: trimmedPrompt,
        normalizedQuery,
        cacheStatus: 'EXACT_HIT',
        matchedQuery: exactEntry.normalizedQuery,
        similarityScore: 1.0,
        latencyMs: Number(latencyMs.toFixed(2)),
        embeddingSkipped: true,
        bypassed: false,
        compositeKey: exactEntry.compositeKey,
        scopeKey: scope.scopeKey,
        tenantOrUserId: scope.tenantOrUserId,
        modelVersion: scope.modelVersion,
        systemPromptHash: scope.systemPromptHash,
        toolStateHash: scope.toolStateHash,
        ttlSeconds: exactEntry.ttlSeconds,
        excludedOtherScopes,
        answer: exactEntry.answer,
        candidates: [
          {
            id: exactEntry.id,
            normalizedQuery: exactEntry.normalizedQuery,
            score: 1.0,
            passed: true,
          },
        ],
        thresholdAtLookup: cacheConfig.similarityThreshold,
      };

      queryHistory.unshift(record);
      if (queryHistory.length > MAX_HISTORY) queryHistory.pop();

      res.json({
        answer: record.answer,
        cache_status: record.cacheStatus,
        matched_query: record.matchedQuery,
        similarity_score: record.similarityScore,
        latency_ms: record.latencyMs,
        embedding_skipped: true,
        bypassed: false,
        prompt_tokens: 0,
        completion_tokens: 0,
        saved_prompt_tokens: exactEntry.promptTokens,
        saved_completion_tokens: exactEntry.completionTokens,
        tokens_source: exactEntry.tokensSource,
        composite_key: record.compositeKey,
        scope_key: scope.scopeKey,
        tenant_or_user_id: scope.tenantOrUserId,
        model_version: scope.modelVersion,
        system_prompt_hash: scope.systemPromptHash,
        tool_state_hash: scope.toolStateHash,
        ttl_seconds: record.ttlSeconds,
        excluded_other_scopes: excludedOtherScopes,
        candidates: record.candidates,
        threshold: cacheConfig.similarityThreshold,
        record,
      });
      return;
    }

    // Tier 2: Semantic Lookup via gemini-embedding-2 (768 dims), STRICTLY within the same scopeKey and non-expired TTL
    const queryEmbedding = await embedText(normalizedQuery);
    const queryNorm = computeNorm(queryEmbedding);
    const lookupNow = Date.now();

    const candidates: CandidateComparison[] = [];
    let bestEntry: InternalCacheEntry | null = null;
    let bestScore = -1;

    if (queryNorm > 0) {
      for (const entry of exactMap.values()) {
        if (entry.scopeKey !== scope.scopeKey) continue;
        if (isEntryExpired(entry, lookupNow)) continue;

        const score = cosineSimilarity(queryEmbedding, queryNorm, entry.embedding, entry.embeddingNorm);
        const conflict = cacheConfig.contradictionGuard
          ? detectContradiction(normalizedQuery, entry.normalizedQuery)
          : null;
        const passed = score >= cacheConfig.similarityThreshold && conflict === null;
        candidates.push({
          id: entry.id,
          normalizedQuery: entry.normalizedQuery,
          score: Number(score.toFixed(6)),
          passed,
        });
        if (conflict === null && score > bestScore) {
          bestScore = score;
          bestEntry = entry;
        }
      }
      candidates.sort((a, b) => b.score - a.score);
    }

    if (!bypassCache && bestEntry && bestScore >= cacheConfig.similarityThreshold) {
      bestEntry.lastAccessedAt = lookupNow;
      bestEntry.hitCount += 1;

      const latencyMs = Number(process.hrtime.bigint() - startedNs) / 1e6;
      stats.totalRequests += 1;
      stats.semanticHits += 1;

      const record: QueryHistoryItem = {
        id: generateId('qry'),
        timestamp: lookupNow,
        prompt: trimmedPrompt,
        normalizedQuery,
        cacheStatus: 'SEMANTIC_HIT',
        matchedQuery: bestEntry.normalizedQuery,
        similarityScore: Number(bestScore.toFixed(6)),
        latencyMs: Number(latencyMs.toFixed(2)),
        embeddingSkipped: false,
        bypassed: false,
        compositeKey,
        scopeKey: scope.scopeKey,
        tenantOrUserId: scope.tenantOrUserId,
        modelVersion: scope.modelVersion,
        systemPromptHash: scope.systemPromptHash,
        toolStateHash: scope.toolStateHash,
        ttlSeconds: bestEntry.ttlSeconds,
        excludedOtherScopes,
        answer: bestEntry.answer,
        candidates: candidates.slice(0, 8),
        thresholdAtLookup: cacheConfig.similarityThreshold,
      };

      queryHistory.unshift(record);
      if (queryHistory.length > MAX_HISTORY) queryHistory.pop();

      res.json({
        answer: record.answer,
        cache_status: record.cacheStatus,
        matched_query: record.matchedQuery,
        similarity_score: record.similarityScore,
        latency_ms: record.latencyMs,
        embedding_skipped: false,
        bypassed: false,
        prompt_tokens: 0,
        completion_tokens: 0,
        saved_prompt_tokens: bestEntry.promptTokens,
        saved_completion_tokens: bestEntry.completionTokens,
        tokens_source: bestEntry.tokensSource,
        composite_key: record.compositeKey,
        scope_key: scope.scopeKey,
        tenant_or_user_id: scope.tenantOrUserId,
        model_version: scope.modelVersion,
        system_prompt_hash: scope.systemPromptHash,
        tool_state_hash: scope.toolStateHash,
        ttl_seconds: record.ttlSeconds,
        excluded_other_scopes: excludedOtherScopes,
        candidates: record.candidates,
        threshold: cacheConfig.similarityThreshold,
        record,
      });
      return;
    }

    // Tier 3: Cache Miss Fallback (or forced Refresh/Bypass) — call Gemini with scoped systemInstruction
    const gen = await generateAnswer(
      trimmedPrompt,
      cacheConfig.generationModel,
      scope.systemPrompt
    );
    const answer = gen.text;
    const storedAt = Date.now();
    const existing = exactMap.get(compositeKey);

    const newEntry: InternalCacheEntry = {
      id: existing?.id ?? generateId('ent'),
      compositeKey,
      scopeKey: scope.scopeKey,
      tenantOrUserId: scope.tenantOrUserId,
      modelVersion: scope.modelVersion,
      systemPromptHash: scope.systemPromptHash,
      toolStateHash: scope.toolStateHash,
      normalizedQuery,
      originalQuery: trimmedPrompt,
      answer,
      embedding: queryEmbedding,
      embeddingNorm: queryNorm,
      sparkline: buildSparkline(queryEmbedding),
      createdAt: storedAt,
      lastAccessedAt: storedAt,
      ttlSeconds: effectiveTtl,
      promptTokens: gen.promptTokens,
      completionTokens: gen.completionTokens,
      tokensSource: gen.tokensSource,
      hitCount: bypassCache ? (existing?.hitCount ?? 0) : 0,
    };

    if (queryNorm > 0) {
      exactMap.set(compositeKey, newEntry);
      evictLruIfNeeded();
    }

    const latencyMs = Number(process.hrtime.bigint() - startedNs) / 1e6;
    stats.totalRequests += 1;
    stats.misses += 1;
    if (bypassCache) {
      stats.bypasses += 1;
    }

    const record: QueryHistoryItem = {
      id: generateId('qry'),
      timestamp: storedAt,
      prompt: trimmedPrompt,
      normalizedQuery,
      cacheStatus: 'MISS',
      matchedQuery: null,
      similarityScore: candidates.length > 0 ? candidates[0].score : null,
      latencyMs: Number(latencyMs.toFixed(2)),
      embeddingSkipped: false,
      bypassed: bypassCache,
      compositeKey,
      scopeKey: scope.scopeKey,
      tenantOrUserId: scope.tenantOrUserId,
      modelVersion: scope.modelVersion,
      systemPromptHash: scope.systemPromptHash,
      toolStateHash: scope.toolStateHash,
      ttlSeconds: effectiveTtl,
      excludedOtherScopes,
      answer,
      candidates: candidates.slice(0, 8),
      thresholdAtLookup: cacheConfig.similarityThreshold,
    };

    queryHistory.unshift(record);
    if (queryHistory.length > MAX_HISTORY) queryHistory.pop();

    res.json({
      answer: record.answer,
      cache_status: record.cacheStatus,
      matched_query: record.matchedQuery,
      similarity_score: record.similarityScore,
      latency_ms: record.latencyMs,
      embedding_skipped: false,
      bypassed: bypassCache,
      prompt_tokens: gen.promptTokens,
      completion_tokens: gen.completionTokens,
      saved_prompt_tokens: 0,
      saved_completion_tokens: 0,
      tokens_source: gen.tokensSource,
      composite_key: record.compositeKey,
      scope_key: scope.scopeKey,
      tenant_or_user_id: scope.tenantOrUserId,
      model_version: scope.modelVersion,
      system_prompt_hash: scope.systemPromptHash,
      tool_state_hash: scope.toolStateHash,
      ttl_seconds: record.ttlSeconds,
      excluded_other_scopes: excludedOtherScopes,
      candidates: record.candidates,
      threshold: cacheConfig.similarityThreshold,
      record,
    });
  } catch (err) {
    const { status, message } = getReadableErrorMessage(err);
    res.status(status).json({ error: message });
  }
});

// Manual TTL prune
app.post('/api/cache/prune', (_req: Request, res: Response) => {
  const removed = pruneExpired(Date.now());
  const evicted = evictLruIfNeeded();
  res.json({ removed, evicted, activeEntries: exactMap.size });
});

// Delete a single cache entry
app.delete('/api/cache/entries/:id', (req: Request, res: Response) => {
  const targetId = req.params.id;
  for (const [key, entry] of exactMap.entries()) {
    if (entry.id === targetId) {
      exactMap.delete(key);
      res.json({ deleted: true, id: targetId });
      return;
    }
  }
  res.status(404).json({ error: 'Cache entry not found.' });
});

// Clear all entries and reset stats/history
app.post('/api/cache/clear', (_req: Request, res: Response) => {
  exactMap.clear();
  queryHistory.length = 0;
  stats = {
    totalRequests: 0,
    exactHits: 0,
    semanticHits: 0,
    misses: 0,
    bypasses: 0,
    expiredPruned: 0,
    lruEvicted: 0,
  };
  res.json({ cleared: true });
});

// Load curated Paraphrase vs. Contradiction JSON dataset
app.get('/api/eval/dataset', (_req: Request, res: Response) => {
  try {
    const datasetPath = path.resolve(__dirname, 'eval_pairs.json');
    const raw = fs.readFileSync(datasetPath, 'utf-8');
    const pairs = JSON.parse(raw);
    res.json({ filename: 'eval_pairs.json', count: Array.isArray(pairs) ? pairs.length : 0, pairs });
  } catch {
    res.status(500).json({ error: 'Unable to load eval_pairs.json from disk.' });
  }
});

app.get('/api/eval/download', (_req: Request, res: Response) => {
  const datasetPath = path.resolve(__dirname, 'eval_pairs.json');
  if (!fs.existsSync(datasetPath)) {
    res.status(404).json({ error: 'eval_pairs.json not found.' });
    return;
  }
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Content-Disposition', 'attachment; filename="eval_pairs.json"');
  res.sendFile(datasetPath);
});

interface EvalPairInput {
  id: string;
  category: string;
  query_a: string;
  query_b: string;
  expected: 'HIT' | 'MISS';
}

// Execute Paraphrase vs. Contradiction evaluation using gemini-embedding-2 (768 dims)
app.post('/api/eval/run', async (req: Request, res: Response) => {
  const startedNs = process.hrtime.bigint();
  const body = req.body ?? {};
  const threshold =
    body.threshold !== undefined ? Number(body.threshold) : cacheConfig.similarityThreshold;
  const guardEnabled =
    body.guardEnabled !== undefined ? Boolean(body.guardEnabled) : cacheConfig.contradictionGuard;

  if (!Number.isFinite(threshold) || threshold <= 0 || threshold > 1) {
    res.status(400).json({ error: 'threshold must be between 0.01 and 1.00.' });
    return;
  }

  let pairs: EvalPairInput[];
  try {
    const datasetPath = path.resolve(__dirname, 'eval_pairs.json');
    pairs = JSON.parse(fs.readFileSync(datasetPath, 'utf-8'));
  } catch {
    res.status(500).json({ error: 'Unable to read eval_pairs.json.' });
    return;
  }

  if (!Array.isArray(pairs) || pairs.length === 0) {
    res.status(400).json({ error: 'Evaluation dataset is empty.' });
    return;
  }

  try {
    // Gather unique normalized texts missing from the memo map
    const missingSet = new Set<string>();
    for (const pair of pairs) {
      const qa = normalizePrompt(pair.query_a);
      const qb = normalizePrompt(pair.query_b);
      if (!evalEmbeddingMemo.has(qa)) missingSet.add(qa);
      if (!evalEmbeddingMemo.has(qb)) missingSet.add(qb);
    }

    const missingTexts = Array.from(missingSet);
    let newlyEmbedded = 0;

    // Embed missing texts in bounded parallel batches to stay fast and avoid rate limits
    const CONCURRENCY = 6;
    for (let i = 0; i < missingTexts.length; i += CONCURRENCY) {
      const chunk = missingTexts.slice(i, i + CONCURRENCY);
      const vectors = await Promise.all(chunk.map((t) => embedText(t)));
      for (let j = 0; j < chunk.length; j++) {
        evalEmbeddingMemo.set(chunk[j], vectors[j]);
        newlyEmbedded += 1;
      }
    }

    let truePositives = 0;
    let falseNegatives = 0;
    let trueNegatives = 0;
    let falsePositives = 0;
    let maxAdversarialScore = 0;
    let minParaphraseScore = 1;

    const results = pairs.map((pair) => {
      const qa = normalizePrompt(pair.query_a);
      const qb = normalizePrompt(pair.query_b);
      const vecA = evalEmbeddingMemo.get(qa)!;
      const vecB = evalEmbeddingMemo.get(qb)!;
      const score = cosineSimilarity(vecA, computeNorm(vecA), vecB, computeNorm(vecB));
      const roundedScore = Number(score.toFixed(6));

      const guardReason = guardEnabled ? detectContradiction(qa, qb) : null;
      const actual: 'HIT' | 'MISS' =
        score >= threshold && guardReason === null ? 'HIT' : 'MISS';
      const passed = actual === pair.expected;

      if (pair.expected === 'HIT') {
        minParaphraseScore = Math.min(minParaphraseScore, roundedScore);
        if (actual === 'HIT') truePositives += 1;
        else falseNegatives += 1;
      } else {
        maxAdversarialScore = Math.max(maxAdversarialScore, roundedScore);
        if (actual === 'MISS') trueNegatives += 1;
        else falsePositives += 1;
      }

      return {
        id: pair.id,
        category: pair.category,
        query_a: pair.query_a,
        query_b: pair.query_b,
        similarity_score: roundedScore,
        expected: pair.expected,
        actual,
        passed,
        guard_triggered: guardReason !== null && score >= threshold,
        guard_reason: guardReason,
      };
    });

    const paraphraseTotal = truePositives + falseNegatives;
    const adversarialTotal = trueNegatives + falsePositives;
    const paraphraseRecall =
      paraphraseTotal > 0 ? Number(((truePositives / paraphraseTotal) * 100).toFixed(1)) : 0;
    const adversarialFpRate =
      adversarialTotal > 0 ? Number(((falsePositives / adversarialTotal) * 100).toFixed(1)) : 0;
    const recommendedZeroFpThreshold = Number(Math.min(0.99, Math.max(0.7, maxAdversarialScore + 0.01)).toFixed(2));
    const latencyMs = Number((Number(process.hrtime.bigint() - startedNs) / 1e6).toFixed(1));

    res.json({
      threshold: Number(threshold.toFixed(2)),
      guard_enabled: guardEnabled,
      embedding_model: EMBEDDING_MODEL,
      embedding_dim: EMBEDDING_DIM,
      total_pairs: pairs.length,
      paraphrase_total: paraphraseTotal,
      adversarial_total: adversarialTotal,
      true_positives: truePositives,
      false_negatives: falseNegatives,
      true_negatives: trueNegatives,
      false_positives: falsePositives,
      paraphrase_recall: paraphraseRecall,
      adversarial_fp_rate: adversarialFpRate,
      max_adversarial_score: Number(maxAdversarialScore.toFixed(4)),
      min_paraphrase_score: Number(minParaphraseScore.toFixed(4)),
      recommended_zero_fp_threshold: recommendedZeroFpThreshold,
      newly_embedded_count: newlyEmbedded,
      latency_ms: latencyMs,
      results,
    });
  } catch (err) {
    const { status, message } = getReadableErrorMessage(err);
    res.status(status).json({ error: message });
  }
});

// Sweep eval_pairs.json across multiple similarity thresholds to pick the best calibrated threshold
app.post('/api/eval/sweep', async (req: Request, res: Response) => {
  const startedNs = process.hrtime.bigint();
  const body = req.body ?? {};
  const guardEnabled =
    body.guardEnabled !== undefined ? Boolean(body.guardEnabled) : cacheConfig.contradictionGuard;

  const defaultThresholds = [0.82, 0.86, 0.90, 0.94];
  let thresholds: number[] = defaultThresholds;

  if (Array.isArray(body.thresholds) && body.thresholds.length > 0) {
    const parsed: number[] = Array.from(
      new Set<number>(
        body.thresholds
          .map((n: unknown) => Number(n))
          .filter((n: number) => Number.isFinite(n) && n > 0 && n <= 1)
          .map((n: number) => Number(n.toFixed(2)))
      )
    ).sort((a, b) => a - b);
    if (parsed.length === 0 || parsed.length > 20) {
      res.status(400).json({ error: 'Provide between 1 and 20 valid thresholds in (0, 1].' });
      return;
    }
    thresholds = parsed;
  }

  let pairs: EvalPairInput[];
  try {
    const datasetPath = path.resolve(__dirname, 'eval_pairs.json');
    pairs = JSON.parse(fs.readFileSync(datasetPath, 'utf-8'));
  } catch {
    res.status(500).json({ error: 'Unable to read eval_pairs.json.' });
    return;
  }

  try {
    const missingSet = new Set<string>();
    for (const pair of pairs) {
      const qa = normalizePrompt(pair.query_a);
      const qb = normalizePrompt(pair.query_b);
      if (!evalEmbeddingMemo.has(qa)) missingSet.add(qa);
      if (!evalEmbeddingMemo.has(qb)) missingSet.add(qb);
    }

    const missingTexts = Array.from(missingSet);
    let newlyEmbedded = 0;
    const CONCURRENCY = 6;
    for (let i = 0; i < missingTexts.length; i += CONCURRENCY) {
      const chunk = missingTexts.slice(i, i + CONCURRENCY);
      const vectors = await Promise.all(chunk.map((t) => embedText(t)));
      for (let j = 0; j < chunk.length; j++) {
        evalEmbeddingMemo.set(chunk[j], vectors[j]);
        newlyEmbedded += 1;
      }
    }

    // Precompute pair scores & contradiction flags once
    const scoredPairs = pairs.map((pair) => {
      const qa = normalizePrompt(pair.query_a);
      const qb = normalizePrompt(pair.query_b);
      const vecA = evalEmbeddingMemo.get(qa)!;
      const vecB = evalEmbeddingMemo.get(qb)!;
      const score = cosineSimilarity(vecA, computeNorm(vecA), vecB, computeNorm(vecB));
      const conflict = guardEnabled ? detectContradiction(qa, qb) : null;
      return { expected: pair.expected, score, conflict };
    });

    const points = thresholds.map((t) => {
      let tp = 0;
      let fn = 0;
      let tn = 0;
      let fp = 0;

      for (const p of scoredPairs) {
        const hit = p.score >= t && p.conflict === null;
        if (p.expected === 'HIT') {
          if (hit) tp += 1;
          else fn += 1;
        } else {
          if (hit) fp += 1;
          else tn += 1;
        }
      }

      const precision = tp + fp > 0 ? Number(((tp / (tp + fp)) * 100).toFixed(1)) : 100.0;
      const recall = tp + fn > 0 ? Number(((tp / (tp + fn)) * 100).toFixed(1)) : 0.0;
      const f1 =
        precision + recall > 0
          ? Number(((2 * precision * recall) / (precision + recall)).toFixed(1))
          : 0.0;
      const fpRate = fp + tn > 0 ? Number(((fp / (fp + tn)) * 100).toFixed(1)) : 0.0;

      return {
        threshold: t,
        true_positives: tp,
        false_negatives: fn,
        true_negatives: tn,
        false_positives: fp,
        paraphrase_total: tp + fn,
        adversarial_total: fp + tn,
        precision,
        recall,
        f1,
        adversarial_fp_rate: fpRate,
      };
    });

    // Pick the highest threshold with 0 false positives and best recall; fallback to lowest FP then highest recall
    const zeroFpPoints = points.filter((pt) => pt.false_positives === 0);
    const pool = zeroFpPoints.length > 0 ? zeroFpPoints : points;
    const recommended = [...pool].sort((a, b) => {
      if (zeroFpPoints.length === 0 && a.false_positives !== b.false_positives) {
        return a.false_positives - b.false_positives;
      }
      if (a.recall !== b.recall) return b.recall - a.recall;
      return b.threshold - a.threshold;
    })[0];

    const latencyMs = Number((Number(process.hrtime.bigint() - startedNs) / 1e6).toFixed(1));

    res.json({
      guard_enabled: guardEnabled,
      total_pairs: pairs.length,
      recommended_threshold: recommended?.threshold ?? cacheConfig.similarityThreshold,
      recommended_point: recommended ?? null,
      newly_embedded_count: newlyEmbedded,
      latency_ms: latencyMs,
      points,
    });
  } catch (err) {
    const { status, message } = getReadableErrorMessage(err);
    res.status(status).json({ error: message });
  }
});

// Benchmark workload endpoints
app.get('/api/benchmark/download', (_req: Request, res: Response) => {
  const workloadPath = path.resolve(__dirname, 'benchmark_workload.json');
  if (!fs.existsSync(workloadPath)) {
    res.status(404).json({ error: 'benchmark_workload.json not found.' });
    return;
  }
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Content-Disposition', 'attachment; filename="benchmark_workload.json"');
  res.sendFile(workloadPath);
});

interface BenchmarkWorkloadItem {
  id: number;
  intent: string;
  prompt: string;
}

interface BenchmarkQueryRow {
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

function calcPercentile(values: number[], pct: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.max(0, Math.min(sorted.length - 1, Math.ceil((pct / 100) * sorted.length) - 1));
  return Number(sorted[idx].toFixed(2));
}

function calcMean(values: number[]): number {
  if (values.length === 0) return 0;
  return Number((values.reduce((a, b) => a + b, 0) / values.length).toFixed(2));
}

// Streams NDJSON progress lines + final benchmark summary over an isolated cache instance
app.post('/api/benchmark/run', async (req: Request, res: Response) => {
  const workloadPath = path.resolve(__dirname, 'benchmark_workload.json');
  let workload: BenchmarkWorkloadItem[];
  try {
    workload = JSON.parse(fs.readFileSync(workloadPath, 'utf-8'));
  } catch {
    res.status(500).json({ error: 'Unable to load benchmark_workload.json.' });
    return;
  }

  const threshold =
    req.body?.threshold !== undefined
      ? Number(req.body.threshold)
      : cacheConfig.similarityThreshold;
  const guardEnabled =
    req.body?.guardEnabled !== undefined
      ? Boolean(req.body.guardEnabled)
      : cacheConfig.contradictionGuard;

  if (!Number.isFinite(threshold) || threshold <= 0 || threshold > 1) {
    res.status(400).json({ error: 'threshold must be between 0.01 and 1.00.' });
    return;
  }

  const inputRatePerM = 0.10; // illustrative estimate ($ / 1M input tokens)
  const outputRatePerM = 0.40; // illustrative estimate ($ / 1M output tokens)

  res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders?.();

  let clientClosed = false;
  res.on('close', () => {
    if (!res.writableEnded) {
      clientClosed = true;
    }
  });

  const writeEvent = (obj: unknown) => {
    if (!clientClosed && !res.writableEnded) {
      res.write(JSON.stringify(obj) + '\n');
    }
  };

  // Isolated in-memory cache so the benchmark starts cold and never pollutes Playground state
  interface BenchEntry {
    normalizedQuery: string;
    answer: string;
    embedding: Float32Array;
    norm: number;
    promptTokens: number;
    completionTokens: number;
    tokensSource: 'api' | 'estimated';
  }
  const benchMap = new Map<string, BenchEntry>();

  const rows: BenchmarkQueryRow[] = [];
  const hitLat: number[] = [];
  const exactLat: number[] = [];
  const semLat: number[] = [];
  const missLat: number[] = [];
  const allLat: number[] = [];

  let promptTokensUsed = 0;
  let completionTokensUsed = 0;
  let promptTokensSaved = 0;
  let completionTokensSaved = 0;
  let apiTokenRows = 0;
  let estTokenRows = 0;

  try {
    writeEvent({
      type: 'start',
      total: workload.length,
      threshold: Number(threshold.toFixed(2)),
      guard_enabled: guardEnabled,
      generation_model: cacheConfig.generationModel,
    });

    for (let i = 0; i < workload.length; i++) {
      if (clientClosed) break;

      const item = workload[i];
      const qStart = process.hrtime.bigint();
      const normalized = normalizePrompt(item.prompt);

      let row: BenchmarkQueryRow;

      // Tier 1: exact match fast path (skips embedding API)
      const exactHit = benchMap.get(normalized);
      if (exactHit) {
        const latencyMs = Number((Number(process.hrtime.bigint() - qStart) / 1e6).toFixed(2));
        row = {
          id: item.id,
          intent: item.intent,
          prompt: item.prompt,
          cache_hit: true,
          cache_status: 'EXACT_HIT',
          matched_query: exactHit.normalizedQuery,
          similarity_score: 1.0,
          latency_ms: latencyMs,
          prompt_tokens: 0,
          completion_tokens: 0,
          saved_prompt_tokens: exactHit.promptTokens,
          saved_completion_tokens: exactHit.completionTokens,
          tokens_source: exactHit.tokensSource,
          answer: exactHit.answer,
        };
      } else {
        // Tier 2: embed & semantic similarity check (uses memo map only for identical already-embedded strings)
        let queryVec = evalEmbeddingMemo.get(normalized);
        if (!queryVec) {
          queryVec = await embedText(normalized);
          evalEmbeddingMemo.set(normalized, queryVec);
        }
        const queryNorm = computeNorm(queryVec);

        let bestMatch: BenchEntry | null = null;
        let bestScore = -1;

        if (queryNorm > 0) {
          for (const entry of benchMap.values()) {
            const score = cosineSimilarity(queryVec, queryNorm, entry.embedding, entry.norm);
            const conflict = guardEnabled ? detectContradiction(normalized, entry.normalizedQuery) : null;
            if (conflict === null && score > bestScore) {
              bestScore = score;
              bestMatch = entry;
            }
          }
        }

        if (bestMatch && bestScore >= threshold) {
          const latencyMs = Number((Number(process.hrtime.bigint() - qStart) / 1e6).toFixed(2));
          row = {
            id: item.id,
            intent: item.intent,
            prompt: item.prompt,
            cache_hit: true,
            cache_status: 'SEMANTIC_HIT',
            matched_query: bestMatch.normalizedQuery,
            similarity_score: Number(bestScore.toFixed(6)),
            latency_ms: latencyMs,
            prompt_tokens: 0,
            completion_tokens: 0,
            saved_prompt_tokens: bestMatch.promptTokens,
            saved_completion_tokens: bestMatch.completionTokens,
            tokens_source: bestMatch.tokensSource,
            answer: bestMatch.answer,
          };
        } else {
          // Tier 3: Miss -> call Gemini generation model and store response + tokens
          const gen = await generateAnswer(
            item.prompt.trim(),
            cacheConfig.generationModel,
            DEFAULT_SYSTEM_PROMPT
          );
          const latencyMs = Number((Number(process.hrtime.bigint() - qStart) / 1e6).toFixed(2));
          if (queryNorm > 0) {
            benchMap.set(normalized, {
              normalizedQuery: normalized,
              answer: gen.text,
              embedding: queryVec,
              norm: queryNorm,
              promptTokens: gen.promptTokens,
              completionTokens: gen.completionTokens,
              tokensSource: gen.tokensSource,
            });
          }
          if (gen.tokensSource === 'api') apiTokenRows += 1;
          else estTokenRows += 1;

          row = {
            id: item.id,
            intent: item.intent,
            prompt: item.prompt,
            cache_hit: false,
            cache_status: 'MISS',
            matched_query: null,
            similarity_score: bestScore >= 0 ? Number(bestScore.toFixed(6)) : null,
            latency_ms: latencyMs,
            prompt_tokens: gen.promptTokens,
            completion_tokens: gen.completionTokens,
            saved_prompt_tokens: 0,
            saved_completion_tokens: 0,
            tokens_source: gen.tokensSource,
            answer: gen.text,
          };
        }
      }

      rows.push(row);
      allLat.push(row.latency_ms);
      if (row.cache_hit) {
        hitLat.push(row.latency_ms);
        promptTokensSaved += row.saved_prompt_tokens;
        completionTokensSaved += row.saved_completion_tokens;
        if (row.cache_status === 'EXACT_HIT') exactLat.push(row.latency_ms);
        else semLat.push(row.latency_ms);
      } else {
        missLat.push(row.latency_ms);
        promptTokensUsed += row.prompt_tokens;
        completionTokensUsed += row.completion_tokens;
      }

      writeEvent({
        type: 'progress',
        completed: i + 1,
        total: workload.length,
        hits: hitLat.length,
        misses: missLat.length,
        last_status: row.cache_status,
        last_latency_ms: row.latency_ms,
      });
    }

    const total = rows.length;
    const hitRate = total > 0 ? Number(((hitLat.length / total) * 100).toFixed(1)) : 0;
    const totalUsed = promptTokensUsed + completionTokensUsed;
    const totalSaved = promptTokensSaved + completionTokensSaved;
    const baselineTokens = totalUsed + totalSaved;
    const savingsPct = baselineTokens > 0 ? Number(((totalSaved / baselineTokens) * 100).toFixed(1)) : 0;

    const costUsedUsd = (promptTokensUsed / 1e6) * inputRatePerM + (completionTokensUsed / 1e6) * outputRatePerM;
    const costSavedUsd = (promptTokensSaved / 1e6) * inputRatePerM + (completionTokensSaved / 1e6) * outputRatePerM;

    const hitP95 = calcPercentile(hitLat, 95);
    const missP95 = calcPercentile(missLat, 95);

    // Collect diverse spot-check samples (prioritize semantic hits so humans verify paraphrased accuracy)
    const seenSemantic = new Set<string>();
    const spotChecks: BenchmarkQueryRow[] = [];
    for (const r of rows) {
      if (r.cache_status === 'SEMANTIC_HIT') {
        const k = `${r.prompt}|${r.matched_query}`;
        if (!seenSemantic.has(k)) {
          seenSemantic.add(k);
          spotChecks.push(r);
          if (spotChecks.length >= 6) break;
        }
      }
    }
    for (const r of rows) {
      if (spotChecks.length >= 8) break;
      if (r.cache_status === 'EXACT_HIT') {
        spotChecks.push(r);
      }
    }

    const summarizeGroup = (label: string, vals: number[]) => ({
      label,
      count: vals.length,
      share_pct: total > 0 ? Number(((vals.length / total) * 100).toFixed(1)) : 0,
      p50_ms: calcPercentile(vals, 50),
      p95_ms: calcPercentile(vals, 95),
      mean_ms: calcMean(vals),
    });

    writeEvent({
      type: 'complete',
      summary: {
        total_queries: total,
        threshold: Number(threshold.toFixed(2)),
        guard_enabled: guardEnabled,
        generation_model: cacheConfig.generationModel,
        hit_count: hitLat.length,
        exact_hit_count: exactLat.length,
        semantic_hit_count: semLat.length,
        miss_count: missLat.length,
        hit_rate: hitRate,
        hit_p50_ms: calcPercentile(hitLat, 50),
        hit_p95_ms: hitP95,
        miss_p50_ms: calcPercentile(missLat, 50),
        miss_p95_ms: missP95,
        hit_p95_lt_miss_p95: hitLat.length > 0 && missLat.length > 0 && hitP95 < missP95,
        p95_speedup: hitP95 > 0 ? Number((missP95 / hitP95).toFixed(1)) : null,
        prompt_tokens_used: promptTokensUsed,
        completion_tokens_used: completionTokensUsed,
        total_tokens_used: totalUsed,
        prompt_tokens_saved: promptTokensSaved,
        completion_tokens_saved: completionTokensSaved,
        total_tokens_saved: totalSaved,
        baseline_tokens: baselineTokens,
        token_savings_pct: savingsPct,
        est_cost_used_usd: Number(costUsedUsd.toFixed(5)),
        est_cost_saved_usd: Number(costSavedUsd.toFixed(5)),
        input_rate_per_m: inputRatePerM,
        output_rate_per_m: outputRatePerM,
        api_token_misses: apiTokenRows,
        estimated_token_misses: estTokenRows,
        groups: [
          summarizeGroup('All Hits', hitLat),
          summarizeGroup('Exact Hits', exactLat),
          summarizeGroup('Semantic Hits', semLat),
          summarizeGroup('Misses', missLat),
          summarizeGroup('Overall', allLat),
        ],
        spot_checks: spotChecks,
      },
      rows,
    });
  } catch (err) {
    const { message } = getReadableErrorMessage(err);
    writeEvent({ type: 'error', error: message });
  } finally {
    if (!res.writableEnded) {
      res.end();
    }
  }
});

// Serve the production Python source & requirements
app.get('/api/python/source', (_req: Request, res: Response) => {
  try {
    const scriptPath = path.resolve(__dirname, 'semantic_cache.py');
    const reqPath = path.resolve(__dirname, 'requirements.txt');
    const code = fs.readFileSync(scriptPath, 'utf-8');
    const requirements = fs.existsSync(reqPath) ? fs.readFileSync(reqPath, 'utf-8') : '';
    res.json({ filename: 'semantic_cache.py', code, requirements });
  } catch (err) {
    res.status(500).json({ error: 'Unable to load semantic_cache.py from disk.' });
  }
});

app.get('/api/python/download', (_req: Request, res: Response) => {
  const scriptPath = path.resolve(__dirname, 'semantic_cache.py');
  if (!fs.existsSync(scriptPath)) {
    res.status(404).json({ error: 'semantic_cache.py not found.' });
    return;
  }
  res.setHeader('Content-Type', 'text/x-python; charset=utf-8');
  res.setHeader('Content-Disposition', 'attachment; filename="semantic_cache.py"');
  res.sendFile(scriptPath);
});

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: false,
        ws: false,
      },
      appType: 'spa',
    });

    // Vite 8 still emits transport.connect(...) inside /@vite/client pointing at port 24678
    // even when hmr/ws are false in middlewareMode. Strip only that connect call so CSS
    // helpers (updateStyle, removeStyle, createHotContext) stay intact with zero WebSocket errors.
    app.get('/@vite/client', async (_req: Request, res: Response, next) => {
      try {
        const result = await vite.transformRequest('/@vite/client');
        if (!result?.code) {
          next();
          return;
        }
        const patched = result.code.replace(
          'transport.connect(createHMRHandler(handleMessage));',
          '/* HMR WebSocket disabled in middlewareMode */'
        );
        res.setHeader('Content-Type', 'application/javascript; charset=utf-8');
        res.setHeader('Cache-Control', 'no-cache');
        res.send(patched);
      } catch {
        next();
      }
    });

    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (req: Request, res: Response) => {
      if (req.path.startsWith('/api/')) {
        res.status(404).json({ error: 'API route not found.' });
        return;
      }
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Semantic Cache Studio listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
