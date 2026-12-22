/**
 * Automatic memories: after an exchange finishes, a small tool-free completion reads the last
 * few messages and lists durable facts about the user. The facts are saved as global memories
 * with `source: 'auto'`, so they are injected like any other memory (see `MemoryManager.forPrompt`).
 *
 * Nothing here ever runs on the chat path: `extractFromExchange` is called fire-and-forget after
 * the reply is saved and contains every failure.
 *
 * The parsing, dedupe and pruning rules are pure functions so they can be unit tested.
 */
import Memory, { type MemoryType } from '@/database/models/Memory';
import type { LLMProvider } from '@/utils/AiProviders';
import getEmbedder from '@/utils/Embedder';
import OnDeviceEmbedderProvider from '@/utils/Embedder/onDevice';
import { parseThinkingParts } from '@/utils/chat';
import { cosineSimilarity } from './plan';

/** Most facts one exchange may add. */
export const MAX_FACTS_PER_EXCHANGE = 3;
/** Most tokens the extraction may generate. */
export const EXTRACTION_MAX_TOKENS = 160;
/** Cosine similarity at or above which a new fact is a near-duplicate of an existing memory. */
export const DUPLICATE_SIMILARITY = 0.9;
/** Most automatically extracted memories kept - beyond this the oldest unused ones are pruned. */
export const MAX_AUTO_MEMORIES = 100;
/** Characters of each message kept for the extraction prompt. */
const MAX_MESSAGE_CHARS = 600;
/** Most messages (oldest to newest) sent to the extraction model. */
const MAX_MESSAGES = 4;
/** Exchanges shorter than this carry nothing durable worth an extra completion. */
const MIN_EXCHANGE_CHARS = 12;
/** Facts shorter than this are too vague to be worth saving (yes/no answers, single words). */
const MIN_FACT_WORDS = 2;
/** Longer lines are not a single fact and would eat the memory budget. */
export const MAX_FACT_CHARS = 160;
/** Lines the model may add that are not facts: a heading, or a refusal to say anything. */
const NON_FACT_LINE = /^(?:none|nothing|no facts?|n\/a|not applicable)\.?[!.]*$/i;

export type ExchangeMessage = { role: 'user' | 'assistant'; content: string };
export type ExtractionMessage = { role: 'system' | 'user'; content: string };

const EXTRACTION_SYSTEM_PROMPT = `You read one exchange between a user and an AI assistant and list durable facts about the user.

Rules:
- Only facts the user stated or clearly implied about themselves (name, job, location, family, preferences, tools, long-term goals, skills).
- Skip anything temporary (what they are doing right now, how they feel today), one-off questions, and facts about the assistant.
- Each fact must be a short standalone sentence in the third person, e.g. "Prefers concise answers."
- Write at most ${MAX_FACTS_PER_EXCHANGE} facts, one per line, with no numbering, bullets or commentary.
- If there is nothing durable to remember, reply with exactly NONE.`;

/** The messages sent for one extraction: the rules as a system message and the exchange as the user message. */
export function buildExtractionMessages(exchange: ExchangeMessage[]): ExtractionMessage[] {
  const lines = exchange.map((message) => `${message.role === 'user' ? 'User' : 'Assistant'}: ${message.content}`);
  return [
    { role: 'system', content: EXTRACTION_SYSTEM_PROMPT },
    { role: 'user', content: `Exchange:\n${lines.join('\n')}` },
  ];
}

/** The last few text messages of a chat history, without thinking, attachments or empty turns. */
export function exchangeMessages(history: { role?: string; prompt?: unknown; response?: { textResponse?: unknown } | null }[]): ExchangeMessage[] {
  const out: ExchangeMessage[] = [];
  for (const message of history) {
    if (message.role !== 'user') continue;
    const prompt = typeof message.prompt === 'string' ? message.prompt.trim() : '';
    const response = typeof message.response?.textResponse === 'string'
      ? parseThinkingParts(message.response.textResponse).nonThinkingText.trim()
      : '';
    // A prompt whose reply failed or is missing carries no exchange
    if (!prompt || !response) continue;
    out.push({ role: 'user', content: prompt.slice(0, MAX_MESSAGE_CHARS) });
    out.push({ role: 'assistant', content: response.slice(0, MAX_MESSAGE_CHARS) });
  }
  return out.slice(-MAX_MESSAGES);
}

/** Whether an exchange is worth reading for facts at all. */
export function isWorthExtracting(exchange: ExchangeMessage[]): boolean {
  return exchange.length >= 2 && exchange.reduce((sum, message) => sum + message.content.length, 0) >= MIN_EXCHANGE_CHARS;
}

/** Lowercased, punctuation-free form used for exact duplicate checks. */
export function normaliseMemoryText(text: string): string {
  return String(text ?? '')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Turns the model output into memory contents: one per line, bullets/numbering/quotes stripped,
 * chatter like "NONE" dropped, invalid or duplicate lines removed, at most `MAX_FACTS_PER_EXCHANGE`.
 */
export function parseExtractedFacts(raw: string): string[] {
  const text = parseThinkingParts(String(raw ?? '')).nonThinkingText;
  const out: string[] = [];
  const seen = new Set<string>();
  for (const line of text.split(/\r?\n/)) {
    let fact = line
      .trim()
      .replace(/^[-*•–—]\s*/, '')
      .replace(/^\d+\s*[.)]\s*/, '')
      .replace(/^["'“”]\s*|\s*["'“”]$/g, '')
      .trim();
    // Some models prefix facts with "Fact: " or "User: "
    fact = fact.replace(/^(?:fact|user)\s*:\s*/i, '').trim();
    if (!fact || NON_FACT_LINE.test(fact)) continue;
    // A heading alone ("Facts:") is the only other thing the model tends to add
    if (/^[^:]{1,20}:$/.test(fact)) continue;
    if (fact.length > MAX_FACT_CHARS) continue;
    const validation = Memory.validateContent(fact);
    if (!validation.valid) continue;
    if (validation.content.length > MAX_FACT_CHARS) continue;
    if (normaliseMemoryText(validation.content).split(' ').length < MIN_FACT_WORDS) continue;
    const normalised = normaliseMemoryText(validation.content);
    if (!normalised || seen.has(normalised)) continue;
    seen.add(normalised);
    out.push(validation.content);
    if (out.length >= MAX_FACTS_PER_EXCHANGE) break;
  }
  return out;
}

/** Facts already saved, as memory contents. Exact (normalised) matches are always duplicates. */
export function exactDuplicate(fact: string, existing: Pick<MemoryType, 'content'>[]): boolean {
  const needle = normaliseMemoryText(fact);
  if (!needle) return true;
  return existing.some((memory) => normaliseMemoryText(memory.content) === needle);
}

/**
 * Near-duplicates among facts that have embeddings: cosine similarity at or above
 * `DUPLICATE_SIMILARITY`. Facts without an embedding are only checked for exact matches
 * (the embedder is never downloaded just to dedupe).
 */
export function nearDuplicate(fact: string, embedding: number[] | null, existing: Pick<MemoryType, 'content' | 'embedding'>[]): boolean {
  if (!embedding?.length) return false;
  return existing.some((memory) => {
    if (!memory.embedding?.length || memory.embedding.length !== embedding.length) return false;
    return cosineSimilarity(embedding, memory.embedding) >= DUPLICATE_SIMILARITY;
  });
}

/**
 * Filters facts against the existing memories: exact duplicates are dropped, then (when an
 * embedding is available for the fact) near-duplicates. `embedded` maps a fact to its vector.
 * Keeps the first of any duplicates within the new facts too.
 */
export function newFacts(
  facts: string[],
  existing: Pick<MemoryType, 'content' | 'embedding'>[],
  embedded: Map<string, number[] | null> = new Map(),
): string[] {
  const kept: string[] = [];
  const seen = new Set<string>();
  const accepted: Pick<MemoryType, 'content' | 'embedding'>[] = [];
  for (const fact of facts) {
    const normalised = normaliseMemoryText(fact);
    if (!normalised || seen.has(normalised)) continue;
    const embedding = embedded.get(fact) ?? null;
    if (exactDuplicate(fact, existing) || exactDuplicate(fact, accepted)) continue;
    if (nearDuplicate(fact, embedding, existing) || nearDuplicate(fact, embedding, accepted)) continue;
    seen.add(normalised);
    accepted.push({ content: fact, embedding });
    kept.push(fact);
  }
  return kept;
}

/**
 * Which automatic memories to delete once there are more than `max` of them. Never-injected
 * memories go first, oldest first; then the rest by how long ago they were last injected. A
 * memory that gets used is therefore kept longer than one that never is, whatever their ages.
 */
export function autoMemoriesToPrune(autoMemories: Pick<MemoryType, 'uuid' | 'lastUsedAt' | 'createdAt'>[], max: number = MAX_AUTO_MEMORIES): string[] {
  const excess = autoMemories.length - max;
  if (excess <= 0) return [];
  const oldestFirst = [...autoMemories].sort((a, b) => {
    const usedA = a.lastUsedAt !== null;
    const usedB = b.lastUsedAt !== null;
    if (usedA !== usedB) return usedA ? 1 : -1;
    const diff = usedA ? (a.lastUsedAt as number) - (b.lastUsedAt as number) : a.createdAt - b.createdAt;
    return diff !== 0 ? diff : a.createdAt - b.createdAt;
  });
  return oldestFirst.slice(0, excess).map((memory) => memory.uuid);
}

/** Appends a fact to `MemoryManager` storage as an auto global memory. Injected by tests. */
export type SaveAutoFact = (content: string, embedding: number[] | null) => Promise<MemoryType | null>;

/**
 * Reads the exchange, asks the provider for durable facts and saves the ones that are new.
 * Returns the facts it saved. Never throws: a failed extraction is logged and forgotten.
 */
export class MemoryExtractor {
  static log(text: string, ...args: any[]) {
    console.log(`\x1b[35m[MemoryExtractor]\x1b[0m ${text}`, ...args);
  }

  /** Runs one extraction pass for the exchange that just finished. Fire-and-forget from the chat handler. */
  static async extractFromExchange({
    provider,
    history,
    existing,
    save,
  }: {
    provider: Pick<LLMProvider, 'utilityCompletion'>;
    /** Chats that may hold the exchange (oldest first) - typically the history plus the reply just saved. */
    history: Parameters<typeof exchangeMessages>[0];
    /** Current global memories, for dedupe and explicit checks. */
    existing: Pick<MemoryType, 'content' | 'embedding'>[];
    save: SaveAutoFact;
  }): Promise<string[]> {
    try {
      const exchange = exchangeMessages(history);
      if (!isWorthExtracting(exchange)) return [];

      const messages = buildExtractionMessages(exchange);
      const raw = await provider.utilityCompletion(messages, { maxTokens: EXTRACTION_MAX_TOKENS });
      const facts = parseExtractedFacts(raw);
      if (!facts.length) return [];

      // Near-duplicate checks only when the embedder is already on the device - never download for this
      const embedded = new Map<string, number[] | null>();
      if (await OnDeviceEmbedderProvider.isModelDownloaded()) {
        for (const fact of facts) {
          try {
            const vector = await getEmbedder('native').embed(fact, 'embed_document');
            embedded.set(fact, vector?.length ? vector : null);
          } catch (error) {
            this.log('failed to embed a candidate fact - exact match only', error);
            embedded.set(fact, null);
          }
        }
      }

      const accepted = newFacts(facts, existing, embedded);
      const saved: string[] = [];
      for (const fact of accepted) {
        try {
          const memory = await save(fact, embedded.get(fact) ?? null);
          if (memory) saved.push(fact);
        } catch (error) {
          this.log('failed to save an extracted fact', error);
        }
      }
      if (saved.length) this.log(`saved ${saved.length} automatic memor${saved.length === 1 ? 'y' : 'ies'}: ${saved.join(' | ')}`);
      return saved;
    } catch (error) {
      this.log('automatic memory extraction failed', error);
      return [];
    }
  }
}
