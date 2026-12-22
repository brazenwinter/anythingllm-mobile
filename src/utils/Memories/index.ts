import Memory, { type MemoryScope, type MemoryType } from '@/database/models/Memory';
import type { LLMProvider } from '@/utils/AiProviders';
import uiStore from '@/store/UIStore';
import getEmbedder from '@/utils/Embedder';
import OnDeviceEmbedderProvider from '@/utils/Embedder/onDevice';
import DocumentReranker from '@/utils/DocumentReranker';
import Telemetry from '@/utils/Telemetry';
import i18n from '@/i18n';
import {
  cosineSimilarity,
  fitScoredMemories,
  planMemories,
  renderPromptMemoryBlock,
  renderSystemMemoryBlock,
  type MemoryPlan,
} from './plan';
import { autoMemoriesToPrune, MemoryExtractor, MAX_AUTO_MEMORIES } from './auto';

export type MemorySettings = { enabled: boolean };
export const DEFAULT_MEMORY_SETTINGS: MemorySettings = { enabled: false };

/** Automatic memories: facts about the user extracted in the background while chatting. Off by default. */
export type AutoMemorySettings = { enabled: boolean };
export const DEFAULT_AUTO_MEMORY_SETTINGS: AutoMemorySettings = { enabled: false };
/** Storage key for the automatic memory toggle (same pattern as `memories`). */
export const AUTO_MEMORY_STORAGE_KEY = 'memoryAuto';

/** Emitted on `uiStore.emitter` whenever a memory is created, edited or removed. Payload: `{ scope, workspaceSlug }`. */
export const MEMORIES_CHANGED_EVENT = 'memoriesChanged';

/** What `forPrompt` hands the provider: already rendered, ready to drop into the messages. */
export type PromptMemories = {
  /** Block appended to the system prompt (global + workspace memories that fit), or `null`. */
  systemBlock: string | null;
  /** Block prepended to the user message with per-prompt retrieved workspace memories, or `null`. */
  promptBlock: string | null;
  /** How many memories went where - for logs and status lines. */
  counts: { system: number; prompt: number; dropped: number };
};

const EMPTY_PROMPT_MEMORIES: PromptMemories = { systemBlock: null, promptBlock: null, counts: { system: 0, prompt: 0, dropped: 0 } };

/**
 * Memories: short facts about the user or a workspace, injected into prompts.
 *
 * The user types each memory, picks whether it is global (about them - name, job, preferences)
 * or scoped to one workspace, and can switch the whole feature off, in which case no memory
 * touches a prompt. With `autoMemories` on (a second, separate switch, off by default) a
 * background job also extracts durable facts about the user from each finished exchange and saves
 * them as global memories with `source: 'auto'` - see `./auto`. The master switch stays the
 * injection gate: no master switch, no memories injected and no extraction.
 *
 * Placement is decided per prompt by `planMemories` with a provider supplied token budget:
 *  - global memories always ride in the system prompt;
 *  - workspace memories join them while the set fits the budget (stable prefix, no per-turn work);
 *  - once the workspace set outgrows the budget (or global memories alone overflow it) only the
 *    memories relevant to the prompt are retrieved (cosine over stored embeddings, cross-encoder
 *    rerank when available) and prepended to the user message so the system prompt - and any
 *    provider prompt cache - stays untouched.
 *
 * Embeddings are computed on save when the on-device embedder is already downloaded and are
 * otherwise backfilled the first time retrieval actually needs them. Storage is plain SQLite
 * (see `database/models/Memory`) - nothing is created on the device until the first memory is saved.
 */
export default class MemoryManager {
  /** Cosine floor for a workspace memory to be considered for a prompt. Embeddings are nomic query/document pairs. */
  static RETRIEVAL_MIN_SIMILARITY = 0.55;
  /** Max memories the retrieval path will ever attach to one prompt (before the token budget trims further). */
  static RETRIEVAL_TOP_K = 4;
  /** Prompts shorter than this are too vague to retrieve against. */
  static RETRIEVAL_MIN_PROMPT_LENGTH = 8;

  static log(text: string, ...args: any[]) {
    console.log(`\x1b[36m[MemoryManager]\x1b[0m ${text}`, ...args);
  }

  // ---------------------------------------------------------------------------------------------
  // Settings
  // ---------------------------------------------------------------------------------------------

  static async getSettings(): Promise<MemorySettings> {
    const stored = await uiStore.getFromStorage<Partial<MemorySettings>>('memories', DEFAULT_MEMORY_SETTINGS);
    return { ...DEFAULT_MEMORY_SETTINGS, ...(stored ?? {}) };
  }

  static async isEnabled(): Promise<boolean> {
    return (await this.getSettings()).enabled;
  }

  static async setEnabled(enabled: boolean): Promise<MemorySettings> {
    const settings = { ...(await this.getSettings()), enabled };
    await uiStore.setToStorage('memories', settings);
    if (enabled) Telemetry.logEvent(Telemetry.CUSTOM_EVENTS.ACTIONS.MEMORIES_ENABLED);
    this.log(`memories ${enabled ? 'enabled' : 'disabled'}`);
    return settings;
  }

  static async getAutoSettings(): Promise<AutoMemorySettings> {
    const stored = await uiStore.getFromStorage<Partial<AutoMemorySettings>>(AUTO_MEMORY_STORAGE_KEY, DEFAULT_AUTO_MEMORY_SETTINGS);
    return { ...DEFAULT_AUTO_MEMORY_SETTINGS, ...(stored ?? {}) };
  }

  /**
   * Automatic memories only produce anything while the feature itself is on - enabling the
   * automatic toggle also enables memories, so the two switches never disagree.
   */
  static async setAutoEnabled(enabled: boolean): Promise<AutoMemorySettings> {
    const settings: AutoMemorySettings = { ...(await this.getAutoSettings()), enabled };
    await uiStore.setToStorage(AUTO_MEMORY_STORAGE_KEY, settings);
    if (enabled) Telemetry.logEvent(Telemetry.CUSTOM_EVENTS.ACTIONS.MEMORIES_AUTO_ENABLED);
    if (enabled && !(await this.isEnabled())) await this.setEnabled(true);
    this.log(`automatic memories ${enabled ? 'enabled' : 'disabled'}`);
    return settings;
  }

  /** Whether a finished exchange should be read for facts: both switches on. */
  static async shouldAutoExtract(): Promise<boolean> {
    try {
      if (!(await this.isEnabled())) return false;
      return (await this.getAutoSettings()).enabled;
    } catch (error) {
      this.log('failed to read automatic memory settings', error);
      return false;
    }
  }

  // ---------------------------------------------------------------------------------------------
  // CRUD (used by the manage-memories sheet)
  // ---------------------------------------------------------------------------------------------

  static list(workspaceSlug: string | null) {
    return Memory.forWorkspace(workspaceSlug);
  }

  static async add({ content, scope, workspaceSlug = null }: { content: string; scope: MemoryScope; workspaceSlug?: string | null }): Promise<MemoryType> {
    const memory = await Memory.create({ content, scope, workspaceSlug });
    Telemetry.logEvent(Telemetry.CUSTOM_EVENTS.ACTIONS.MEMORY_SAVED, { scope });
    this.emitChanged(memory);
    this.embedIfCheap(memory).catch(() => {});
    return memory;
  }

  static async update(uuid: string, content: string): Promise<MemoryType | null> {
    const memory = await Memory.updateContent(uuid, content);
    if (!memory) return null;
    this.emitChanged(memory);
    this.embedIfCheap(memory).catch(() => {});
    return memory;
  }

  static async remove(uuid: string): Promise<boolean> {
    const existing = await Memory.findByUuid(uuid);
    const removed = await Memory.deleteByUuid(uuid);
    if (removed && existing) this.emitChanged(existing);
    return removed;
  }

  // ---------------------------------------------------------------------------------------------
  // Automatic memories (see ./auto)
  // ---------------------------------------------------------------------------------------------

  /**
   * Background extraction for the exchange that just finished. Fire-and-forget: never throws, never
   * blocks the reply, and does nothing unless both memory switches are on. `history` is the chat
   * history including the reply that was just saved.
   */
  static async rememberExchange({
    provider,
    history,
  }: {
    provider: Pick<LLMProvider, 'utilityCompletion'>;
    history: Parameters<typeof MemoryExtractor.extractFromExchange>[0]['history'];
  }): Promise<string[]> {
    try {
      if (!(await this.shouldAutoExtract())) return [];
      const existing = await Memory.find([{ field: 'scope', value: 'global' }]);
      return await MemoryExtractor.extractFromExchange({
        provider,
        history,
        existing,
        save: (content, embedding) => this.addAuto(content, embedding),
      });
    } catch (error) {
      this.log('automatic memory extraction failed', error);
      return [];
    }
  }

  /**
   * Saves one extracted fact as a global auto memory (with its embedding when the embedder is
   * available), then prunes the automatic set down to `MAX_AUTO_MEMORIES` - never-used memories
   * oldest first, then the least recently used.
   */
  private static async addAuto(content: string, embedding: number[] | null): Promise<MemoryType> {
    const memory = await Memory.create({ content, scope: 'global', source: 'auto' });
    if (embedding?.length) {
      try {
        await Memory.setEmbedding(memory.uuid, embedding);
        memory.embedding = embedding;
      } catch (error) {
        this.log('failed to store the embedding of an automatic memory', error);
      }
    }
    this.emitChanged(memory);
    try {
      await this.pruneAutoMemories();
    } catch (error) {
      this.log('failed to prune automatic memories', error);
    }
    return memory;
  }

  private static async pruneAutoMemories(): Promise<void> {
    const auto = await Memory.find([{ field: 'source', value: 'auto' }, { field: 'scope', value: 'global' }]);
    const uuids = autoMemoriesToPrune(auto, MAX_AUTO_MEMORIES);
    if (!uuids.length) return;
    for (const uuid of uuids) await Memory.deleteByUuid(uuid);
    this.log(`pruned ${uuids.length} old automatic memor${uuids.length === 1 ? 'y' : 'ies'}`);
  }

  private static emitChanged(memory: Pick<MemoryType, 'scope' | 'workspaceSlug'>) {
    uiStore.emitter.emit(MEMORIES_CHANGED_EVENT, { scope: memory.scope, workspaceSlug: memory.workspaceSlug });
  }

  // ---------------------------------------------------------------------------------------------
  // Embedding
  // ---------------------------------------------------------------------------------------------

  /**
   * Embed a memory on save, but only when the embedder is already on the device. Saving a note
   * must never kick off an 84MB download - retrieval backfills missing vectors when it needs them.
   */
  private static async embedIfCheap(memory: MemoryType): Promise<void> {
    if (!(await OnDeviceEmbedderProvider.isModelDownloaded())) {
      this.log(`embedder not downloaded - memory ${memory.uuid} will be embedded on first use`);
      return;
    }
    await this.embed(memory);
  }

  private static async embed(memory: MemoryType): Promise<number[] | null> {
    try {
      const embedding = await getEmbedder('native').embed(memory.content, 'embed_document');
      if (!embedding?.length) return null;
      await Memory.setEmbedding(memory.uuid, embedding);
      this.log(`embedded memory ${memory.uuid} (${embedding.length} dims): "${memory.content.slice(0, 60)}"`);
      return embedding;
    } catch (error) {
      this.log(`failed to embed memory ${memory.uuid}`, error);
      return null;
    }
  }

  /** Ensure every candidate has a vector, embedding the ones that were saved before the embedder existed. */
  private static async backfillEmbeddings(memories: MemoryType[]): Promise<MemoryType[]> {
    const out: MemoryType[] = [];
    for (const memory of memories) {
      if (memory.embedding?.length) {
        out.push(memory);
        continue;
      }
      const embedding = await this.embed(memory);
      if (embedding) out.push({ ...memory, embedding });
    }
    return out;
  }

  // ---------------------------------------------------------------------------------------------
  // Prompt assembly
  // ---------------------------------------------------------------------------------------------

  /**
   * Everything a provider needs to inject memories for one prompt. Cheap in the common case: one
   * SQLite read and string concatenation. The embedder and reranker only run when the workspace
   * set has outgrown the budget.
   *
   * @param budgetTokens - tokens the always-on memory block may take in the system prompt. Providers
   *   size this to their window (see `BaseOpenAILikeProvider.memoryTokenBudget`).
   */
  static async forPrompt({
    workspaceSlug,
    userPrompt,
    budgetTokens,
    onStatus,
  }: {
    workspaceSlug: string | null;
    userPrompt: string;
    budgetTokens: number;
    onStatus?: (status: string) => void;
  }): Promise<PromptMemories> {
    try {
      if (!(await this.isEnabled())) return EMPTY_PROMPT_MEMORIES;
      const { global, workspace } = await Memory.forWorkspace(workspaceSlug);
      if (!global.length && !workspace.length) return EMPTY_PROMPT_MEMORIES;

      const plan = planMemories({ global, workspace, budgetTokens });
      const retrieved = plan.retrieval ? await this.retrieve(plan, userPrompt, onStatus) : [];

      const systemBlock = renderSystemMemoryBlock(plan.system);
      const promptBlock = renderPromptMemoryBlock(retrieved);
      // Remember what was actually injected so automatic pruning keeps the memories that get used
      if (systemBlock || promptBlock) {
        Memory.markUsed([...plan.system.global, ...plan.system.workspace, ...retrieved].map((memory) => memory.uuid)).catch(() => {});
      }
      const counts = {
        system: plan.system.global.length + plan.system.workspace.length,
        prompt: retrieved.length,
        dropped: plan.dropped.length,
      };
      this.log(`memories for prompt`, { ...counts, budgetTokens, retrievalMode: !!plan.retrieval });
      return { systemBlock, promptBlock, counts };
    } catch (error) {
      this.log('failed to assemble memories - sending prompt without them', error);
      return EMPTY_PROMPT_MEMORIES;
    }
  }

  /**
   * Per-prompt retrieval over the memories that did not fit the always-on block.
   * Cosine over the stored embeddings picks the candidates, the cross-encoder (when downloaded)
   * orders them, and the token budget trims the tail. Never triggers the embedder download: a chat
   * turn must not stall on an 84MB fetch, so without the model the prompt simply goes out without them.
   */
  private static async retrieve(plan: MemoryPlan, userPrompt: string, onStatus?: (status: string) => void): Promise<MemoryType[]> {
    if (!plan.retrieval) return [];
    if (userPrompt.trim().length < this.RETRIEVAL_MIN_PROMPT_LENGTH) return [];
    if (!(await OnDeviceEmbedderProvider.isModelDownloaded())) {
      this.log(`embedder not downloaded - skipping retrieval over ${plan.retrieval.candidates.length} memories`);
      return [];
    }

    onStatus?.(i18n.t('chat.status.recalling_notes'));
    const candidates = await this.backfillEmbeddings(plan.retrieval.candidates as MemoryType[]);
    if (!candidates.length) return [];

    const queryVector = await getEmbedder('native').embed(userPrompt, 'query');
    if (!queryVector?.length) return [];

    const all = candidates
      .map((memory) => ({ memory, similarity: cosineSimilarity(queryVector, memory.embedding as number[]) }))
      .sort((a, b) => b.similarity - a.similarity);
    this.log(
      `retrieval for "${userPrompt.slice(0, 50)}..." (floor ${this.RETRIEVAL_MIN_SIMILARITY}):\n  ` +
      all.map(({ memory, similarity }) => `[${similarity.toFixed(3)}${similarity >= this.RETRIEVAL_MIN_SIMILARITY ? ' ✓' : '  '}] ${memory.content.slice(0, 60)}`).join('\n  '),
    );
    const scored = all.filter(({ similarity }) => similarity >= this.RETRIEVAL_MIN_SIMILARITY);
    if (!scored.length) {
      this.log('no workspace memory cleared the similarity floor for this prompt');
      return [];
    }

    let ordered = scored.map(({ memory }) => memory);
    const reranker = new DocumentReranker();
    if (ordered.length > 1 && (await reranker.isModelReady())) {
      const reranked = await reranker.rerank(
        userPrompt,
        scored.map(({ memory, similarity }) => ({ id: 0, score: 1 - similarity, metadata: { content: memory.content, uuid: memory.uuid } })),
        this.RETRIEVAL_TOP_K,
      );
      const byUuid = new Map(ordered.map((memory) => [memory.uuid, memory]));
      ordered = reranked.map((r) => byUuid.get(String(r.metadata.uuid))).filter((m): m is MemoryType => !!m);
    } else {
      ordered = ordered.slice(0, this.RETRIEVAL_TOP_K);
    }

    const kept = fitScoredMemories(ordered, plan.retrieval.budgetTokens);
    this.log(`attaching ${kept.length} of ${scored.length} candidate memories (budget ${plan.retrieval.budgetTokens} tokens):\n  ` + kept.map((m) => `- ${m.content.slice(0, 60)}`).join('\n  '));
    return kept;
  }
}
