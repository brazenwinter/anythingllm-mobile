jest.mock('@/database/models/Memory', () => ({
  __esModule: true,
  default: {
    maxContentLength: 300,
    minContentLength: 2,
    validateContent: (value: unknown) => {
      const content = typeof value === 'string' ? value.replace(/\s+/g, ' ').trim() : '';
      const valid = !!content && content.length >= 2 && content.length <= 300;
      return { valid, error: valid ? '' : 'invalid', content };
    },
    find: jest.fn(async () => []),
    forWorkspace: jest.fn(async () => ({ global: [], workspace: [] })),
    create: jest.fn(),
    setEmbedding: jest.fn(async () => true),
    deleteByUuid: jest.fn(async () => true),
    markUsed: jest.fn(async () => {}),
  },
}));
jest.mock('@/store/UIStore', () => ({ __esModule: true, default: { getFromStorage: jest.fn(), setToStorage: jest.fn(), emitter: { emit: jest.fn() } } }));
jest.mock('@/utils/Telemetry', () => ({ __esModule: true, default: { logEvent: jest.fn(), CUSTOM_EVENTS: { ACTIONS: { MEMORIES_ENABLED: 'memories_enabled', MEMORIES_AUTO_ENABLED: 'memories_auto_enabled', MEMORY_SAVED: 'memory_saved' } } } }));
jest.mock('@/utils/Embedder', () => ({ __esModule: true, default: jest.fn(async () => ({ embed: jest.fn(async () => [1, 0]) })) }));
jest.mock('@/utils/Embedder/onDevice', () => ({ __esModule: true, default: { isModelDownloaded: jest.fn(async () => false) } }));
jest.mock('@/utils/DocumentReranker', () => ({ __esModule: true, default: jest.fn() }));
jest.mock('@/i18n', () => ({ __esModule: true, default: { t: (key: string) => key } }));
jest.mock('@/utils/chat', () => ({ parseThinkingParts: (text: string) => ({ nonThinkingText: text.trim(), thinkingText: '', isCompleteThought: true }) }));

import Memory from '@/database/models/Memory';
import uiStore from '@/store/UIStore';
import getEmbedder from '@/utils/Embedder';
import OnDeviceEmbedderProvider from '@/utils/Embedder/onDevice';
import MemoryManager from '../index';
import { MAX_AUTO_MEMORIES } from '../auto';

const mockGetFromStorage = (uiStore as any).getFromStorage as jest.Mock;
const mockSetToStorage = (uiStore as any).setToStorage as jest.Mock;
const mockCreate = Memory.create as jest.Mock;
const mockFind = Memory.find as jest.Mock;
const mockDeleteByUuid = Memory.deleteByUuid as jest.Mock;

const memory = (overrides: Record<string, any> = {}) => ({
  uuid: `m-${Math.random().toString(36).slice(2)}`,
  scope: 'global',
  workspaceSlug: null,
  content: 'fact',
  embedding: null,
  source: 'auto',
  lastUsedAt: null,
  createdAt: 1,
  updatedAt: 1,
  ...overrides,
});

/** Makes getFromStorage answer by key, like the real store. */
function storage(values: Record<string, any>) {
  mockGetFromStorage.mockImplementation(async (key: string, fallback: any) => (key in values ? values[key] : fallback));
}

beforeEach(() => {
  jest.clearAllMocks();
  mockCreate.mockImplementation(async ({ content, source }: any) => memory({ content, source }));
  mockDeleteByUuid.mockResolvedValue(true);
});

describe('automatic memory settings', () => {
  it('defaults to off', async () => {
    storage({});
    expect(await MemoryManager.getAutoSettings()).toEqual({ enabled: false });
    expect(await MemoryManager.shouldAutoExtract()).toBe(false);
  });

  it('enabling the automatic toggle also enables memories', async () => {
    storage({ memories: { enabled: false } });
    await MemoryManager.setAutoEnabled(true);
    expect(mockSetToStorage).toHaveBeenCalledWith('memoryAuto', { enabled: true });
    expect(mockSetToStorage).toHaveBeenCalledWith('memories', { enabled: true });
  });

  it('only extracts when both switches are on', async () => {
    storage({ memories: { enabled: true }, memoryAuto: { enabled: false } });
    expect(await MemoryManager.shouldAutoExtract()).toBe(false);
    storage({ memories: { enabled: false }, memoryAuto: { enabled: true } });
    expect(await MemoryManager.shouldAutoExtract()).toBe(false);
    storage({ memories: { enabled: true }, memoryAuto: { enabled: true } });
    expect(await MemoryManager.shouldAutoExtract()).toBe(true);
  });
});

describe('rememberExchange', () => {
  const history = [
    { role: 'user', prompt: 'I work as a nurse in Leeds and prefer short answers', response: { textResponse: 'Noted.' } },
  ] as any;

  it('does nothing while automatic memories are off', async () => {
    storage({ memories: { enabled: true }, memoryAuto: { enabled: false } });
    const provider = { utilityCompletion: jest.fn(async () => 'Works as a nurse.') };
    expect(await MemoryManager.rememberExchange({ provider, history })).toEqual([]);
    expect(provider.utilityCompletion).not.toHaveBeenCalled();
    expect(mockCreate).not.toHaveBeenCalled();
  });

  it('saves extracted facts as global auto memories', async () => {
    storage({ memories: { enabled: true }, memoryAuto: { enabled: true } });
    mockFind.mockResolvedValue([memory({ source: 'user', content: 'Lives in Leeds.' })]);
    const provider = { utilityCompletion: jest.fn(async () => 'Works as a nurse.\nLives in Leeds.') };
    expect(await MemoryManager.rememberExchange({ provider, history })).toEqual(['Works as a nurse.']);
    expect(mockCreate).toHaveBeenCalledWith({ content: 'Works as a nurse.', scope: 'global', source: 'auto' });
  });

  it('stores the embedding of an extracted fact when the embedder was used', async () => {
    storage({ memories: { enabled: true }, memoryAuto: { enabled: true } });
    mockFind.mockResolvedValue([]);
    (OnDeviceEmbedderProvider.isModelDownloaded as jest.Mock).mockResolvedValue(true);
    (getEmbedder as jest.Mock).mockReturnValue({ embed: jest.fn(async () => [0.5, 0.5]) });
    const provider = { utilityCompletion: jest.fn(async () => 'Works as a nurse.') };
    await MemoryManager.rememberExchange({ provider, history });
    expect(Memory.setEmbedding).toHaveBeenCalledWith(expect.any(String), [0.5, 0.5]);
  });

  it('never throws when the completion fails', async () => {
    storage({ memories: { enabled: true }, memoryAuto: { enabled: true } });
    mockFind.mockResolvedValue([]);
    const provider = { utilityCompletion: jest.fn(async () => { throw new Error('boom'); }) };
    await expect(MemoryManager.rememberExchange({ provider, history })).resolves.toEqual([]);
  });

  it('prunes never-used auto memories over the cap', async () => {
    storage({ memories: { enabled: true }, memoryAuto: { enabled: true } });
    // The row the new fact is saved as, as the database would return it on the prune read
    const savedRow = memory({ uuid: 'new', content: 'Works as a nurse.', createdAt: MAX_AUTO_MEMORIES });
    mockCreate.mockResolvedValue(savedRow);
    // One more than the cap once the new fact is added
    const many = Array.from({ length: MAX_AUTO_MEMORIES }, (_, i) => memory({ uuid: `old-${i}`, createdAt: i }));
    mockFind.mockImplementation(async (where: any[]) => (where.length === 1 ? [] : [...many, savedRow]));
    const provider = { utilityCompletion: jest.fn(async () => 'Works as a nurse.') };
    expect(await MemoryManager.rememberExchange({ provider, history })).toEqual(['Works as a nurse.']);
    expect(mockDeleteByUuid).toHaveBeenCalledTimes(1);
    expect(mockDeleteByUuid).toHaveBeenCalledWith('old-0');
  });
});

describe('forPrompt', () => {
  it('marks the injected memories as used', async () => {
    storage({ memories: { enabled: true } });
    (Memory.forWorkspace as jest.Mock).mockResolvedValue({
      global: [{ uuid: 'g1', content: 'Lives in London.', embedding: null, createdAt: 1 }],
      workspace: [],
    });
    await MemoryManager.forPrompt({ workspaceSlug: 'ws', userPrompt: 'hello there', budgetTokens: 500 });
    expect(Memory.markUsed).toHaveBeenCalledWith(['g1']);
  });
});
