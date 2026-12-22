jest.mock('@/database/models/Memory', () => {
  const actual = { maxContentLength: 300, minContentLength: 2 };
  return {
    __esModule: true,
    default: {
      ...actual,
      validateContent: (value: unknown) => {
        const content = typeof value === 'string' ? value.replace(/\s+/g, ' ').trim() : '';
        let error = '';
        if (typeof value !== 'string') error = 'not text';
        else if (content.length < actual.minContentLength) error = 'too short';
        else if (content.length > actual.maxContentLength) error = 'too long';
        return { valid: !error, error, content };
      },
    },
  };
});
jest.mock('@/utils/Embedder', () => ({ __esModule: true, default: jest.fn() }));
jest.mock('@/utils/Embedder/onDevice', () => ({
  __esModule: true,
  default: { isModelDownloaded: jest.fn(async () => false) },
}));

import getEmbedder from '@/utils/Embedder';
import OnDeviceEmbedderProvider from '@/utils/Embedder/onDevice';
import {
  autoMemoriesToPrune,
  buildExtractionMessages,
  DUPLICATE_SIMILARITY,
  exchangeMessages,
  isWorthExtracting,
  MAX_AUTO_MEMORIES,
  MAX_FACTS_PER_EXCHANGE,
  MemoryExtractor,
  nearDuplicate,
  newFacts,
  normaliseMemoryText,
  parseExtractedFacts,
} from '../auto';

const mockEmbedderDownloaded = OnDeviceEmbedderProvider.isModelDownloaded as jest.Mock;
const mockGetEmbedder = getEmbedder as jest.Mock;

beforeEach(() => {
  jest.clearAllMocks();
  mockEmbedderDownloaded.mockResolvedValue(false);
});

describe('parseExtractedFacts', () => {
  it('reads one fact per line, stripping bullets, numbering, quotes and prefixes', () => {
    expect(parseExtractedFacts('1. Prefers concise answers.\n- Lives in London.')).toEqual([
      'Prefers concise answers.',
      'Lives in London.',
    ]);
    expect(parseExtractedFacts('* "Works as a nurse."\nUser: Has two cats.')).toEqual([
      'Works as a nurse.',
      'Has two cats.',
    ]);
  });

  it('skips headings and non-fact lines', () => {
    const raw = 'Facts:\nFact: Runs Linux on the desktop.\nNo facts.';
    expect(parseExtractedFacts(raw)).toEqual(['Runs Linux on the desktop.']);
  });

  it('returns nothing for NONE and other empty replies', () => {
    expect(parseExtractedFacts('NONE')).toEqual([]);
    expect(parseExtractedFacts('none.')).toEqual([]);
    expect(parseExtractedFacts('  \n\n ')).toEqual([]);
  });

  it('drops lines that fail memory validation and duplicates within one reply', () => {
    const raw = 'ok\nx\nx\nPrefers dark mode.\nprefers dark mode!\n' + 'a'.repeat(400);
    // 'x' is too short, the long line is over the memory limit, the second 'prefers dark mode!' is a duplicate
    expect(parseExtractedFacts(raw)).toEqual(['Prefers dark mode.']);
  });

  it('drops lines too long for a short memory', () => {
    const raw = 'Short fact here.\n' + 'b'.repeat(200);
    expect(parseExtractedFacts(raw)).toEqual(['Short fact here.']);
  });

  it(`keeps at most ${MAX_FACTS_PER_EXCHANGE} facts`, () => {
    const raw = 'First fact here.\nSecond fact here.\nThird fact here.\nFourth fact here.';
    expect(MAX_FACTS_PER_EXCHANGE).toBe(3);
    expect(parseExtractedFacts(raw)).toEqual(['First fact here.', 'Second fact here.', 'Third fact here.']);
  });

  it('ignores reasoning left in the output', () => {
    const raw = '<think>maybe: Prefers tea</think>\nDrinks tea every morning.';
    expect(parseExtractedFacts(raw)).toEqual(['Drinks tea every morning.']);
  });
});

describe('normaliseMemoryText', () => {
  it('lowercases and drops punctuation and extra spaces', () => {
    expect(normaliseMemoryText('  Prefers   Dark-Mode! ')).toBe('prefers dark mode');
    expect(normaliseMemoryText('Works at Acme, Inc.')).toBe('works at acme inc');
    expect(normaliseMemoryText('Uses C++ and Rust.')).toBe('uses c and rust');
  });
});

describe('exchangeMessages / isWorthExtracting', () => {
  const chat = (prompt: string, reply: string | undefined, extra: Record<string, any> = {}) =>
    ({ role: 'user', prompt, response: reply === undefined ? undefined : { textResponse: reply }, ...extra }) as any;

  it('builds user and assistant messages without thinking, images or empty turns', () => {
    const history = [
      chat('What is my name?', '<think>hmm</think>You said it is Sam.', { response: { textResponse: '<think>hmm</think>You said it is Sam.', attachments: [{ type: 'image' }] } as any }),
      chat('', 'ignored'),
    ];
    expect(exchangeMessages(history)).toEqual([
      { role: 'user', content: 'What is my name?' },
      { role: 'assistant', content: 'You said it is Sam.' },
    ]);
  });

  it('keeps only the last few messages and truncates long ones', () => {
    const history = [1, 2, 3].map((n) => chat(`prompt ${n}`, `reply ${n}`)).concat([chat('last prompt', 'x'.repeat(2000))]);
    const out = exchangeMessages(history);
    expect(out.length).toBeLessThanOrEqual(4);
    expect(out[out.length - 1].content.length).toBeLessThanOrEqual(600);
  });

  it('needs a user message, a reply and some substance', () => {
    expect(isWorthExtracting([])).toBe(false);
    expect(isWorthExtracting([{ role: 'user', content: 'hi' }])).toBe(false);
    expect(isWorthExtracting([{ role: 'user', content: 'ok' }, { role: 'assistant', content: 'ok' }])).toBe(false);
    expect(isWorthExtracting([{ role: 'user', content: 'I moved to Leeds last year' }, { role: 'assistant', content: 'Nice.' }])).toBe(true);
  });
});

describe('buildExtractionMessages', () => {
  it('sends the rules as a system message and the exchange as the user message', () => {
    const messages = buildExtractionMessages([{ role: 'user', content: 'I use Neovim.' }, { role: 'assistant', content: 'Good choice.' }]);
    expect(messages).toHaveLength(2);
    expect(messages[0].role).toBe('system');
    expect(messages[0].content).toContain('NONE');
    expect(messages[1].role).toBe('user');
    expect(messages[1].content).toContain('User: I use Neovim.');
    expect(messages[1].content).toContain('Assistant: Good choice.');
  });
});

describe('newFacts / dedupe', () => {
  const existing = [
    { content: 'Lives in London.', embedding: [1, 0, 0] },
    { content: 'Prefers concise answers.', embedding: null },
  ];

  it('drops exact duplicates regardless of case and punctuation', () => {
    expect(newFacts(['lives in london', 'Uses Neovim.'], existing)).toEqual(['Uses Neovim.']);
  });

  it('drops near duplicates by embedding similarity when a vector is available', () => {
    const near = Math.cos(Math.acos(DUPLICATE_SIMILARITY) * 0.5); // similarity well above the threshold
    const embedded = new Map<string, number[] | null>([['Lives in London, England.', [near, Math.sqrt(1 - near * near), 0]]]);
    expect(nearDuplicate('Lives in London, England.', embedded.get('Lives in London, England.')!, existing)).toBe(true);
    expect(newFacts(['Lives in London, England.'], existing, embedded)).toEqual([]);
  });

  it('keeps a distinct fact with a different embedding', () => {
    const embedded = new Map<string, number[] | null>([['Owns two cats.', [0, 1, 0]]]);
    expect(newFacts(['Owns two cats.'], existing, embedded)).toEqual(['Owns two cats.']);
  });

  it('never treats a fact without an embedding as a near duplicate', () => {
    expect(nearDuplicate('Owns two cats.', null, existing)).toBe(false);
    expect(newFacts(['Owns two cats.'], existing, new Map([['Owns two cats.', null]]))).toEqual(['Owns two cats.']);
  });

  it('drops duplicates within the new facts too', () => {
    expect(newFacts(['Uses Neovim.', 'uses neovim'], existing)).toEqual(['Uses Neovim.']);
  });
});

describe('autoMemoriesToPrune', () => {
  const memory = (uuid: string, lastUsedAt: number | null, createdAt: number) => ({ uuid, lastUsedAt, createdAt });

  it('keeps everything while the set is within the cap', () => {
    expect(autoMemoriesToPrune([memory('a', null, 1), memory('b', null, 2)], MAX_AUTO_MEMORIES)).toEqual([]);
  });

  it('prunes never-used memories first, oldest first', () => {
    const auto = [
      memory('used-recently', 500, 1),
      memory('never-newer', null, 400),
      memory('never-older', null, 3),
      memory('used-old', 100, 2),
    ];
    expect(autoMemoriesToPrune(auto, 2)).toEqual(['never-older', 'never-newer']);
  });

  it('then prunes the least recently used ones', () => {
    const auto = [
      memory('used-today', 1000, 1),
      memory('used-old', 50, 2),
      memory('used-yesterday', 800, 3),
    ];
    expect(autoMemoriesToPrune(auto, 2)).toEqual(['used-old']);
  });

  it('does not mutate its input', () => {
    const auto = [memory('a', null, 1), memory('b', null, 2)];
    autoMemoriesToPrune(auto, 1);
    expect(auto.map((m) => m.uuid)).toEqual(['a', 'b']);
  });
});

describe('MemoryExtractor.extractFromExchange', () => {
  const history = [
    { role: 'user', prompt: 'I am a nurse in Leeds and I prefer short answers', response: { textResponse: 'Noted, short answers it is.' } },
  ] as any;

  it('asks the model with a small token budget and saves the new facts', async () => {
    const provider = { utilityCompletion: jest.fn(async () => 'Works as a nurse.\nLives in Leeds.') };
    const save = jest.fn(async (content: string) => ({ content }) as any);
    const saved = await MemoryExtractor.extractFromExchange({ provider, history, existing: [], save });
    expect(saved).toEqual(['Works as a nurse.', 'Lives in Leeds.']);
    expect(provider.utilityCompletion).toHaveBeenCalledWith(expect.any(Array), { maxTokens: 160 });
    expect(save).toHaveBeenCalledTimes(2);
    // Without the embedder downloaded no embedding is computed and the embedder is not loaded
    expect(mockGetEmbedder).not.toHaveBeenCalled();
    expect(save).toHaveBeenCalledWith('Works as a nurse.', null);
  });

  it('skips the model for an exchange with nothing worth reading', async () => {
    const provider = { utilityCompletion: jest.fn(async () => 'Never.') };
    const save = jest.fn();
    expect(await MemoryExtractor.extractFromExchange({ provider, history: [], existing: [], save })).toEqual([]);
    expect(provider.utilityCompletion).not.toHaveBeenCalled();
  });

  it('skips facts already saved', async () => {
    const provider = { utilityCompletion: jest.fn(async () => 'Works as a nurse.\nLives in Leeds.') };
    const save = jest.fn(async (content: string) => ({ content }) as any);
    const saved = await MemoryExtractor.extractFromExchange({ provider, history, existing: [{ content: 'works as a nurse', embedding: null }], save });
    expect(saved).toEqual(['Lives in Leeds.']);
  });

  it('embeds and dedupes by similarity only when the embedder is already on the device', async () => {
    mockEmbedderDownloaded.mockResolvedValue(true);
    const embed = jest.fn(async (text: string) => (text.startsWith('Works') ? [1, 0, 0] : [0, 1, 0]));
    mockGetEmbedder.mockReturnValue({ embed });
    const provider = { utilityCompletion: jest.fn(async () => 'Works as a nurse.\nLives in Leeds.') };
    const save = jest.fn(async (content: string, embedding: number[] | null) => ({ content, embedding }) as any);
    const saved = await MemoryExtractor.extractFromExchange({
      provider,
      history,
      existing: [{ content: 'Is a nurse.', embedding: [0.99, 0.14, 0] }],
      save,
    });
    expect(saved).toEqual(['Lives in Leeds.']);
    expect(save).toHaveBeenCalledWith('Lives in Leeds.', [0, 1, 0]);
  });

  it('never throws when the completion or a save fails', async () => {
    const provider = { utilityCompletion: jest.fn(async () => { throw new Error('model busy'); }) };
    expect(await MemoryExtractor.extractFromExchange({ provider, history, existing: [], save: jest.fn() })).toEqual([]);

    const providerTwo = { utilityCompletion: jest.fn(async () => 'Works as a nurse.\nLives in Leeds.') };
    const save = jest.fn(async (content: string) => {
      if (content.startsWith('Works')) throw new Error('db error');
      return { content } as any;
    });
    expect(await MemoryExtractor.extractFromExchange({ provider: providerTwo, history, existing: [], save })).toEqual(['Lives in Leeds.']);
  });

  it('handles an embedder failure by falling back to exact-match dedupe', async () => {
    mockEmbedderDownloaded.mockResolvedValue(true);
    mockGetEmbedder.mockReturnValue({ embed: jest.fn(async () => { throw new Error('no model'); }) });
    const provider = { utilityCompletion: jest.fn(async () => 'Works as a nurse.') };
    const save = jest.fn(async (content: string, embedding: number[] | null) => ({ content, embedding }) as any);
    const saved = await MemoryExtractor.extractFromExchange({ provider, history, existing: [], save });
    expect(saved).toEqual(['Works as a nurse.']);
    expect(save).toHaveBeenCalledWith('Works as a nurse.', null);
  });
});
