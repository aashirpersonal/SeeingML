export const policy = [
  'Pro subscriptions.',
  'Effective Oct 1, 2026.',
  'The 14-day',
  'refund window covers',
  'annual plans only.',
  'For a monthly renewal,',
  'you have 48 hours.',
  'Apply in Billing.',
];

export const refundTerms = ['14-day', 'pro', 'refund', 'window', 'monthly', 'renewal'];

export function matches(text: string, terms: string[]) {
  const words = new Set(text.toLowerCase().match(/[a-z0-9]+(?:-[a-z0-9]+)*/g));
  return terms.filter((term) => words.has(term));
}

export function retrieve(cut: number, overlap: number) {
  const candidates = [
    { id: 'A', lines: policy.slice(0, cut) },
    { id: 'B', lines: policy.slice(cut - overlap) },
    { id: 'C', lines: ['Track your Pro renewal refund in Billing.'] },
  ];
  const ranked = candidates
    .map(({ id, lines }) => {
      const text = lines.join(' ');
      return { id, text, words: text.split(/\s+/).length, hits: matches(text, refundTerms) };
    })
    .sort((a, b) => b.hits.length - a.hits.length);

  const kept = ranked.slice(0, 2);
  const wordCount = kept[0].words + kept[1].words;
  // Only repeated source positions count. Two documents can use the same word.
  const duplicates = kept.some((passage) => passage.id === 'C')
    ? 0
    : wordCount - policy.join(' ').split(/\s+/).length;
  const evidence = kept.find(({ text }) => text.includes(policy.slice(5, 7).join(' ')));
  return { ranked, wordCount, duplicates, evidence };
}

// Tags are hand labels. They stand in for a second retrieval signal.
const library = [
  {
    id: 'I12',
    text: 'INV-402. Your invoice over $1,000 needs a valid tax ID.',
    tags: ['invoice', 'tax'],
  },
  {
    id: 'I15',
    text: 'INV-408. Your PDF link expired. Request a new link.',
    tags: ['invoice', 'error'],
  },
  { id: 'I03', text: 'Find your invoice in Billing.', tags: ['billing'] },
  {
    id: 'P04',
    text: 'Annual Pro plans allow a 14-day refund. Monthly renewals allow 48 hours.',
    tags: ['pro', 'refund'],
  },
  { id: 'E02', text: 'Get money back for team snacks with a receipt.', tags: ['expenses'] },
  { id: 'P05', text: 'Refunds go to your original card.', tags: ['refund'] },
];

export const queries = {
  invoice: {
    question: 'What does INV-402 on my invoice mean?',
    terms: ['inv-402', 'invoice'],
    tags: ['invoice', 'error'],
    relevant: 'I12',
  },
  paraphrase: {
    question: 'Can I get my money back on Pro?',
    terms: ['money', 'back', 'pro'],
    tags: ['pro', 'refund'],
    relevant: 'P04',
  },
};

export type Query = keyof typeof queries;

export function fuse(query: Query, depth: number) {
  const { terms, tags } = queries[query];
  const passages = library.map((p) => ({
    ...p,
    words: matches(p.text, terms),
    topics: p.tags.filter((tag) => tags.includes(tag)),
  }));

  function rank(field: 'words' | 'topics') {
    return passages
      .filter((p) => p[field].length)
      .sort((a, b) => b[field].length - a[field].length);
  }

  const words = rank('words');
  const topics = rank('topics');
  const contribution = (position: number) =>
    position && position <= depth ? 1 / (60 + position) : 0;

  // Stable sorting of this union breaks an exact fusion tie in keyword order.
  return Array.from(new Set([...words, ...topics]), (p) => {
    const wordRank = words.indexOf(p) + 1;
    const topicRank = topics.indexOf(p) + 1;
    return { ...p, wordRank, topicRank, score: contribution(wordRank) + contribution(topicRank) };
  }).sort((a, b) => b.score - a.score);
}
