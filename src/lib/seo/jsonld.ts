import type { Chapter, Topic, Domain } from '../types';
import type { InteractiveTool } from '../data/tools';

function ensureTrailingSlash(url: string): string {
  return url.endsWith('/') ? url : `${url}/`;
}

// Shared author and publisher schemas used across all pages for E-E-A-T signals.
const AUTHOR_SCHEMA = {
  '@type': 'Person',
  '@id': 'https://seeingml.com/about/#author',
  name: 'Muhammad Aashir Irshad',
  givenName: 'Aashir',
  url: 'https://seeingml.com/about/',
  jobTitle: 'ML Researcher & Educator',
  description:
    "Master's in AI, London-based researcher and developer. Builds SeeingML, an interactive visual learning platform for machine learning.",
  sameAs: [
    'https://github.com/aashirpersonal',
    'https://www.linkedin.com/in/irshadaashir/',
    'https://www.kaggle.com/muhammadaashirirshad',
  ],
  knowsAbout: [
    'Machine Learning',
    'Deep Learning',
    'Large Language Models',
    'Local LLM Inference',
    'LLM Quantization',
    'GPU Memory Systems',
    'Linear Algebra',
    'Probability and Statistics',
    'Interactive Data Visualization',
  ],
};

const PUBLISHER_SCHEMA = {
  '@type': 'Organization',
  '@id': 'https://seeingml.com/#publisher',
  name: 'SeeingML',
  url: 'https://seeingml.com/',
  logo: {
    '@type': 'ImageObject',
    url: 'https://seeingml.com/images/seeingml-logo.png',
    width: 512,
    height: 512,
  },
  founder: { '@id': 'https://seeingml.com/about/#author' },
  sameAs: [
    'https://github.com/aashirpersonal/SeeingML',
    'https://x.com/SeeingML',
    'https://huggingface.co/SeeingML',
    'https://www.producthunt.com/products/seeingml',
  ],
};

export interface ChapterJsonLdOptions {
  readonly experiments?: ReadonlyArray<{ href: `#${string}`; label: string }>;
  readonly terms?: ReadonlyArray<{
    readonly id: string;
    readonly term: string;
    readonly definition: string;
  }>;
  readonly domain?: Pick<Domain, 'id' | 'slug' | 'title'>;
  readonly citations?: readonly string[];
  readonly relatedToolUrls?: readonly string[];
}

export function chapterJsonLd(
  chapter: Chapter,
  rawUrl: string,
  options?: ChapterJsonLdOptions,
) {
  const url = ensureTrailingSlash(rawUrl);
  const graph: Record<string, unknown>[] = [];
  const terms = options?.terms ?? [];
  const domain = options?.domain;
  const relatedToolUrls = options?.relatedToolUrls ?? [];

  graph.push(AUTHOR_SCHEMA);
  graph.push(PUBLISHER_SCHEMA);

  const keywordThings = chapter.seo.keywords.slice(0, 8).map((kw) => ({
    '@type': 'Thing',
    name: kw,
  }));

  graph.push({
    '@type': ['LearningResource', 'TechArticle'],
    '@id': `${url}#guide`,
    headline: chapter.seo.title || chapter.title,
    name: chapter.title,
    description: chapter.seo.description || chapter.overview,
    abstract: chapter.tagline,
    ...(options?.citations?.length ? { citation: options.citations } : {}),
    url,
    mainEntityOfPage: {
      '@type': 'WebPage',
      '@id': url,
      ...(relatedToolUrls.length ? { relatedLink: [...relatedToolUrls] } : {}),
    },
    ...(options?.experiments?.length
      ? {
          hasPart: options.experiments.map(({ href, label }) => ({
            '@type': ['WebPageElement', 'LearningResource'],
            '@id': url + href,
            url: url + href,
            name: label,
            learningResourceType: 'Interactive experiment',
            interactivityType: 'active',
            isAccessibleForFree: true,
          })),
        }
      : {}),
    image: {
      '@type': 'ImageObject',
      url: chapter.seo.ogImage || 'https://seeingml.com/og/default.png',
      width: 1200,
      height: 630,
    },
    about: [
      {
        '@type': 'Thing',
        name: chapter.title,
      },
      ...keywordThings.slice(0, 4),
    ],
    ...(keywordThings.length > 4 ? { mentions: keywordThings.slice(4) } : {}),
    ...(domain
      ? {
          isPartOf: {
            '@type': 'Course',
            '@id': `https://seeingml.com/learn/#${domain.slug}`,
            name: domain.title,
            url: `https://seeingml.com/learn/#${domain.slug}`,
          },
        }
      : {}),
    speakable: {
      '@type': 'SpeakableSpecification',
      cssSelector: ['h1', '.ai-tldr-summary', '#common-questions'],
    },
    interactivityType: 'active',
    learningResourceType: 'Interactive visual guide',
    educationalUse: 'self-study',
    educationalLevel: chapter.difficulty,
    proficiencyLevel: chapter.difficulty === 'foundational' ? 'Beginner' : chapter.difficulty,
    audience: {
      '@type': 'EducationalAudience',
      educationalRole: 'student',
    },
    timeRequired: `PT${chapter.estimatedMinutes}M`,
    isAccessibleForFree: true,
    keywords: chapter.seo.keywords,
    teaches: chapter.learningObjectives.map((o) => o.text),
    inLanguage: 'en',
    datePublished: chapter.publishedAt,
    dateModified: chapter.updatedAt,
    author: { '@id': 'https://seeingml.com/about/#author' },
    publisher: { '@id': 'https://seeingml.com/#publisher' },
  });

  if (terms.length > 0) {
    graph.push({
      '@type': 'DefinedTermSet',
      '@id': `${url}#glossary`,
      name: `${chapter.shortTitle} Key Terms`,
      url: `${url}#glossary`,
      hasDefinedTerm: terms.map((t) => ({
        '@type': 'DefinedTerm',
        '@id': `${url}#term-${t.id}`,
        name: t.term,
        description: t.definition,
        inDefinedTermSet: `${url}#glossary`,
      })),
    });
  }

  if (chapter.faq && chapter.faq.length > 0) {
    graph.push({
      '@type': 'FAQPage',
      '@id': `${url}#faq`,
      mainEntity: chapter.faq.map((item) => ({
        '@type': 'Question',
        name: item.question,
        acceptedAnswer: {
          '@type': 'Answer',
          text: item.answer,
        },
      })),
    });
  }

  graph.push({
    '@type': 'BreadcrumbList',
    '@id': `${url}#breadcrumb`,
    itemListElement: [
      { '@type': 'ListItem', position: 1, name: 'Home', item: 'https://seeingml.com/' },
      { '@type': 'ListItem', position: 2, name: 'Guides', item: 'https://seeingml.com/learn/' },
      { '@type': 'ListItem', position: 3, name: chapter.title, item: url },
    ],
  });

  return [
    {
      '@context': 'https://schema.org',
      '@graph': graph,
    },
  ];
}

export function learnLibraryJsonLd(chapters: readonly Chapter[]) {
  const url = 'https://seeingml.com/learn/';
  const totalLabs = chapters.reduce((sum, ch) => sum + (ch.interactiveCount ?? 4), 0);
  return [
    {
      '@context': 'https://schema.org',
      '@graph': [
        AUTHOR_SCHEMA,
        PUBLISHER_SCHEMA,
        {
          '@type': 'CollectionPage',
          '@id': `${url}#collection`,
          name: 'Interactive Machine Learning Guides | SeeingML',
          description: `Browse all ${chapters.length} interactive visual machine learning and local LLM guides across ${totalLabs} hands-on labs covering regression, trees, neural networks, Transformers, quantization, KV cache, MoE, and inference engines.`,
          url,
          inLanguage: 'en',
          isAccessibleForFree: true,
          publisher: { '@id': 'https://seeingml.com/#publisher' },
          author: { '@id': 'https://seeingml.com/about/#author' },
          mainEntity: { '@id': `${url}#itemlist` },
        },
        {
          '@type': 'ItemList',
          '@id': `${url}#itemlist`,
          name: 'SeeingML Interactive Visual Guides',
          numberOfItems: chapters.length,
          itemListElement: chapters.map((ch, idx) => ({
            '@type': 'ListItem',
            position: idx + 1,
            name: ch.title,
            url: `https://seeingml.com/learn/${ch.slug}/`,
          })),
        },
        {
          '@type': 'BreadcrumbList',
          '@id': `${url}#breadcrumb`,
          itemListElement: [
            { '@type': 'ListItem', position: 1, name: 'Home', item: 'https://seeingml.com/' },
            { '@type': 'ListItem', position: 2, name: 'Guides', item: url },
          ],
        },
      ],
    },
  ];
}

export function topicJsonLd(topic: Topic, _domainId: string, rawUrl: string) {
  const url = ensureTrailingSlash(rawUrl);
  return [
    {
      '@context': 'https://schema.org',
      '@type': 'Course',
      name: topic.title,
      description: topic.description,
      url,
      provider: { '@id': 'https://seeingml.com/#publisher' },
      author: { '@id': 'https://seeingml.com/about/#author' },
      educationalLevel: topic.difficulty,
      timeRequired: `PT${topic.estimatedMinutes}M`,
      inLanguage: 'en',
    },
    breadcrumbJsonLd([
      { name: 'Home', url: 'https://seeingml.com/' },
      { name: 'Guides', url: 'https://seeingml.com/learn/' },
      { name: topic.title, url },
    ]),
  ];
}

export function domainJsonLd(domain: Domain, rawUrl: string) {
  const url = ensureTrailingSlash(rawUrl);
  return [
    {
      '@context': 'https://schema.org',
      '@type': 'Course',
      name: domain.title,
      description: domain.description,
      url,
      provider: { '@id': 'https://seeingml.com/#publisher' },
      author: { '@id': 'https://seeingml.com/about/#author' },
      inLanguage: 'en',
    },
    breadcrumbJsonLd([
      { name: 'Home', url: 'https://seeingml.com/' },
      { name: 'Guides', url: 'https://seeingml.com/learn/' },
      { name: domain.title, url },
    ]),
  ];
}

export function authorJsonLd() {
  return { '@context': 'https://schema.org', ...AUTHOR_SCHEMA };
}

export function publisherJsonLd() {
  return { '@context': 'https://schema.org', ...PUBLISHER_SCHEMA };
}

export function siteJsonLd() {
  return {
    '@context': 'https://schema.org',
    '@type': 'WebSite',
    '@id': 'https://seeingml.com/#website',
    name: 'SeeingML',
    alternateName: ['See ML', 'See Machine Learning'],
    url: 'https://seeingml.com/',
    description:
      'Learn machine learning and local LLMs through visual guides, interactive experiments and free browser tools.',
    inLanguage: 'en',
    publisher: { '@id': 'https://seeingml.com/#publisher' },
    author: { '@id': 'https://seeingml.com/about/#author' },
  };
}

export function homepageJsonLd(opts: {
  totalGuides: number;
  totalLabs: number;
  domains: readonly Domain[];
  tools: readonly InteractiveTool[];
}) {
  const { totalGuides, totalLabs, domains, tools } = opts;
  const description = `Interactive visual learning platform for machine learning and local LLMs across ${totalGuides} guides, ${totalLabs} hands-on labs, and ${tools.length} free browser ML tools.`;

  return [
    {
      '@context': 'https://schema.org',
      '@graph': [
        AUTHOR_SCHEMA,
        PUBLISHER_SCHEMA,
        {
          '@type': 'WebSite',
          '@id': 'https://seeingml.com/#website',
          name: 'SeeingML',
          alternateName: ['See ML', 'See Machine Learning'],
          url: 'https://seeingml.com/',
          description,
          inLanguage: 'en',
          publisher: { '@id': 'https://seeingml.com/#publisher' },
          author: { '@id': 'https://seeingml.com/about/#author' },
        },
        {
          '@type': 'WebPage',
          '@id': 'https://seeingml.com/#webpage',
          url: 'https://seeingml.com/',
          name: 'SeeingML | Machine Learning & Local LLMs Explained Visually',
          description,
          inLanguage: 'en',
          isPartOf: { '@id': 'https://seeingml.com/#website' },
          about: [
            { '@type': 'Thing', name: 'Machine Learning' },
            { '@type': 'Thing', name: 'Deep Learning' },
            { '@type': 'Thing', name: 'Local Large Language Models' },
            { '@type': 'Thing', name: 'LLM Quantization' },
            { '@type': 'Thing', name: 'KV Cache' },
            { '@type': 'Thing', name: 'LLM Inference Hardware' },
          ],
          primaryImageOfPage: {
            '@type': 'ImageObject',
            url: 'https://seeingml.com/og/default.png',
            width: 1200,
            height: 630,
          },
          speakable: {
            '@type': 'SpeakableSpecification',
            cssSelector: ['h1', '#home-summary', '#home-tools-heading', '#home-curriculum-heading'],
          },
          mainEntity: { '@id': 'https://seeingml.com/#curriculum-list' },
          publisher: { '@id': 'https://seeingml.com/#publisher' },
          author: { '@id': 'https://seeingml.com/about/#author' },
        },
        {
          '@type': 'ItemList',
          '@id': 'https://seeingml.com/#curriculum-list',
          name: 'SeeingML Interactive Learning Paths',
          numberOfItems: domains.length,
          itemListElement: domains.map((domain, idx) => ({
            '@type': 'ListItem',
            position: idx + 1,
            item: {
              '@type': 'Course',
              '@id': `https://seeingml.com/learn/#${domain.slug}`,
              name: domain.title,
              description: domain.tagline,
              url: `https://seeingml.com/learn/#${domain.slug}`,
              isAccessibleForFree: true,
              inLanguage: 'en',
              provider: { '@id': 'https://seeingml.com/#publisher' },
            },
          })),
        },
        {
          '@type': 'ItemList',
          '@id': 'https://seeingml.com/#tools-list',
          name: 'SeeingML Free Interactive ML Tools',
          numberOfItems: tools.length,
          itemListElement: tools.map((tool, idx) => ({
            '@type': 'ListItem',
            position: idx + 1,
            item: {
              '@type': 'WebApplication',
              name: tool.title,
              description: tool.tagline,
              url: `https://seeingml.com/tools/${tool.slug}/`,
              applicationCategory: tool.applicationCategory,
              operatingSystem: 'Any',
              isAccessibleForFree: true,
              offers: {
                '@type': 'Offer',
                price: '0',
                priceCurrency: 'USD',
              },
            },
          })),
        },
      ],
    },
  ];
}

export function toolJsonLd(tool: InteractiveTool, rawUrl: string) {
  const url = ensureTrailingSlash(rawUrl);
  const graph: Record<string, unknown>[] = [
    AUTHOR_SCHEMA,
    PUBLISHER_SCHEMA,
    {
      '@type': 'WebApplication',
      '@id': `${url}#app`,
      name: tool.title,
      alternateName: tool.shortTitle,
      description: tool.seo.description,
      url,
      mainEntityOfPage: { '@type': 'WebPage', '@id': url },
      applicationCategory: tool.applicationCategory,
      operatingSystem: 'Any',
      browserRequirements: 'Requires JavaScript',
      isAccessibleForFree: true,
      offers: {
        '@type': 'Offer',
        price: '0',
        priceCurrency: 'USD',
      },
      featureList: [...tool.highlights],
      ...(tool.relatedLinks && tool.relatedLinks.length > 0
        ? {
            relatedLink:
              tool.relatedLinks.length === 1 ? tool.relatedLinks[0] : [...tool.relatedLinks],
          }
        : {}),
      image: {
        '@type': 'ImageObject',
        url: tool.seo.ogImage,
        width: 1200,
        height: 630,
      },
      screenshot: {
        '@type': 'ImageObject',
        url: tool.seo.ogImage,
        width: 1200,
        height: 630,
      },
      keywords: tool.seo.keywords,
      inLanguage: 'en',
      datePublished: tool.publishedAt,
      dateModified: tool.updatedAt,
      author: { '@id': 'https://seeingml.com/about/#author' },
      publisher: { '@id': 'https://seeingml.com/#publisher' },
    },
  ];

  if (tool.faq.length > 0) {
    graph.push({
      '@type': 'FAQPage',
      '@id': `${url}#faq`,
      mainEntity: tool.faq.map((item) => ({
        '@type': 'Question',
        name: item.question,
        acceptedAnswer: {
          '@type': 'Answer',
          text: item.answer,
        },
      })),
    });
  }

  graph.push({
    '@type': 'BreadcrumbList',
    '@id': `${url}#breadcrumb`,
    itemListElement: [
      { '@type': 'ListItem', position: 1, name: 'Home', item: 'https://seeingml.com/' },
      { '@type': 'ListItem', position: 2, name: 'Tools', item: 'https://seeingml.com/tools/' },
      { '@type': 'ListItem', position: 3, name: tool.shortTitle, item: url },
    ],
  });

  return [
    {
      '@context': 'https://schema.org',
      '@graph': graph,
    },
  ];
}

export function toolsHubJsonLd(tools: readonly InteractiveTool[]) {
  const url = 'https://seeingml.com/tools/';
  return [
    {
      '@context': 'https://schema.org',
      '@graph': [
        AUTHOR_SCHEMA,
        PUBLISHER_SCHEMA,
        {
          '@type': 'CollectionPage',
          '@id': `${url}#collection`,
          name: 'Interactive Machine Learning Tools & Calculators | SeeingML',
          description:
            'Free browser ML tools: LLM Simulation Lab (rig optimizer, 150+ model ranker & VPS vs buy planner), LLM VRAM & KV Cache Calculator, and Confusion Matrix & ROC-AUC Playground.',
          url,
          inLanguage: 'en',
          isAccessibleForFree: true,
          publisher: { '@id': 'https://seeingml.com/#publisher' },
          author: { '@id': 'https://seeingml.com/about/#author' },
          mainEntity: { '@id': `${url}#itemlist` },
        },
        {
          '@type': 'ItemList',
          '@id': `${url}#itemlist`,
          name: 'SeeingML Interactive Tools',
          numberOfItems: tools.length,
          itemListElement: tools.map((tool, idx) => ({
            '@type': 'ListItem',
            position: idx + 1,
            name: tool.title,
            url: `https://seeingml.com/tools/${tool.slug}/`,
          })),
        },
        {
          '@type': 'BreadcrumbList',
          '@id': `${url}#breadcrumb`,
          itemListElement: [
            { '@type': 'ListItem', position: 1, name: 'Home', item: 'https://seeingml.com/' },
            { '@type': 'ListItem', position: 2, name: 'Tools', item: url },
          ],
        },
      ],
    },
  ];
}

function breadcrumbJsonLd(items: { name: string; url: string }[]) {
  return {
    '@context': 'https://schema.org',
    '@type': 'BreadcrumbList',
    itemListElement: items.map((item, index) => ({
      '@type': 'ListItem',
      position: index + 1,
      name: item.name,
      item: item.url,
    })),
  };
}
