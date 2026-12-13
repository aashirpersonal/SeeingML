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
  sameAs: ['https://github.com/aashirpersonal'],
  knowsAbout: [
    'Machine Learning',
    'Deep Learning',
    'Large Language Models',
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
    url: 'https://seeingml.com/og/default.png',
    width: 1200,
    height: 630,
  },
  founder: { '@id': 'https://seeingml.com/about/#author' },
  sameAs: ['https://github.com/aashirpersonal/SeeingML'],
};

export function chapterJsonLd(chapter: Chapter, rawUrl: string) {
  const url = ensureTrailingSlash(rawUrl);
  const graph: Record<string, unknown>[] = [];

  graph.push(AUTHOR_SCHEMA);
  graph.push(PUBLISHER_SCHEMA);

  graph.push({
    '@type': ['LearningResource', 'TechArticle'],
    '@id': `${url}#guide`,
    headline: chapter.seo.title || chapter.title,
    name: chapter.title,
    description: chapter.seo.description || chapter.overview,
    url,
    mainEntityOfPage: { '@type': 'WebPage', '@id': url },
    image: {
      '@type': 'ImageObject',
      url: chapter.seo.ogImage || 'https://seeingml.com/og/default.png',
      width: 1200,
      height: 630,
    },
    about: {
      '@type': 'Thing',
      name: chapter.title,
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
          description:
            'Browse all 40 interactive visual machine learning guides and 160 hands-on labs covering regression, trees, neural networks, Transformers, prompt caching, 3D vector databases, and math.',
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
      'Interactive visual learning platform for machine learning across 40 flagship guides, 160 hands-on labs, and free browser ML calculators.',
    inLanguage: 'en',
    publisher: { '@id': 'https://seeingml.com/#publisher' },
    author: { '@id': 'https://seeingml.com/about/#author' },
  };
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
            'Free browser ML tools: LLM Simulation Lab (rig optimizer, 145+ model ranker & VPS vs buy planner), LLM VRAM & KV Cache Calculator, and Confusion Matrix & ROC-AUC Playground.',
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
