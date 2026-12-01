import type { Chapter, Topic, Domain } from '../types';

// ── Shared author/publisher schemas — used across all pages for E-E-A-T signals.
// `#author` and `#publisher` ids let other schemas reference a single source of truth
// without duplicating fields, and help Google link pages to a unified author profile.

const AUTHOR_SCHEMA = {
  '@type': 'Person',
  '@id': 'https://seeingml.com/about#author',
  name: 'Muhammad Aashir Irshad',
  givenName: 'Aashir',
  url: 'https://seeingml.com/about',
  jobTitle: 'ML Researcher & Educator',
  description:
    "Master's in AI, London-based researcher and developer. Builds SeeingML, a platform of interactive visual explanations of machine learning.",
  sameAs: ['https://github.com/aashirpersonal'],
  knowsAbout: [
    'Machine Learning',
    'Deep Learning',
    'Linear Algebra',
    'Probability and Statistics',
    'Interactive Education',
  ],
};

const PUBLISHER_SCHEMA = {
  '@type': 'Organization',
  '@id': 'https://seeingml.com/#publisher',
  name: 'SeeingML',
  url: 'https://seeingml.com',
  logo: {
    '@type': 'ImageObject',
    url: 'https://seeingml.com/og/default.png',
    width: 1200,
    height: 630,
  },
  founder: { '@id': 'https://seeingml.com/about#author' },
  sameAs: ['https://github.com/aashirpersonal'],
};

export function chapterJsonLd(chapter: Chapter, url: string) {
  const graph: Record<string, unknown>[] = [];

  // Self-contained Author + Publisher nodes inside the @graph so Google Rich Results
  // resolves #author and #publisher directly on every guide page with zero dangling @ids.
  graph.push(AUTHOR_SCHEMA);
  graph.push(PUBLISHER_SCHEMA);

  // Dual-typed LearningResource + TechArticle — maximises eligibility for Google
  // Search rich results, AI Overviews, and academic/educational indexing.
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
    author: { '@id': 'https://seeingml.com/about#author' },
    publisher: { '@id': 'https://seeingml.com/#publisher' },
  });

  // FAQPage — matches the visible "Common Questions" section verbatim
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

  // BreadcrumbList — flat canonical /learn/<slug> hierarchy
  graph.push({
    '@type': 'BreadcrumbList',
    '@id': `${url}#breadcrumb`,
    itemListElement: [
      { '@type': 'ListItem', position: 1, name: 'Home', item: 'https://seeingml.com' },
      { '@type': 'ListItem', position: 2, name: 'Guides', item: 'https://seeingml.com/learn' },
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

export function topicJsonLd(topic: Topic, domainId: string, url: string) {
  return [
    {
      '@context': 'https://schema.org',
      '@type': 'Course',
      name: topic.title,
      description: topic.description,
      url,
      provider: { '@id': 'https://seeingml.com/#publisher' },
      author: { '@id': 'https://seeingml.com/about#author' },
      educationalLevel: topic.difficulty,
      timeRequired: `PT${topic.estimatedMinutes}M`,
      inLanguage: 'en',
    },
    breadcrumbJsonLd([
      { name: 'Home', url: 'https://seeingml.com' },
      { name: 'Guides', url: 'https://seeingml.com/learn' },
      { name: topic.title, url },
    ]),
  ];
}

export function domainJsonLd(domain: Domain, url: string) {
  return [
    {
      '@context': 'https://schema.org',
      '@type': 'Course',
      name: domain.title,
      description: domain.description,
      url,
      provider: { '@id': 'https://seeingml.com/#publisher' },
      author: { '@id': 'https://seeingml.com/about#author' },
      inLanguage: 'en',
    },
    breadcrumbJsonLd([
      { name: 'Home', url: 'https://seeingml.com' },
      { name: 'Guides', url: 'https://seeingml.com/learn' },
      { name: domain.title, url },
    ]),
  ];
}

// Emitted on every page via BaseLayout's homepage/about inclusions so the @id
// references above always resolve to a full definition somewhere in the graph.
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
    alternateName: 'See Machine Learning',
    url: 'https://seeingml.com',
    description:
      'Interactive visual learning platform for machine learning. Every concept taught through real-world scenarios and interactive playgrounds.',
    inLanguage: 'en',
    publisher: { '@id': 'https://seeingml.com/#publisher' },
    author: { '@id': 'https://seeingml.com/about#author' },
  };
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
