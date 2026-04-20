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
    "Master's in AI, London-based researcher and developer. Builds SeeingML — interactive visual explanations of machine learning.",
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
    url: 'https://seeingml.com/favicon.svg',
  },
  founder: { '@id': 'https://seeingml.com/about#author' },
  sameAs: ['https://github.com/aashirpersonal'],
};

export function chapterJsonLd(chapter: Chapter, url: string) {
  const jsonLd: Record<string, unknown>[] = [];

  // LearningResource
  jsonLd.push({
    '@context': 'https://schema.org',
    '@type': 'LearningResource',
    name: chapter.title,
    description: chapter.overview,
    url,
    learningResourceType: 'InteractiveLearningActivity',
    educationalLevel: chapter.difficulty,
    timeRequired: `PT${chapter.estimatedMinutes}M`,
    teaches: chapter.learningObjectives.map((o) => o.text),
    inLanguage: 'en',
    datePublished: chapter.publishedAt,
    dateModified: chapter.updatedAt,
    author: { '@id': 'https://seeingml.com/about#author' },
    publisher: { '@id': 'https://seeingml.com/#publisher' },
    isPartOf: {
      '@type': 'Course',
      name: chapter.topicId,
      provider: { '@id': 'https://seeingml.com/#publisher' },
    },
  });

  // FAQPage — from chapter.faq array
  if (chapter.faq && chapter.faq.length > 0) {
    jsonLd.push({
      '@context': 'https://schema.org',
      '@type': 'FAQPage',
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

  // BreadcrumbList
  jsonLd.push(
    breadcrumbJsonLd([
      { name: 'Home', url: 'https://seeingml.com' },
      { name: 'Domains', url: 'https://seeingml.com/domains' },
      { name: chapter.domainId, url: `https://seeingml.com/domains/${chapter.domainId}` },
      {
        name: chapter.topicId,
        url: `https://seeingml.com/topics/${chapter.domainId}/${chapter.topicId}`,
      },
      { name: chapter.title, url },
    ]),
  );

  return jsonLd;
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
      { name: 'Domains', url: 'https://seeingml.com/domains' },
      { name: domainId, url: `https://seeingml.com/domains/${domainId}` },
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
      { name: 'Domains', url: 'https://seeingml.com/domains' },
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
