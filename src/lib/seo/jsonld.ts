import type { Chapter, Topic, Domain } from '../types';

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
    isPartOf: {
      '@type': 'Course',
      name: chapter.topicId,
      provider: {
        '@type': 'Organization',
        name: 'SeeingML',
        url: 'https://seeingml.com',
      },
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
      provider: {
        '@type': 'Organization',
        name: 'SeeingML',
        url: 'https://seeingml.com',
      },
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
      provider: {
        '@type': 'Organization',
        name: 'SeeingML',
        url: 'https://seeingml.com',
      },
      inLanguage: 'en',
    },
    breadcrumbJsonLd([
      { name: 'Home', url: 'https://seeingml.com' },
      { name: 'Domains', url: 'https://seeingml.com/domains' },
      { name: domain.title, url },
    ]),
  ];
}

export function siteJsonLd() {
  return {
    '@context': 'https://schema.org',
    '@type': 'WebSite',
    name: 'SeeingML',
    url: 'https://seeingml.com',
    description:
      'Interactive visual learning platform for machine learning. Every concept taught through real-world scenarios and interactive playgrounds.',
    publisher: {
      '@type': 'Organization',
      name: 'SeeingML',
      url: 'https://seeingml.com',
    },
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
