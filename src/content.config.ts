import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

// ─── Shared sub-schemas ───────────────────────────────────────────────────────

const seoSchema = z.object({
  title: z.string(),
  description: z.string(),
  keywords: z.array(z.string()),
  canonicalUrl: z.string(),
  ogTitle: z.string(),
  ogDescription: z.string(),
  ogImage: z.string(),
  twitterCard: z.enum(['summary', 'summary_large_image']),
  twitterTitle: z.string(),
  twitterDescription: z.string(),
  twitterImage: z.string(),
  jsonLdTypes: z.array(z.enum(['Course', 'LearningResource', 'BreadcrumbList', 'FAQPage'])),
  noIndex: z.boolean(),
});

const contentStatus = z.enum(['draft', 'review', 'published', 'archived']);
const difficulty = z.enum(['foundational', 'intermediate', 'advanced']);

// ─── Topic schema (mirrors Topic interface in @lib/types) ─────────────────────

const topicSchema = z.object({
  id: z.string(),
  domainId: z.string(),
  slug: z.string(),
  title: z.string(),
  shortTitle: z.string(),
  tagline: z.string(),
  description: z.string(),
  overviewMdx: z.string(),
  glossaryTerms: z.array(z.string()),
  chapters: z.array(z.string()),
  order: z.number(),
  estimatedMinutes: z.number(),
  difficulty,
  prerequisites: z.array(
    z.object({
      topicId: z.string(),
      reason: z.string(),
      essential: z.boolean(),
    }),
  ),
  relatedTopics: z.array(z.string()),
  furtherReading: z.array(
    z.object({
      title: z.string(),
      type: z.enum(['article', 'paper', 'video', 'book', 'course']),
      url: z.string(),
      description: z.string(),
      free: z.boolean(),
    }),
  ),
  seo: seoSchema,
  status: contentStatus,
  publishedAt: z.string(),
  updatedAt: z.string(),
});

// ─── Chapter schema (mirrors Chapter interface in @lib/types) ─────────────────

const chapterSchema = z.object({
  id: z.string(),
  topicId: z.string(),
  domainId: z.string(),
  slug: z.string(),
  title: z.string(),
  shortTitle: z.string(),
  tagline: z.string(),
  overview: z.string(),
  realWorldHook: z.string(),
  learningObjectives: z.array(
    z.object({
      id: z.string(),
      bloom: z.enum(['remember', 'understand', 'apply', 'analyse', 'evaluate', 'create']),
      text: z.string(),
    }),
  ),
  faq: z.array(
    z.object({
      question: z.string(),
      answer: z.string(),
    }),
  ),
  sections: z.array(
    z.object({
      id: z.string(),
      type: z.enum(['narrative', 'intuition', 'playground', 'reflection', 'checkpoint']),
      order: z.number(),
      estimatedMinutes: z.number(),
      contentPath: z.string(),
      title: z.string(),
    }),
  ),
  order: z.number(),
  estimatedMinutes: z.number(),
  difficulty,
  previousChapterId: z.string().nullable(),
  nextChapterId: z.string().nullable(),
  seo: seoSchema,
  status: contentStatus,
  publishedAt: z.string(),
  updatedAt: z.string(),
});

// ─── Domain schema (mirrors Domain interface in @lib/types) ──────────────────

const domainSchema = z.object({
  id: z.string(),
  slug: z.string(),
  title: z.string(),
  shortTitle: z.string(),
  tagline: z.string(),
  description: z.string(),
  overviewMdx: z.string(),
  icon: z.string(),
  color: z.string(),
  order: z.number(),
  topics: z.array(z.string()),
  prerequisiteDomains: z.array(z.string()),
  seo: seoSchema,
  status: contentStatus,
  publishedAt: z.string(),
  updatedAt: z.string(),
});

// ─── MDX section schema (permissive — frontmatter varies per section type) ────

const mdxSectionSchema = z
  .object({
    title: z.string().optional(),
    estimatedMinutes: z.number().optional(),
    keyPoints: z.array(z.string()).optional(),
  })
  .passthrough();

// ─── Collections ──────────────────────────────────────────────────────────────

export const collections = {
  // Pattern: src/content/domains/<domainId>/domain.json
  domains: defineCollection({
    loader: glob({ pattern: 'domains/*/domain.json', base: './src/content' }),
    schema: domainSchema,
  }),

  // Pattern: src/content/topics/<topicId>/topic.json
  topics: defineCollection({
    loader: glob({ pattern: 'topics/*/topic.json', base: './src/content' }),
    schema: topicSchema,
  }),

  // Pattern: src/content/topics/<topicId>/chapters/<chapterId>/chapter.json
  chapters: defineCollection({
    loader: glob({ pattern: 'topics/*/chapters/*/chapter.json', base: './src/content' }),
    schema: chapterSchema,
  }),

  // Pattern: src/content/topics/<topicId>/chapters/<chapterId>/sections/*.mdx
  mdxSections: defineCollection({
    loader: glob({ pattern: 'topics/*/chapters/*/sections/*.mdx', base: './src/content' }),
    schema: mdxSectionSchema,
  }),
};
