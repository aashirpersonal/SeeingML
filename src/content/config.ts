import { getCollection } from 'astro:content';
import type { Topic } from '@lib/types';

/**
 * Returns the parsed topic data for the given domain + topic slug pair.
 * Uses the `topics` content collection defined in src/content.config.ts.
 */
export async function getTopicData(domainId: string, topicId: string): Promise<Topic | undefined> {
  const entries = await getCollection('topics');
  const entry = entries.find(
    (e) => e.data.domainId === domainId && e.data.id === topicId,
  );
  return entry?.data as Topic | undefined;
}
