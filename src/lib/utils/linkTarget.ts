// Only web destinations outside SeeingML leave the current tab. Relative
// paths, local anchors, downloads and mail links keep their native behavior.
export function linkTarget(href?: string) {
  if (!href || !/^(?:https?:)?\/\//i.test(href)) return {};
  const { hostname } = new URL(href, 'https://seeingml.com');
  if (hostname === 'seeingml.com' || hostname === 'www.seeingml.com') return {};
  return { target: '_blank', rel: 'noopener noreferrer' } as const;
}
