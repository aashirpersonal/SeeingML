# SeeingML — Project Context

## What This Is
Static interactive ML learning platform. Like Seeing Theory but for all of ML.
Astro 5 + TypeScript strict + Tailwind CSS v4 + React islands. Zero backend. Zero user accounts. Zero LMS features.

## Schema
Full spec: /docs/SeeingML-Content-Data-Model-v3.2.md
READ THIS FILE before implementing anything schema-related.
Never ask the user to paste it — read it directly from disk.

## Stack (locked — do not suggest alternatives)
- Astro 5 static output only (output: 'static')
- TypeScript strict mode
- Tailwind CSS v4 via @tailwindcss/vite (NOT @astrojs/tailwind)
- React for playground islands only — not for pages or layouts
- Zustand for playground state (createPlaygroundStore factory pattern)
- D3 for 2D SVG visualisations
- Three.js / React Three Fiber for 3D visualisations
- MDX for narrative content
- JSON for playground and checkpoint config

## Path Aliases (always use these)
- @components → ./src/components
- @lib → ./src/lib
- @content → ./src/content
- @layouts → ./src/layouts

## DRY Rules (non-negotiable)
- If logic appears twice, extract it into a shared util or component
- No inline styles — Tailwind classes only, or CSS vars via arbitrary values
- No hardcoded values that belong in config or types
- No commented-out code
- No placeholder lorem ipsum — use "TODO: content" instead
- Every component does exactly one thing

## Architecture Rules (non-negotiable)
- 16 PlaygroundTypes — closed set — never invent a new one without explicit instruction
- All playground controls rendered via ParameterPanel ONLY — never custom control UI
- CONTROL_MAP lives in src/components/ui/parameter-controls/index.ts — not in ParameterPanel
- Playground state via createPlaygroundStore(config) — one store per playground instance
- Static pre-computed data in /public/data/ as JSON
- Generated data uses typed GeneratorKey enum in /lib/generators/registry.ts
- Types defined once in src/lib/types/index.ts — never redefined inline

## File Structure (key locations)
- src/components/playgrounds/ — 16 playground components
- src/components/sections/ — NarrativeSection, PlaygroundSection etc
- src/components/mdx/ — KeyTerm, MathBlock, Callout, Figure etc
- src/components/ui/ — ParameterPanel, ThemeSwitcher, BreadcrumbBar etc
- src/lib/types/index.ts — all TypeScript interfaces
- src/lib/stores/ — Zustand stores
- src/lib/engines/ — browser-math, umap, simulation
- src/lib/generators/ — data generators
- src/lib/hooks/ — shared React hooks
- src/lib/utils/ — pure utility functions
- src/content/topics/ — topic and chapter content
- public/data/ — pre-computed datasets

## What Has Been Built
- Astro scaffold with Tailwind v4, React, MDX integrations
- src/lib/types/index.ts — full schema types (all 16 PlaygroundTypes etc)
- src/components/mdx/ — full component library (KeyTerm, MathBlock, Callout, Figure, CodeBlock, ComparisonTable, RealWorldNote, CommonMistake, QuickRecap, BlockNote base)
- src/components/ui/parameter-controls/ — SliderControl, ToggleControl, SelectControl, TextInputControl, NumberInputControl, PointDragControl, types.ts
- src/components/ui/ParameterPanel.tsx — universal control renderer
- src/components/ui/ParameterGroup.tsx — collapsible group using details/summary
- src/lib/hooks/useDebounce.ts
- src/lib/utils/validateParameter.ts
- src/lib/stores/usePlaygroundStore.ts — Zustand factory
- src/lib/generators/lossSurface.ts + registry.ts
- src/lib/engines/browser-math.ts — gradientDescent()
- src/components/playgrounds/GradientDescentPlayground.tsx — D3 contour + animated path
- src/content/topics/gradient-descent/ — full chapter: topic.json, chapter.json, 5 section files

## FigureCanvas Rule — Non-Negotiable

Every `<FigureCanvas>` call in MDX MUST have `client:load` on its own line:

```mdx
<FigureCanvas
  client:load
  figureId="your-key"
  caption="Caption text."
/>
```

Without `client:load`, Astro renders static HTML — React hooks never fire, `dimensions.width` stays 0, and the figure is blank with no error. This failure mode passes `validate:figures`, `tsc`, and `build` — it is invisible to static tools. The only guard is `validate:client-load`.

**Single-line self-closing (`<FigureCanvas figureId="..." />`) is always wrong.**

## Before Every Task
1. Read the relevant section of /docs/SeeingML-Content-Data-Model-v3.2.md
2. Check src/lib/types/index.ts — type probably already exists
3. Check if a similar component already exists before creating new
4. Implement one thing at a time — no scope creep
5. Run `npm run validate:all && npx tsc --noEmit` after every task

## When Uncertain
Ask one clarifying question. Do not guess and implement.
