# SeeingML

An interactive visual learning platform for machine learning. Like [Seeing Theory](https://seeing-theory.brown.edu) — but for all of ML.

Open a chapter, interact with a concept, understand it, leave. No accounts. No scores. No tracking.

---

## What It Is

SeeingML makes the mathematics and intuition of machine learning visible. Every chapter pairs a concise written explanation with an interactive playground. You move a slider, drag a point, or change a parameter — and the visualisation updates in real time. The goal is geometric intuition before notation.

The content structure mirrors how ML is actually built: from the mathematical foundations up through classical algorithms, neural networks, and modern architectures.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Framework | [Astro 5](https://astro.build) — static output only |
| Language | TypeScript (strict mode) |
| Styling | [Tailwind CSS v4](https://tailwindcss.com) via `@tailwindcss/vite` |
| Interactivity | React islands (playgrounds only) |
| State | Zustand — `createPlaygroundStore` factory pattern |
| 2D visualisation | D3 (SVG) |
| 3D visualisation | Three.js / React Three Fiber |
| Content | MDX for narrative, JSON for playground config |
| Math rendering | KaTeX |

Zero backend. Zero database. Zero user accounts. Fully static.

---

## Content Structure

```
Domain
└── Topic
    └── Chapter
        └── Section (narrative + playground)
```

**Domain 1: Mathematical Foundations** *(complete)*

| Topic | Chapters |
|---|---|
| Vectors | What Is a Vector, Vector Operations, Vector Spaces and Basis |
| Matrices and Transformations | What Does a Matrix Do, Matrix Multiplication, Eigenvectors |
| Derivatives and Gradients | The Derivative, The Gradient, The Chain Rule |

More domains are planned: Probability and Statistics, Classical ML Algorithms, Neural Networks, and Modern Architectures.

---

## Current Status

**Domain 1: Mathematical Foundations — complete.**

- 9 chapters across 3 topics
- 3 interactive playground components: `FunctionPlayground`, `GradientDescentPlayground`, `MatrixTransformPlayground`
- Full design system with warm-dark and warm-light themes
- Content pipeline: MDX narrative sections, JSON checkpoint and playground config
- Universal `ParameterPanel` — all playground controls rendered through a single component
- Glossary popover, theme switcher, breadcrumb navigation
- Static build: 26 pages, zero TypeScript errors

---

## Running Locally

**Prerequisites:** Node 18+ and npm.

```bash
git clone https://github.com/aashirpersonal/SeeingML.git
cd SeeingML
npm install
npm run dev
```

The dev server starts at `http://localhost:4321`.

**Other commands:**

```bash
npm run build       # Production static build → dist/
npm run preview     # Preview the production build locally
npm run typecheck   # TypeScript check (tsc --noEmit)
```

---

## Design Principles

- **Visual first.** Every concept has a live visualisation before a formula.
- **No fluff.** No splash screens, no progress bars, no gamification.
- **Respect the reader.** The writing assumes the reader is intelligent and has time to think.
- **Static by default.** No server, no auth, no API keys — just files.

---

## Inspiration

Inspired by [Seeing Theory](https://seeing-theory.brown.edu) (Brown University) — a beautiful visual introduction to probability and statistics. SeeingML extends that approach to the full ML stack.

---

## License

Private repository. Not licensed for redistribution.
