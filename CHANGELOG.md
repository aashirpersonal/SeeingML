# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [0.1.0] — 2026-03-23

### Added

**Domain 1: Mathematical Foundations — 9 chapters across 3 topics**

- Topic: Vectors (3 chapters)
  - What Is a Vector
  - Vector Operations
  - Vector Spaces and Basis
- Topic: Matrices and Transformations (3 chapters)
  - What Does a Matrix Do
  - Matrix Multiplication
  - Eigenvectors
- Topic: Derivatives and Gradients (3 chapters)
  - The Derivative
  - The Gradient
  - The Chain Rule

**Playground components**

- `FunctionPlayground` — interactive function explorer with 3 modes (function shape, tangent line, critical points)
- `GradientDescentPlayground` — D3 contour map with animated gradient descent path
- `MatrixTransformPlayground` — live matrix transformation visualiser with 5 modes (rotation, scale, shear, reflection, custom)

**Design system**

- Warm-dark and warm-light themes via CSS custom properties
- `ParameterPanel` — universal playground control renderer
- `ParameterGroup` — collapsible control groups via `details`/`summary`
- Control components: `SliderControl`, `ToggleControl`, `SelectControl`, `TextInputControl`, `NumberInputControl`, `PointDragControl`
- MDX component library: `KeyTerm`, `MathBlock`, `Callout`, `Figure`, `CodeBlock`, `ComparisonTable`, `RealWorldNote`, `CommonMistake`, `QuickRecap`
- Glossary popover system
- Theme switcher
- Breadcrumb navigation

**Content pipeline**

- Full schema types in `src/lib/types/index.ts` (all 16 PlaygroundTypes, Section, Chapter, Topic, Domain)
- `createPlaygroundStore` Zustand factory
- `validateParameter` utility
- `useDebounce` hook
- `gradientDescent` engine in `src/lib/engines/browser-math.ts`
- Loss surface generator in `src/lib/generators/`
- Static pre-computed datasets in `public/data/`

**Infrastructure**

- Astro 5 with static output, TypeScript strict mode, Tailwind CSS v4 via `@tailwindcss/vite`
- MDX + React islands integration
- 26-page static build, zero TypeScript errors

[0.1.0]: https://github.com/aashirpersonal/SeeingML/releases/tag/v0.1.0
