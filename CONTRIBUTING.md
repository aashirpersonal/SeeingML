# Contributing to SeeingML

Thank you for helping make machine learning easier to see and understand. Contributions of all sizes are welcome, from fixing a typo or improving a visual explanation to reporting a browser quirk or proposing a new interactive guide.

## Ways to Contribute

- **Spot a typo or unclear explanation:** Open a quick issue with the guide URL and what felt confusing.
- **Report an interactive lab bug:** Include the guide URL, browser/device, and what happened when you dragged, clicked, or toggled a control.
- **Propose a new guide or lab:** Share the ML concept, the real-world story that grounds it, and what the learner should be able to manipulate directly.
- **Submit a pull request:** Small, focused PRs are easiest to review and merge quickly.

## Local Development

**Prerequisites:** Node.js 20+ and npm.

```bash
git clone https://github.com/aashirpersonal/SeeingML.git
cd SeeingML
npm ci
npm run dev
```

The dev server starts at `http://localhost:4321`.

## Authoring Standards

SeeingML follows a few core principles so every guide feels coherent:

1. **Real-world stories first:** Anchor every concept in a concrete scenario (house prices, fraud alerts, coffee tasting, sentence disambiguation) rather than abstract `x` and `y`.
2. **Direct manipulation over passive slides:** Let learners drag handles, click canvases, and toggle live parameters. Keep pure math and simulation logic separated in `src/lib/utils/`.
3. **Intuition upfront, rigour optional:** Keep the main reading flow crisp and beginner-friendly. Place formal derivations and runnable Python snippets inside collapsible `<DeepDive>` drawers.
4. **Accessible in both warm dark and warm light themes:** Use CSS custom properties (`var(--color-*)`) inside SVG artwork so theme switching stays instant and readable, provide keyboard-accessible controls alongside pointer interactions, and respect `prefers-reduced-motion`.

## Quality Gate Before Opening a PR

Please run all checks locally before submitting:

```bash
npm run validate:all
npm run typecheck
npm run build
```

If you add or update guide artwork in `src/components/ui/PathVisual.astro` or guide metadata in `chapter.json`, regenerate the static social preview cards:

```bash
npm run build && npm run generate:og
```

## Licensing

SeeingML uses a three-tier license:

- **Platform & guide code** contributions are licensed under the [MIT License](./LICENSE).
- **Educational prose and visual artwork** contributions are licensed under [CC BY-NC-SA 4.0](./LICENSE-CONTENT).
- **Interactive Tools & calculation engines** (`src/components/tools/`, `src/pages/tools/`, `src/lib/utils/llmVramEngine.ts`, `src/lib/utils/hfConfigParser.ts`, `src/lib/utils/confusionMatrixEngine.ts`, `src/lib/data/llmModels.ts`, `src/lib/data/tools.ts`, `src/components/ui/ToolVisual.astro`) are strictly proprietary (**All Rights Reserved**; see [LICENSE-TOOLS](./LICENSE-TOOLS)). By submitting a pull request touching those files, you grant Muhammad Aashir Irshad (SeeingML) permission to include your contribution under `LICENSE-TOOLS`.
