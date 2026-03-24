# p5.js Sketch Rules for SeeingML

## Architecture rule — CRITICAL

Functions CANNOT be passed as props to React islands in Astro.
Astro serializes props to JSON — functions become null.

ALWAYS use the registry pattern:
1. Create sketch file in `/src/components/mdx/sketches/`
2. Add to registry in `/src/components/mdx/sketches/registry.ts`
3. Use `<P5Figure client:load sketchId="your-sketch-id" />` in MDX

NEVER import sketch files directly in MDX and pass as props.

---

## Mandatory rules — every sketch must follow these

1. **Instance mode only.**
   `(p: p5Type) => { p.setup = () => {}; p.draw = () => {} }`
   Never use global functions like `function setup()` or `function draw()`.

2. **All colours via getColors() called inside draw() — never hardcoded hex.**
   ```ts
   const c = getColors()
   p.background(p.color(c.bg))
   p.fill(p.color(c.accent))
   ```
   Never write `'#7c6fcd'`, `'white'`, `'rgb(...)'`, or any hex literal.

3. **Canvas sizing via the parent element — no `container` argument.**
   ```ts
   p.setup = () => {
     p.createCanvas(10, 10)
     const parent = p.canvas.parentElement
     if (parent) p.resizeCanvas(parent.offsetWidth, parent.offsetHeight)
   }
   p.windowResized = () => {
     const parent = p.canvas.parentElement
     if (parent) p.resizeCanvas(parent.offsetWidth, parent.offsetHeight)
   }
   ```
   `SketchFactory = (p: p5Type, getColors: () => SketchColors) => void` — two args only.
   Do NOT add a `container` third argument. Access dimensions via `p.canvas.parentElement`
   after the initial `createCanvas` call.
   Call `p.noLoop()` at the end of `p.setup()` only for fully static sketches.
   Animated sketches must NOT call `p.noLoop()` in setup — call it inside `p.draw()`
   once the animation completes. The P5Figure wrapper's IntersectionObserver will
   pause/resume looping automatically when the figure scrolls in/out of view.

4. **Text spacing: minimum 12px clearance from all other elements.**
   Use `p.textSize()` of at least 10 (minimum). Always set `p.textAlign()` explicitly
   before every text draw call. Test at 400px wide — if text overlaps, reduce font
   size, not spacing.

5. **Responsive: all positions as fractions of p.width and p.height.**
   ```ts
   const cx = p.width * 0.5  // correct
   const cx = 300             // wrong — hardcoded pixel value
   ```
   All padding, dot radii, font sizes, vector lengths, arc radii: fractions of
   p.width or p.height with a `Math.max(minPx, fraction)` floor.

6. **Animation: use p.frameCount for progress. Ease with ease-out cubic.**
   ```ts
   const raw = p.constrain(p.map(p.frameCount, startFrame, endFrame, 0, 1), 0, 1)
   const t = 1 - Math.pow(1 - raw, 3)  // ease-out cubic
   ```
   Stop looping with `p.noLoop()` when the final animation frame is reached.
   For idle animations (e.g. gentle pulse), keep looping; let IntersectionObserver
   pause the sketch when off-screen.

7. **drawingContext for dashed lines.**
   ```ts
   ;(p as any).drawingContext.setLineDash([6, 4])
   p.line(...)
   ;(p as any).drawingContext.setLineDash([])
   ```
   Wrap in try/catch to avoid errors in environments where drawingContext is unavailable.

8. **Self-review checklist before finishing any sketch:**
   - [ ] Correct in dark mode? (all CSS vars, no hardcoded hex)
   - [ ] Correct in light mode? (switch theme and visually verify)
   - [ ] No text overlaps anything? (12px minimum clearance everywhere)
   - [ ] Responsive? (resize window to 400px and verify — no hardcoded dimensions)
   - [ ] Concept communicated without reading the caption?
   - [ ] `p.windowResized` implemented?
   - [ ] TypeScript compiles with `npx tsc --noEmit`?
