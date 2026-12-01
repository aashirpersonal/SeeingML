import { useEffect, useRef } from 'react';

// Decoration-only colours — not UI tokens, hardcoded per spec.
const AMBER = '#e8a048';
const TEAL = '#48b4b4';

const PARTICLE_COUNT = 450;
const BRIGHT_RATIO = 0.178; // ~80 bright, ~370 background
const TAIL_LENGTH = 28;
const TWO_PI = Math.PI * 2;

interface Point { x: number; y: number }
interface Particle {
  x: number; y: number;
  vx: number; vy: number;
  history: Point[];
  type: 'background' | 'bright';
  colour: string;
  speed: number;
}

function readAccent(): string {
  return (
    getComputedStyle(document.documentElement)
      .getPropertyValue('--color-accent')
      .trim() || '#7c6fcd'
  );
}

function buildParticles(w: number, h: number, accent: string): Particle[] {
  const brightColors = [accent, AMBER, TEAL];
  let brightIdx = 0;
  return Array.from({ length: PARTICLE_COUNT }, () => {
    const isBright = Math.random() < BRIGHT_RATIO;
    const colour = isBright ? brightColors[brightIdx++ % 3] : accent;
    return {
      x: Math.random() * w,
      y: Math.random() * h,
      vx: 0, vy: 0,
      history: [],
      type: isBright ? 'bright' : 'background',
      colour,
      speed: 0.3 + Math.random() * 0.5,
    };
  });
}

function stepParticle(p: Particle, w: number, h: number, time: number) {
  // Two additional harmonics break the single-attractor circular pattern
  const angle =
    Math.sin(p.x * 0.004 + time * 0.0003) *
    Math.cos(p.y * 0.004 + time * 0.0002) * Math.PI * 2
    + Math.sin(p.x * 0.009 - p.y * 0.006 + time * 0.0001) * Math.PI * 0.5
    + Math.cos(p.x * 0.006 + p.y * 0.008 - time * 0.00015) * Math.PI * 0.3;

  p.vx += Math.cos(angle) * p.speed * 0.1;
  p.vy += Math.sin(angle) * p.speed * 0.1;
  p.vx *= 0.96;
  p.vy *= 0.96;

  p.history.push({ x: p.x, y: p.y });
  if (p.history.length > TAIL_LENGTH) p.history.shift();

  p.x += p.vx;
  p.y += p.vy;

  // Wrap edges — re-enter from opposite side at random perpendicular position
  if (p.x < -2) { p.x = w + 2; p.y = Math.random() * h; p.history = []; }
  else if (p.x > w + 2) { p.x = -2; p.y = Math.random() * h; p.history = []; }
  if (p.y < -2) { p.y = h + 2; p.x = Math.random() * w; p.history = []; }
  else if (p.y > h + 2) { p.y = -2; p.x = Math.random() * w; p.history = []; }
}

function drawParticle(
  ctx: CanvasRenderingContext2D,
  p: Particle,
  opacity: number,
) {
  if (p.history.length < 2) return;

  ctx.save();
  ctx.strokeStyle = p.colour;
  ctx.lineCap = 'round';
  ctx.lineWidth = p.type === 'background' ? 1 : 1.5;

  // Tail segments: quadratic alpha ramp — oldest is transparent, newest is bright
  for (let i = 0; i < p.history.length - 1; i++) {
    const t = (i + 1) / p.history.length;
    ctx.globalAlpha = opacity * t * t;
    ctx.beginPath();
    ctx.moveTo(p.history[i].x, p.history[i].y);
    ctx.lineTo(p.history[i + 1].x, p.history[i + 1].y);
    ctx.stroke();
  }

  // Final segment from last history point to current position — full opacity
  // The current position is the "head" (brightest point of the trail)
  ctx.globalAlpha = opacity;
  ctx.beginPath();
  ctx.moveTo(p.history[p.history.length - 1].x, p.history[p.history.length - 1].y);
  ctx.lineTo(p.x, p.y);
  ctx.stroke();

  ctx.restore();
}

export function HeroCanvas() {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current as HTMLCanvasElement;
    if (!canvas) return;
    const ctx = canvas.getContext('2d') as CanvasRenderingContext2D;
    if (!ctx) return;

    let particles: Particle[] = [];
    let rafId = 0;
    let time = 0;
    let accent = readAccent();

    const prefersReduced = window.matchMedia(
      '(prefers-reduced-motion: reduce)',
    ).matches;

    function resize() {
      const rect = canvas.getBoundingClientRect();
      const w = Math.round(rect.width);
      const h = Math.round(rect.height);
      if (w === 0 || h === 0) return;
      canvas.width = w;
      canvas.height = h;
    }

    function draw() {
      if (canvas.width === 0 || canvas.height === 0) return;

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Layer 1: background particles — full bleed, low opacity
      for (const p of particles) {
        if (p.type === 'background') drawParticle(ctx, p, 0.12);
      }

      // Layer 2: bright particles — full bleed, high opacity
      for (const p of particles) {
        if (p.type === 'bright') drawParticle(ctx, p, 0.7);
      }
    }

    let isInViewport = true;
    let isRunning = false;

    function startLoop() {
      if (prefersReduced || isRunning || !isInViewport || document.hidden) return;
      isRunning = true;
      rafId = requestAnimationFrame(loop);
    }

    function stopLoop() {
      if (!isRunning) return;
      isRunning = false;
      cancelAnimationFrame(rafId);
      rafId = 0;
    }

    function loop() {
      if (!isRunning) return;
      time++;
      const w = canvas.width;
      const h = canvas.height;
      for (const p of particles) stepParticle(p, w, h, time);
      draw();
      rafId = requestAnimationFrame(loop);
    }

    resize();
    const w0 = canvas.width || 800;
    const h0 = canvas.height || 600;
    particles = buildParticles(w0, h0, accent);

    const startTimer = setTimeout(() => {
      if (prefersReduced) {
        draw();
      } else {
        startLoop();
      }
    }, 60);

    const heroSection =
      (canvas.closest('section') as HTMLElement) ||
      (canvas.offsetParent as HTMLElement) ||
      document.body;

    const ro = new ResizeObserver(() => {
      resize();
      if (prefersReduced) setTimeout(() => draw(), 60);
    });
    ro.observe(heroSection);

    // Pause animation when hero scrolls off-screen or tab is hidden to save CPU/battery
    const io = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (!entry) return;
        isInViewport = entry.isIntersecting;
        if (isInViewport) {
          startLoop();
        } else {
          stopLoop();
        }
      },
      { rootMargin: '150px' },
    );
    io.observe(heroSection);

    const onVisibilityChange = () => {
      if (document.hidden) {
        stopLoop();
      } else {
        startLoop();
      }
    };
    document.addEventListener('visibilitychange', onVisibilityChange);

    const themeObserver = new MutationObserver(() => {
      accent = readAccent();
      const brightColors = [accent, AMBER, TEAL];
      let brightIdx = 0;
      for (const p of particles) {
        p.colour = p.type === 'bright'
          ? brightColors[brightIdx++ % 3]
          : accent;
      }
      if (prefersReduced) draw();
    });
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['class', 'data-theme'],
    });

    return () => {
      clearTimeout(startTimer);
      stopLoop();
      io.disconnect();
      document.removeEventListener('visibilitychange', onVisibilityChange);
      ro.disconnect();
      themeObserver.disconnect();
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      style={{
        position: 'absolute',
        top: 0,
        left: 0,
        width: '100%',
        height: '100%',
        pointerEvents: 'none',
        zIndex: 0,
        display: 'block',
      }}
    />
  );
}
