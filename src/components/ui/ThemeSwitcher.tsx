import { useState, useEffect } from 'react';

function applyTheme(light: boolean) {
  document.documentElement.classList.toggle('light-theme', light);
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) meta.setAttribute('content', light ? 'light' : 'dark');
}

export function ThemeSwitcher() {
  const [isLight, setIsLight] = useState(false);

  // Sync initial state from localStorage after hydration and across browser tabs.
  useEffect(() => {
    try {
      const initial = localStorage.getItem('seeingml-theme') === 'light';
      setIsLight(initial);
      applyTheme(initial);
    } catch {
      // Storage blocked — keep warm-dark default.
    }

    function onStorage(e: StorageEvent) {
      if (e.key !== 'seeingml-theme') return;
      const light = e.newValue === 'light';
      setIsLight(light);
      applyTheme(light);
    }
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, []);

  function toggle() {
    const next = !isLight;
    setIsLight(next);
    applyTheme(next);
    try {
      localStorage.setItem('seeingml-theme', next ? 'light' : 'dark');
    } catch {
      // Theme still applies visually even when storage is blocked.
    }
  }

  return (
    <button
      type="button"
      onClick={toggle}
      aria-label={isLight ? 'Switch to dark theme' : 'Switch to light theme'}
      className="min-h-[36px] min-w-[36px] cursor-pointer rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-1.5 text-sm text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
    >
      <span aria-hidden="true">{isLight ? '☀' : '☾'}</span>
    </button>
  );
}
