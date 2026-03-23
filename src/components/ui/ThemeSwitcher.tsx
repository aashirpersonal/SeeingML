import { useState, useEffect } from 'react';

export function ThemeSwitcher() {
  const [isLight, setIsLight] = useState(false);

  // Sync initial state from localStorage after hydration.
  useEffect(() => {
    setIsLight(localStorage.getItem('seeingml-theme') === 'light');
  }, []);

  function toggle() {
    const next = !isLight;
    setIsLight(next);
    if (next) {
      document.documentElement.classList.add('light-theme');
      localStorage.setItem('seeingml-theme', 'light');
    } else {
      document.documentElement.classList.remove('light-theme');
      localStorage.setItem('seeingml-theme', 'dark');
    }
  }

  return (
    <button
      type="button"
      onClick={toggle}
      aria-label={isLight ? 'Switch to dark theme' : 'Switch to light theme'}
      className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-1.5 text-sm text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
    >
      {isLight ? '☀' : '☾'}
    </button>
  );
}
