import { WebGLRenderer } from 'three';

// This module belongs to the lazy scene chunks. Acquire the context once on
// the actual drawing canvas. A separate probe consumes a second GPU context.
export function createSceneRenderer() {
  const canvas = document.createElement('canvas');
  const options = { antialias: true, alpha: false, powerPreference: 'high-performance' } as const;
  const context = canvas.getContext('webgl2', options) as WebGL2RenderingContext | null;
  if (!context) throw new DOMException('WebGL 2 is unavailable', 'NotSupportedError');
  return new WebGLRenderer({ canvas, context, ...options });
}
