// New projects store their editing dimensions using the existing project format.
export const ASPECT_RATIOS = Object.freeze([
  { label: '1:1', w: 1, h: 1 },
  { label: '1:2', w: 1, h: 2 },
  { label: '2:3', w: 2, h: 3 },
  { label: '3:4', w: 3, h: 4 },
  { label: '4:5', w: 4, h: 5 },
  { label: '9:16', w: 9, h: 16 },
  { label: 'A4', w: 210, h: 297 },
]);

export function fitLongEdge(width, height, longEdge = 1024) {
  const scale = longEdge / Math.max(width, height);
  return { width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)) };
}

// Reuse the original ratio to avoid doubling the rounding error of a 1024 px drawing.
export function finalRenderSize(width, height, longEdge) {
  if (Math.max(width, height) === 1024) {
    for (const { w, h } of ASPECT_RATIOS) {
      const portrait = fitLongEdge(w, h);
      if (Math.min(width, height) === portrait.width) {
        return width > height ? fitLongEdge(h, w, longEdge) : fitLongEdge(w, h, longEdge);
      }
    }
  }
  return fitLongEdge(width, height, longEdge);
}
