// Keep server requests within the standard finish limit. The two sides of an
// interior boundary see the same 256 px of source art, including material IDs.
const MAX_TILE = 2048;
const OVERLAP = 256;

function spans(length) {
  if (length <= MAX_TILE) return [[0, length]];
  const count = Math.ceil((length - OVERLAP) / (MAX_TILE - OVERLAP));
  const boundary = i => Math.round((length * i) / (count * 8)) * 8;
  return Array.from({ length: count }, (_, i) => [
    i === 0 ? 0 : boundary(i) - OVERLAP / 2,
    i === count - 1 ? length : boundary(i + 1) + OVERLAP / 2,
  ]);
}

export function renderTiles({ width, height }) {
  const columns = spans(width);
  return spans(height).flatMap(([y, bottom]) =>
    columns.map(([x, right]) => ({ x, y, width: right - x, height: bottom - y }))
  );
}

// The two ramps sum to one in the overlap. Multiplying horizontal and vertical
// ramps preserves the same property where four corners meet.
function fade(ctx, width, height, horizontal, start, end) {
  if (!start && !end) return;
  const ramp = horizontal
    ? ctx.createLinearGradient(0, 0, width, 0)
    : ctx.createLinearGradient(0, 0, 0, height);
  const fraction = OVERLAP / (horizontal ? width : height);
  if (start) {
    ramp.addColorStop(0, 'transparent');
    ramp.addColorStop(fraction, 'black');
  }
  if (end) {
    ramp.addColorStop(1 - fraction, 'black');
    ramp.addColorStop(1, 'transparent');
  }
  ctx.fillStyle = ramp;
  ctx.fillRect(0, 0, width, height);
}

// Accumulate weighted, premultiplied RGBA on an isolated layer. Source-over
// inside overlaps would darken translucent areas and leave gaps at the seams.
export function addRenderTile(target, scratch, image, { x, y, width, height }) {
  scratch.width = width;
  scratch.height = height;
  const ctx = scratch.getContext('2d');
  ctx.drawImage(image, 0, 0);
  ctx.globalCompositeOperation = 'destination-in';
  fade(ctx, width, height, true, x > 0, x + width < target.width);
  fade(ctx, width, height, false, y > 0, y + height < target.height);
  const out = target.getContext('2d');
  out.globalCompositeOperation = 'lighter';
  out.drawImage(scratch, x, y);
}
