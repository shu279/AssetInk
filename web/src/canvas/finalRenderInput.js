import { validateCanvasDimensions } from './coordinates.js';
import { SemanticMaskBuffer } from './semanticMask.js';

// Sample material IDs at global output pixel centers. Overlapping tiles then
// agree exactly, even when the output is not an integer multiple of the source.
function resizeMaterialIds(source, output, { x: left, y: top, width, height }) {
  const result = new SemanticMaskBuffer(width, height);
  const columns = new Uint32Array(width);
  for (let x = 0; x < width; x += 1) {
    columns[x] = Math.floor(((left + x + 0.5) * source.width) / output.width);
  }
  for (let y = 0; y < height; y += 1) {
    const row = Math.floor(((top + y + 0.5) * source.height) / output.height) * source.width;
    for (let x = 0; x < width; x += 1) {
      result.data[y * width + x] = source.data[row + columns[x]];
    }
  }
  return result;
}

function isEmpty(canvas) {
  const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
  for (let i = 3; i < pixels.length; i += 4) {
    if (pixels[i] !== 0) return false;
  }
  return true;
}

/** Prepare a whole layer or a tile in output coordinates without resizing the editing document. */
export function buildFinalRenderInput(layerStore, layerId, size, tile = null) {
  const output = validateCanvasDimensions(size.width, size.height);
  const { x, y } = tile || { x: 0, y: 0 };
  const { width, height } = tile ? validateCanvasDimensions(tile.width, tile.height) : output;
  if (tile && Math.max(width, height) > 2048) {
    throw new RangeError('Render tiles cannot exceed 2048 pixels per side.');
  }
  if (!Number.isInteger(x) || !Number.isInteger(y) || x < 0 || y < 0 ||
      x + width > output.width || y + height > output.height) {
    throw new RangeError('Render tile must lie within the output image.');
  }

  const source = layerStore.getLayerCompositeCanvas(layerId);
  if (!tile && isEmpty(source)) return null;
  if (!tile && source.width === width && source.height === height) {
    return layerStore.exportLayerApiInput(layerId, { compositeCanvas: source });
  }

  // Use the same transform for every tile, clipping to the tile-sized canvas.
  const compositeCanvas = layerStore._createCanvas(width, height);
  try {
    const ctx = compositeCanvas.getContext('2d');
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(source, -x, -y, output.width, output.height);
    if (tile && isEmpty(compositeCanvas)) return null;
    const mask = layerStore.getLayer(layerId).semanticMask;
    const semanticMask = resizeMaterialIds(mask, output, { x, y, width, height });
    return layerStore.exportLayerApiInput(layerId, { compositeCanvas, semanticMask });
  } finally {
    // Release the tile backing store before waiting for the server.
    compositeCanvas.width = 0;
  }
}
