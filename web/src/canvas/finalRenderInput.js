import { validateCanvasDimensions } from './coordinates.js';
import { SemanticMaskBuffer } from './semanticMask.js';

// Sample the material ID at each destination pixel center. Scaling the index map
// once keeps adjacent masks binary and disjoint, even for non-integer ratios.
function resizeMaterialIds(source, width, height) {
  const result = new SemanticMaskBuffer(width, height);
  const columns = new Uint32Array(width);
  for (let x = 0; x < width; x += 1) {
    columns[x] = Math.floor(((x + 0.5) * source.width) / width);
  }
  for (let y = 0; y < height; y += 1) {
    const row = Math.floor(((y + 0.5) * source.height) / height) * source.width;
    for (let x = 0; x < width; x += 1) {
      result.data[y * width + x] = source.data[row + columns[x]];
    }
  }
  return result;
}

/** Prepare a full-layer finish request without resizing the editing document. */
export function buildFinalRenderInput(layerStore, layerId, size) {
  const { width, height } = validateCanvasDimensions(size.width, size.height);
  const source = layerStore.getLayerCompositeCanvas(layerId);
  const pixels = source.getContext('2d').getImageData(0, 0, source.width, source.height).data;
  let alphaIndex = 3;
  while (alphaIndex < pixels.length && pixels[alphaIndex] === 0) alphaIndex += 4;
  if (alphaIndex >= pixels.length) return null;

  if (source.width === width && source.height === height) {
    return layerStore.exportLayerApiInput(layerId, { compositeCanvas: source });
  }

  const compositeCanvas = layerStore._createCanvas(width, height);
  const ctx = compositeCanvas.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, 0, 0, width, height);
  const semanticMask = resizeMaterialIds(layerStore.getLayer(layerId).semanticMask, width, height);
  return layerStore.exportLayerApiInput(layerId, { compositeCanvas, semanticMask });
}
