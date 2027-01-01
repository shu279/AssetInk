import { generateRequestId } from '../api/client.js';
import { buildFinalRenderInput } from '../canvas/finalRenderInput.js';
import { decodePngBase64 } from '../canvas/layerStore.js';
import { finalRenderSize } from '../canvas/renderDimensions.js';

export const RENDER_SIZES = Object.freeze([1024, 1536, 2048]);

export function renderOptions({ width, height }, capabilities) {
  const limits = capabilities?.resolution;
  return RENDER_SIZES.map((edge) => {
    const size = finalRenderSize(width, height, edge);
    const supported = capabilities?.modes?.finish?.supported !== false &&
      size.width >= (limits?.min_width ?? 64) && size.width <= (limits?.max_width ?? 2048) &&
      size.height >= (limits?.min_height ?? 64) && size.height <= (limits?.max_height ?? 2048);
    return { ...size, edge, supported };
  });
}

// Only send API fields. The input also contains local document and preview metadata.
function finishPayload(input, manager, requestId) {
  const { layer_id, edit_revision, image_png_base64, global_prompt, negative_prompt, materials } = input;
  const payload = {
    request_id: requestId, layer_id, edit_revision, mode: 'finish',
    image_png_base64, global_prompt, negative_prompt,
    settings: manager.resolveGenerationSettings('finish'),
  };
  if (materials.length) payload.materials = materials;
  if (input.reference_image && manager.capabilities?.reference_image?.supported !== false) {
    payload.reference_image = input.reference_image;
  }
  return payload;
}

// Render one layer at a time, bottom to top. Only the finished composite is published.
// Canvas previews, selection masks and the editor's Undo history never participate.
export async function renderVisibleLayers(
  { layerStore, connectionManager: manager }, edge,
  { signal, onProgress }
) {
  const size = renderOptions(layerStore, manager.capabilities).find(option => option.edge === edge);
  if (!size?.supported || !manager.isGeneratable()) throw new Error('Render size unavailable.');
  const { width, height } = size;
  const output = layerStore._createCanvas(width, height);
  const ctx = output.getContext('2d');
  const layers = layerStore.getLayers().filter(layer => layer.visible && layer.opacity > 0);
  const epoch = manager.getConnectionEpoch();
  let rendered = 0;
  function checkCurrent() {
    signal.throwIfAborted();
    if (manager.getConnectionEpoch() !== epoch) throw new Error('Server connection changed.');
  }

  for (const [index, layer] of layers.entries()) {
    checkCurrent();
    const input = buildFinalRenderInput(layerStore, layer.id, size);
    if (!input) continue;
    const requestId = generateRequestId('render');
    const payload = finishPayload(input, manager, requestId);
    onProgress?.(index + 1, layers.length);
    const stop = () => manager.stopGeneration(requestId).catch(() => {});
    signal.addEventListener('abort', stop, { once: true });
    let response;
    try {
      response = await manager.submitGeneration(payload, { trigger: 'final_render' });
    } finally {
      signal.removeEventListener('abort', stop);
    }
    checkCurrent();
    if (response.status !== 'completed') {
      throw new Error(response.error?.userMessage || 'Render cancelled.');
    }
    const { data } = response;
    if (
      data.request_id !== requestId ||
      data.layer_id !== layer.id ||
      data.edit_revision !== input.edit_revision ||
      data.mode !== 'finish'
    ) {
      throw new Error('The response does not match this render.');
    }
    const image = await decodePngBase64(data.image_png_base64);
    checkCurrent();
    if ((image.naturalWidth || image.width) !== width || (image.naturalHeight || image.height) !== height) {
      throw new Error('The server returned an unexpected image size.');
    }
    ctx.globalAlpha = layer.opacity;
    ctx.drawImage(image, 0, 0);
    rendered++;
  }

  if (!rendered) throw new Error('No visible artwork to render.');
  const blob = await new Promise(resolve => output.toBlob(resolve, 'image/png'));
  checkCurrent();
  if (!blob) throw new Error('Could not encode the PNG.');
  return { canvas: output, blob, width, height };
}
