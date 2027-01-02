/**
 * Object Palette, HSV/RGB Color Conversion, and Global Prompt Settings Store (Issue #6).
 *
 * Key design guarantees:
 * - Each material has an immutable string `id` (e.g. "mat_wood") and a strictly monotonic,
 *   never-reused positive Uint16 `maskIndex` (1..65535) used by per-layer SemanticMaskBuffer.
 * - Multiple materials may share the exact same #RRGGBB color (e.g. brown "Wood" vs brown "Metal")
 *   because masks track `maskIndex` / `id`, never RGB color matching.
 * - Editing a material's `name` or `prompt` mutates only that material's metadata without
 *   altering `id`, `maskIndex`, or any unrelated region's semantic mask.
 * - Global style prompt (`globalPrompt`) and negative prompt (`negativePrompt`) are managed
 *   separately from per-material prompts and shared across all layers.
 */

import { clamp } from './coordinates.js';
import { MaterialReferenceRegistry } from './materialReferenceHelper.js';

export const MAX_MATERIALS = 16;

export function normalizeHexColor(hex, fallback = '#8B5A2B') {
  if (typeof hex !== 'string') return fallback;
  const trimmed = hex.trim();
  const shortMatch = /^#([0-9a-fA-F]{3})$/.exec(trimmed);
  if (shortMatch) {
    const [r, g, b] = shortMatch[1].toUpperCase().split('');
    return `#${r}${r}${g}${g}${b}${b}`;
  }
  const fullMatch = /^#([0-9a-fA-F]{6})$/.exec(trimmed);
  if (fullMatch) {
    return `#${fullMatch[1].toUpperCase()}`;
  }
  return fallback;
}

export function hexToRgb(hex) {
  const norm = normalizeHexColor(hex, '#000000');
  return {
    r: parseInt(norm.slice(1, 3), 16),
    g: parseInt(norm.slice(3, 5), 16),
    b: parseInt(norm.slice(5, 7), 16),
  };
}

export function rgbToHex(r, g, b) {
  const toByte = (v) => clamp(Math.round(Number(v) || 0), 0, 255).toString(16).padStart(2, '0').toUpperCase();
  return `#${toByte(r)}${toByte(g)}${toByte(b)}`;
}

/**
 * Convert HSV (h: 0..360, s: 0..1, v: 0..1) to sRGB (0..255 integers).
 */
export function hsvToRgb(h, s, v) {
  const hue = ((Number(h) % 360) + 360) % 360;
  const sat = clamp(Number(s), 0, 1);
  const val = clamp(Number(v), 0, 1);

  const c = val * sat;
  const x = c * (1 - Math.abs(((hue / 60) % 2) - 1));
  const m = val - c;

  let r1 = 0;
  let g1 = 0;
  let b1 = 0;
  if (hue < 60) [r1, g1, b1] = [c, x, 0];
  else if (hue < 120) [r1, g1, b1] = [x, c, 0];
  else if (hue < 180) [r1, g1, b1] = [0, c, x];
  else if (hue < 240) [r1, g1, b1] = [0, x, c];
  else if (hue < 300) [r1, g1, b1] = [x, 0, c];
  else [r1, g1, b1] = [c, 0, x];

  return {
    r: Math.round((r1 + m) * 255),
    g: Math.round((g1 + m) * 255),
    b: Math.round((b1 + m) * 255),
  };
}

export function hsvToHex(h, s, v) {
  const { r, g, b } = hsvToRgb(h, s, v);
  return rgbToHex(r, g, b);
}

/**
 * Convert sRGB (0..255) to HSV (h: 0..360, s: 0..1, v: 0..1).
 */
export function rgbToHsv(r, g, b) {
  const rn = clamp(Number(r) || 0, 0, 255) / 255;
  const gn = clamp(Number(g) || 0, 0, 255) / 255;
  const bn = clamp(Number(b) || 0, 0, 255) / 255;

  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const d = max - min;

  let h = 0;
  if (d > 1e-9) {
    if (max === rn) h = 60 * (((gn - bn) / d) % 6);
    else if (max === gn) h = 60 * ((bn - rn) / d + 2);
    else h = 60 * ((rn - gn) / d + 4);
  }
  if (h < 0) h += 360;

  const s = max === 0 ? 0 : d / max;
  const v = max;
  return { h, s, v };
}

export function hexToHsv(hex) {
  const { r, g, b } = hexToRgb(hex);
  return rgbToHsv(r, g, b);
}

function clampOpacity(value, fallback = 1.0) {
  const num = Number(value);
  return clamp(Number.isFinite(num) ? num : fallback, 0.01, 1.0);
}

function normalizePaletteWithOpacities(colors, opacities, fallbackColor, fallbackOpacity) {
  const outColors = [];
  const outOpacities = [];
  const seen = new Set();
  const hasOpacities = Array.isArray(opacities);
  const safeFallbackOpacity = clampOpacity(fallbackOpacity, 1.0);

  const push = (color, rawOpacity) => {
    const norm = normalizeHexColor(color, '');
    if (!norm || seen.has(norm)) return;
    seen.add(norm);
    outColors.push(norm);
    const hasExplicitOpacity =
      rawOpacity !== null &&
      rawOpacity !== undefined &&
      rawOpacity !== '' &&
      typeof rawOpacity !== 'boolean' &&
      Number.isFinite(Number(rawOpacity));
    outOpacities.push(
      hasExplicitOpacity ? clampOpacity(rawOpacity, safeFallbackOpacity) : safeFallbackOpacity
    );
  };

  if (Array.isArray(colors)) {
    for (let i = 0; i < colors.length; i += 1) {
      push(colors[i], hasOpacities && i < opacities.length ? opacities[i] : undefined);
    }
  }
  if (outColors.length === 0) {
    push(fallbackColor, safeFallbackOpacity);
  }
  return { paletteColors: outColors, paletteOpacities: outOpacities };
}

export class PaletteStore {
  constructor({ maxMaterials = MAX_MATERIALS, initialMaterials = null } = {}) {
    this.maxMaterials = Math.max(1, maxMaterials);
    this._listeners = new Set();
    this._idSeq = 0;
    this._maskIndexSeq = 0;

    this.globalPrompt = '';
    this.negativePrompt = '';
    this.referenceImage = null; // Optional slot: { image_png_base64, mode: 'style', weight: 0.6 }
    this._materialReferences = new MaterialReferenceRegistry();
    this._serverSupportsPerMaterialReference = null; // null = offline/unknown, true/false = connected capability
    this.materials = [];
    this._materialsById = new Map();
    this._materialsByMaskIndex = new Map();
    this.activeMaterialId = null;

    if (Array.isArray(initialMaterials)) {
      for (const m of initialMaterials) {
        this.addMaterial(m, { select: false });
      }
      if (this.materials.length > 0) {
        this.activeMaterialId = this.materials[0].id;
      }
    } else {
      this._loadDefaultMaterials();
    }
  }

  _loadDefaultMaterials() {
    this.addMaterial(
      {
        id: 'mat_wood',
        name: 'Wood Handle',
        prompt: 'warm carved cedar wood handle, matte grain, crisp edges',
        color: '#8B5A2B',
        paletteColors: ['#8B5A2B', '#C19A6B', '#5C3A1E'],
        opacity: 1.0,
      },
      { select: true }
    );
    this.addMaterial(
      {
        id: 'mat_metal',
        name: 'Metal Ornament',
        prompt: 'brushed silver metal ornament, clean cel-shaded specular highlights',
        color: '#B0B8C1',
        paletteColors: ['#B0B8C1', '#6D7682', '#E6ECF2'],
        opacity: 1.0,
      },
      { select: false }
    );
  }

  getMaterials() {
    return this.materials;
  }

  getMaterial(id) {
    if (typeof id !== 'string' || !id) return null;
    return this._materialsById.get(id) || null;
  }

  getMaterialByMaskIndex(maskIndex) {
    if (typeof maskIndex !== 'number') return null;
    return this._materialsByMaskIndex.get(maskIndex) || null;
  }

  getActiveMaterial() {
    return this.getMaterial(this.activeMaterialId) || this.materials[0] || null;
  }

  setActiveMaterial(id) {
    const mat = this.getMaterial(id);
    if (!mat) {
      return { ok: false, reason: 'not_found', id };
    }
    const prevId = this.activeMaterialId;
    this.activeMaterialId = mat.id;
    this._emit('material:active', { id: mat.id, prevId, material: this._cloneMaterial(mat) });
    return { ok: true, id: mat.id, material: this._cloneMaterial(mat) };
  }

  /**
   * Register a new object material. Allows duplicate colors/names; assigns an immutable `id`
   * and strictly monotonic `maskIndex` (never reused after deletion).
   */
  addMaterial(
    {
      id = null,
      maskIndex = null,
      name = '',
      prompt = '',
      color = '#8B5A2B',
      paletteColors = null,
      paletteOpacities = null,
      palette_opacities = null,
      opacity = 1.0,
    } = {},
    { select = true } = {}
  ) {
    if (this.materials.length >= this.maxMaterials) {
      return { ok: false, reason: 'max_materials_reached', maxMaterials: this.maxMaterials };
    }

    let finalId = typeof id === 'string' && id.trim() ? id.trim() : null;
    if (finalId && this.getMaterial(finalId)) {
      return { ok: false, reason: 'duplicate_id', id: finalId };
    }
    if (!finalId) {
      do {
        this._idSeq += 1;
        finalId = `mat_${String(this._idSeq).padStart(2, '0')}`;
      } while (this.getMaterial(finalId));
    }

    let finalMaskIndex;
    if (Number.isInteger(maskIndex) && maskIndex >= 1 && maskIndex <= 65535 && !this.getMaterialByMaskIndex(maskIndex)) {
      finalMaskIndex = maskIndex;
      if (maskIndex > this._maskIndexSeq) {
        this._maskIndexSeq = maskIndex;
      }
    } else {
      this._maskIndexSeq += 1;
      if (this._maskIndexSeq > 65535) {
        return { ok: false, reason: 'mask_index_exhausted' };
      }
      finalMaskIndex = this._maskIndexSeq;
    }

    const normColor = normalizeHexColor(color, '#8B5A2B');
    const fallbackOpacity = clampOpacity(opacity, 1.0);
    const rawOpacities = paletteOpacities !== null && paletteOpacities !== undefined
      ? paletteOpacities
      : palette_opacities;
    const { paletteColors: normPalette, paletteOpacities: normOpacities } =
      normalizePaletteWithOpacities(paletteColors, rawOpacities, normColor, fallbackOpacity);
    const activeIdx = normPalette.indexOf(normColor);
    const normOpacity =
      activeIdx >= 0 && Array.isArray(rawOpacities) && activeIdx < rawOpacities.length
        ? normOpacities[activeIdx]
        : fallbackOpacity;
    const finalName = String(name || '').trim() || `Material ${this.materials.length + 1}`;

    const record = {
      id: finalId,
      maskIndex: finalMaskIndex,
      name: finalName,
      prompt: String(prompt ?? ''),
      color: normColor,
      paletteColors: normPalette,
      paletteOpacities: normOpacities,
      opacity: normOpacity,
    };

    this.materials.push(record);
    this._materialsById.set(record.id, record);
    this._materialsByMaskIndex.set(record.maskIndex, record);
    if (select || !this.activeMaterialId) {
      this.activeMaterialId = record.id;
    }
    this._emit('material:add', { material: this._cloneMaterial(record) });
    return { ok: true, material: this._cloneMaterial(record) };
  }

  /**
   * Update material metadata (name, prompt, color, paletteColors, paletteOpacities, opacity).
   * Immutable `id` and `maskIndex` are NEVER modified so semantic masks stay intact.
   */
  updateMaterial(id, patch = {}) {
    const mat = this.getMaterial(id);
    if (!mat) {
      return { ok: false, reason: 'not_found', id };
    }

    let changed = false;
    if (patch.name !== undefined) {
      const nextName = String(patch.name).trim();
      if (nextName && nextName !== mat.name) {
        mat.name = nextName;
        changed = true;
      }
    }
    if (patch.prompt !== undefined) {
      const nextPrompt = String(patch.prompt);
      if (nextPrompt !== mat.prompt) {
        mat.prompt = nextPrompt;
        changed = true;
      }
    }
    if (patch.color !== undefined) {
      const nextColor = normalizeHexColor(patch.color, mat.color);
      if (nextColor !== mat.color) {
        // The picker sets the current paint color. Only Add Color saves a swatch.
        mat.color = nextColor;
        changed = true;
      }
    }
    const rawPatchOpacities =
      patch.paletteOpacities !== undefined ? patch.paletteOpacities : patch.palette_opacities;
    if (Array.isArray(patch.paletteColors)) {
      let seededOpacities = rawPatchOpacities;
      if (!Array.isArray(seededOpacities)) {
        const prevMap = new Map();
        for (let i = 0; i < mat.paletteColors.length; i += 1) {
          prevMap.set(mat.paletteColors[i], mat.paletteOpacities[i]);
        }
        seededOpacities = patch.paletteColors.map((c) => {
          const norm = normalizeHexColor(c, '');
          return prevMap.has(norm) ? prevMap.get(norm) : mat.opacity;
        });
      }
      const normalized = normalizePaletteWithOpacities(
        patch.paletteColors,
        seededOpacities,
        mat.color,
        mat.opacity
      );
      mat.paletteColors = normalized.paletteColors;
      mat.paletteOpacities = normalized.paletteOpacities;
      if (Array.isArray(rawPatchOpacities) && patch.opacity === undefined) {
        const activeIdx = mat.paletteColors.indexOf(mat.color);
        if (activeIdx >= 0) {
          mat.opacity = mat.paletteOpacities[activeIdx];
        }
      }
      changed = true;
    } else if (Array.isArray(rawPatchOpacities)) {
      const normalized = normalizePaletteWithOpacities(
        mat.paletteColors,
        rawPatchOpacities,
        mat.color,
        mat.opacity
      );
      mat.paletteOpacities = normalized.paletteOpacities;
      if (patch.opacity === undefined) {
        const activeIdx = mat.paletteColors.indexOf(mat.color);
        if (activeIdx >= 0) {
          mat.opacity = mat.paletteOpacities[activeIdx];
        }
      }
      changed = true;
    }
    if (patch.opacity !== undefined) {
      const nextOpacity = clamp(Number(patch.opacity), 0.01, 1.0);
      if (Number.isFinite(nextOpacity)) {
        if (Math.abs(nextOpacity - mat.opacity) > 1e-6) {
          mat.opacity = nextOpacity;
          changed = true;
        }
        const activeIdx = mat.paletteColors.indexOf(mat.color);
        if (activeIdx >= 0 && Math.abs(nextOpacity - mat.paletteOpacities[activeIdx]) > 1e-6) {
          mat.paletteOpacities[activeIdx] = nextOpacity;
          changed = true;
        }
      }
    }

    if (changed) {
      this._emit('material:update', { id: mat.id, material: this._cloneMaterial(mat) });
    }
    return { ok: true, changed, material: this._cloneMaterial(mat) };
  }

  getPaletteColorOpacity(id, hex) {
    const mat = this.getMaterial(id);
    if (!mat) return null;
    const norm = normalizeHexColor(hex, '');
    const idx = mat.paletteColors.indexOf(norm);
    return idx >= 0 ? mat.paletteOpacities[idx] : null;
  }

  addPaletteColor(id, hex, opacity = undefined) {
    const mat = this.getMaterial(id);
    if (!mat) return { ok: false, reason: 'not_found', id };
    const norm = normalizeHexColor(hex, '');
    if (!norm) return { ok: false, reason: 'invalid_color', hex };
    const existingIdx = mat.paletteColors.indexOf(norm);
    if (existingIdx >= 0) {
      mat.color = norm;
      mat.opacity = mat.paletteOpacities[existingIdx];
    } else {
      const hasExplicitOpacity =
        opacity !== undefined &&
        opacity !== null &&
        opacity !== '' &&
        typeof opacity !== 'boolean' &&
        Number.isFinite(Number(opacity));
      const nextOpacity = hasExplicitOpacity ? clampOpacity(opacity, mat.opacity) : mat.opacity;
      mat.paletteColors.push(norm);
      mat.paletteOpacities.push(nextOpacity);
      mat.color = norm;
      mat.opacity = nextOpacity;
    }
    this._emit('material:update', { id: mat.id, material: this._cloneMaterial(mat) });
    return { ok: true, material: this._cloneMaterial(mat) };
  }

  selectPaletteColor(id, hex) {
    const mat = this.getMaterial(id);
    if (!mat) return { ok: false, reason: 'not_found', id };
    const norm = normalizeHexColor(hex, '');
    if (!norm) return { ok: false, reason: 'invalid_color', hex };
    const idx = mat.paletteColors.indexOf(norm);
    if (idx >= 0) {
      mat.color = norm;
      mat.opacity = mat.paletteOpacities[idx];
    } else {
      mat.paletteColors.push(norm);
      mat.paletteOpacities.push(mat.opacity);
      mat.color = norm;
    }
    this._emit('material:update', { id: mat.id, material: this._cloneMaterial(mat) });
    return { ok: true, material: this._cloneMaterial(mat) };
  }

  removePaletteColor(id, hex) {
    const mat = this.getMaterial(id);
    if (!mat) return { ok: false, reason: 'not_found', id };
    if (mat.paletteColors.length <= 1) {
      return { ok: false, reason: 'min_colors_reached', id };
    }
    const norm = normalizeHexColor(hex, '');
    const idx = mat.paletteColors.indexOf(norm);
    if (idx < 0) return { ok: false, reason: 'color_not_found', hex };
    mat.paletteColors.splice(idx, 1);
    mat.paletteOpacities.splice(idx, 1);
    if (mat.color === norm) {
      mat.color = mat.paletteColors[0];
      mat.opacity = mat.paletteOpacities[0];
    }
    this._emit('material:update', { id: mat.id, material: this._cloneMaterial(mat) });
    return { ok: true, material: this._cloneMaterial(mat) };
  }

  deleteMaterial(id, { nextActiveId = null } = {}) {
    if (this.materials.length <= 1) {
      return { ok: false, reason: 'min_materials_reached', id };
    }
    const idx = this.materials.findIndex((m) => m.id === id);
    if (idx < 0) return { ok: false, reason: 'not_found', id };
    const [removed] = this.materials.splice(idx, 1);
    this._materialsById.delete(removed.id);
    this._materialsByMaskIndex.delete(removed.maskIndex);
    this._materialReferences.clear(removed.id);
    if (this.activeMaterialId === removed.id) {
      if (nextActiveId && this.getMaterial(nextActiveId)) {
        this.activeMaterialId = nextActiveId;
      } else {
        const nextIdx = Math.min(idx, this.materials.length - 1);
        this.activeMaterialId = this.materials[nextIdx].id;
      }
    }
    this._emit('material:delete', {
      id: removed.id,
      maskIndex: removed.maskIndex,
      activeMaterialId: this.activeMaterialId,
    });
    return {
      ok: true,
      removed: this._cloneMaterial(removed),
      removedIndex: idx,
      activeMaterialId: this.activeMaterialId,
    };
  }

  /**
   * Re-insert a previously removed material preserving its exact immutable `id` and
   * `maskIndex` (used for atomic Undo/Redo of auto-registered materials such as Place Image).
   */
  restoreMaterial(
    materialRecord,
    index = null,
    { select = true, nextActiveId = null, reference = null } = {}
  ) {
    if (!materialRecord || typeof materialRecord !== 'object') {
      return { ok: false, reason: 'invalid_material' };
    }
    if (this.materials.length >= this.maxMaterials) {
      return { ok: false, reason: 'max_materials_reached', maxMaterials: this.maxMaterials };
    }

    const finalId =
      typeof materialRecord.id === 'string' && materialRecord.id.trim()
        ? materialRecord.id.trim()
        : null;
    if (!finalId) {
      return { ok: false, reason: 'invalid_id' };
    }
    if (this.getMaterial(finalId)) {
      return { ok: false, reason: 'duplicate_id', id: finalId };
    }

    const finalMaskIndex = materialRecord.maskIndex;
    if (!Number.isInteger(finalMaskIndex) || finalMaskIndex < 1 || finalMaskIndex > 65535) {
      return { ok: false, reason: 'invalid_mask_index', maskIndex: finalMaskIndex };
    }
    if (this.getMaterialByMaskIndex(finalMaskIndex)) {
      return { ok: false, reason: 'duplicate_mask_index', maskIndex: finalMaskIndex };
    }
    if (finalMaskIndex > this._maskIndexSeq) {
      this._maskIndexSeq = finalMaskIndex;
    }

    const normColor = normalizeHexColor(materialRecord.color, '#8B5A2B');
    const fallbackOpacity = clampOpacity(materialRecord.opacity, 1.0);
    const rawOpacities =
      materialRecord.paletteOpacities !== undefined
        ? materialRecord.paletteOpacities
        : materialRecord.palette_opacities;
    const { paletteColors: normPalette, paletteOpacities: normOpacities } =
      normalizePaletteWithOpacities(
        materialRecord.paletteColors || materialRecord.palette_colors,
        rawOpacities,
        normColor,
        fallbackOpacity
      );
    const activeIdx = normPalette.indexOf(normColor);
    const normOpacity =
      activeIdx >= 0 && Array.isArray(rawOpacities) && activeIdx < rawOpacities.length
        ? normOpacities[activeIdx]
        : fallbackOpacity;
    const finalName =
      String(materialRecord.name || '').trim() || `Material ${this.materials.length + 1}`;

    const record = {
      id: finalId,
      maskIndex: finalMaskIndex,
      name: finalName,
      prompt: String(materialRecord.prompt ?? ''),
      color: normColor,
      paletteColors: normPalette,
      paletteOpacities: normOpacities,
      opacity: normOpacity,
    };

    const insertIndex = Number.isInteger(index)
      ? clamp(index, 0, this.materials.length)
      : this.materials.length;
    this.materials.splice(insertIndex, 0, record);
    this._materialsById.set(record.id, record);
    this._materialsByMaskIndex.set(record.maskIndex, record);

    if (reference) {
      this._materialReferences.set(record.id, reference);
    }

    if (nextActiveId && this.getMaterial(nextActiveId)) {
      this.activeMaterialId = nextActiveId;
    } else if (select || !this.activeMaterialId) {
      this.activeMaterialId = record.id;
    }

    this._emit('material:add', {
      material: this._cloneMaterial(record),
      index: insertIndex,
      restored: true,
    });
    return { ok: true, material: this._cloneMaterial(record), index: insertIndex };
  }

  // --- Per-Material Reference Images (Issue #79, strictly keyed by material.id) ---

  setMaterialReference(materialId, rawRef) {
    if (!this.getMaterial(materialId)) {
      return { ok: false, reason: 'not_found', id: materialId };
    }
    const res = this._materialReferences.set(materialId, rawRef);
    if (res.ok && res.changed) {
      const detail = {
        action: rawRef === null || rawRef === undefined ? 'clear' : 'set',
        id: res.id,
        reference: res.reference || null,
        revision: res.revision,
        globalRevision: this._materialReferences.getGlobalRevision(),
      };
      this._emit('palette:material-reference', detail);
      this._emit('palette:change', { reason: 'material-reference', ...detail });
    }
    return res;
  }

  getMaterialReference(materialId) {
    if (!this.getMaterial(materialId)) {
      return null;
    }
    return this._materialReferences.get(materialId);
  }

  setMaterialReferenceWeight(materialId, weight) {
    if (!this.getMaterial(materialId)) {
      return { ok: false, reason: 'not_found', id: materialId };
    }
    const res = this._materialReferences.setWeight(materialId, weight);
    if (res.ok && res.changed) {
      const detail = {
        action: 'weight',
        id: res.id,
        weight: res.reference.weight,
        reference: res.reference,
        revision: res.revision,
        globalRevision: this._materialReferences.getGlobalRevision(),
      };
      this._emit('palette:material-reference', detail);
      this._emit('palette:change', { reason: 'material-reference', ...detail });
    }
    return res;
  }

  setMaterialReferenceMode(materialId, mode) {
    if (!this.getMaterial(materialId)) {
      return { ok: false, reason: 'not_found', id: materialId };
    }
    const res = this._materialReferences.setMode(materialId, mode);
    if (res.ok && res.changed) {
      const detail = {
        action: 'mode',
        id: res.id,
        mode: res.reference.mode,
        reference: res.reference,
        revision: res.revision,
        globalRevision: this._materialReferences.getGlobalRevision(),
      };
      this._emit('palette:material-reference', detail);
      this._emit('palette:change', { reason: 'material-reference', ...detail });
    }
    return res;
  }

  clearMaterialReference(materialId) {
    const res = this._materialReferences.clear(materialId);
    if (res.ok && res.changed) {
      const detail = {
        action: 'clear',
        id: res.id,
        reference: null,
        revision: res.revision,
        globalRevision: this._materialReferences.getGlobalRevision(),
      };
      this._emit('palette:material-reference', detail);
      this._emit('palette:change', { reason: 'material-reference', ...detail });
    }
    return res;
  }

  getMaterialReferenceRegistry() {
    return this._materialReferences;
  }

  getMaterialReferenceRevision(materialId = null) {
    if (typeof materialId === 'string' && materialId.trim()) {
      return this._materialReferences.getRevision(materialId);
    }
    return this._materialReferences.getGlobalRevision();
  }

  setServerPerMaterialReferenceSupport(supported) {
    const next = supported === true ? true : supported === false ? false : null;
    if (this._serverSupportsPerMaterialReference === next) {
      return false;
    }
    this._serverSupportsPerMaterialReference = next;
    this._emit('palette:capabilities', { supportsPerMaterialReference: next });
    return true;
  }

  getServerPerMaterialReferenceSupport() {
    return this._serverSupportsPerMaterialReference;
  }

  setGlobalPrompt(text) {
    const next = String(text ?? '');
    if (this.globalPrompt === next) return;
    this.globalPrompt = next;
    this._emit('global:prompt', { globalPrompt: this.globalPrompt });
  }

  setNegativePrompt(text) {
    const next = String(text ?? '');
    if (this.negativePrompt === next) return;
    this.negativePrompt = next;
    this._emit('global:negative', { negativePrompt: this.negativePrompt });
  }

  setReferenceImage(refObj) {
    if (!refObj) {
      this.referenceImage = null;
    } else {
      this.referenceImage = {
        image_png_base64: String(refObj.image_png_base64 || ''),
        mode: String(refObj.mode || 'style'),
        weight: clamp(Number.isFinite(Number(refObj.weight)) ? Number(refObj.weight) : 0.6, 0, 1),
      };
    }
    this._emit('global:reference', { referenceImage: this.referenceImage });
  }

  getState() {
    return {
      globalPrompt: this.globalPrompt,
      negativePrompt: this.negativePrompt,
      referenceImage: this.referenceImage ? { ...this.referenceImage } : null,
      activeMaterialId: this.activeMaterialId,
      maxMaterials: this.maxMaterials,
      materials: this.materials.map((m) => this._cloneMaterial(m)),
      materialReferences: this._materialReferences.toJSON().byMaterialId,
      materialReferenceRevision: this._materialReferences.getGlobalRevision(),
      serverSupportsPerMaterialReference: this._serverSupportsPerMaterialReference,
    };
  }

  /**
   * Lossless JSON serialization for Issue #14 project save/reload and Issue #79 per-material references.
   */
  serialize() {
    const matRefs = this._materialReferences.toJSON();
    const out = {
      version: 1,
      idSeq: this._idSeq,
      maskIndexSeq: this._maskIndexSeq,
      globalPrompt: this.globalPrompt,
      negativePrompt: this.negativePrompt,
      referenceImage: this.referenceImage ? { ...this.referenceImage } : null,
      activeMaterialId: this.activeMaterialId,
      materials: this.materials.map((m) => this._cloneMaterial(m)),
    };
    if (Object.keys(matRefs.byMaterialId).length > 0) {
      out.materialReferences = matRefs;
    }
    return out;
  }

  toJSON() {
    return this.serialize();
  }

  /**
   * Restore exact palette state (including immutable ids, maskIndices, and optional
   * per-material references) from serialized JSON with 100% legacy v1 backward compatibility.
   */
  deserialize(data) {
    if (!data || !Array.isArray(data.materials)) {
      throw new TypeError('Invalid serialized palette data.');
    }
    this.materials = [];
    if (this._materialsById) this._materialsById.clear();
    else this._materialsById = new Map();
    if (this._materialsByMaskIndex) this._materialsByMaskIndex.clear();
    else this._materialsByMaskIndex = new Map();
    this._idSeq = Number.isInteger(data.idSeq) ? data.idSeq : 0;
    this._maskIndexSeq = Number.isInteger(data.maskIndexSeq) ? data.maskIndexSeq : 0;
    this.globalPrompt = String(data.globalPrompt ?? '');
    this.negativePrompt = String(data.negativePrompt ?? '');
    this.referenceImage = data.referenceImage
      ? {
          image_png_base64: String(data.referenceImage.image_png_base64 || ''),
          mode: String(data.referenceImage.mode || 'style'),
          weight: clamp(Number(data.referenceImage.weight ?? 0.6), 0, 1),
        }
      : null;

    for (const m of data.materials) {
      this.addMaterial(
        {
          id: m.id,
          maskIndex: m.maskIndex,
          name: m.name,
          prompt: m.prompt,
          color: m.color,
          paletteColors: m.paletteColors || m.palette_colors || [m.color],
          paletteOpacities: m.paletteOpacities || m.palette_opacities || null,
          opacity: m.opacity,
        },
        { select: false }
      );
    }

    const validIds = new Set(this.materials.map((m) => m.id));
    const parsedRefs = MaterialReferenceRegistry.fromJSON(data);
    const filteredById = {};
    for (const id of parsedRefs.listMaterialIds()) {
      if (validIds.has(id)) {
        const ref = parsedRefs.get(id);
        if (ref) filteredById[id] = ref;
      }
    }
    for (const m of data.materials) {
      if (m && typeof m === 'object' && m.reference && validIds.has(m.id) && !filteredById[m.id]) {
        const tmp = new MaterialReferenceRegistry();
        const res = tmp.set(m.id, m.reference);
        if (res.ok && res.reference) {
          filteredById[m.id] = res.reference;
        }
      }
    }
    this._materialReferences.fromJSON({ version: 1, byMaterialId: filteredById }, { silent: true });

    if (data.activeMaterialId && this.getMaterial(data.activeMaterialId)) {
      this.activeMaterialId = data.activeMaterialId;
    } else if (this.materials.length > 0) {
      this.activeMaterialId = this.materials[0].id;
    } else {
      this.activeMaterialId = null;
    }

    this._emit('palette:restore', this.getState());
    return this.getState();
  }

  fromJSON(data) {
    return this.deserialize(data);
  }

  static fromJSON(data) {
    const store = new PaletteStore({ initialMaterials: [] });
    store.deserialize(data);
    return store;
  }

  _cloneMaterial(m) {
    return {
      id: m.id,
      maskIndex: m.maskIndex,
      name: m.name,
      prompt: m.prompt,
      color: m.color,
      paletteColors: m.paletteColors.slice(),
      paletteOpacities: m.paletteOpacities.slice(),
      opacity: m.opacity,
    };
  }

  subscribe(listener) {
    this._listeners.add(listener);
    return () => {
      this._listeners.delete(listener);
    };
  }

  _emit(type, detail) {
    for (const listener of this._listeners) {
      listener({ type, detail });
    }
  }
}
