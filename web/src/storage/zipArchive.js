/**
 * Zero-dependency pure-JS uncompressed (STORE) ZIP archive builder,
 * case-insensitive unique layer export filename helper, and Safari-safe
 * download trigger for batch PNG export (Issue #251).
 */

export const DEFAULT_EXPORT_PREFIX = 'assetink';
export const DEFAULT_REVOKE_DELAY_MS = 1500;

const ZIP_LOCAL_FILE_HEADER_SIG = 0x04034b50;
const ZIP_CENTRAL_DIR_HEADER_SIG = 0x02014b50;
const ZIP_END_OF_CENTRAL_DIR_SIG = 0x06054b50;
const ZIP_VERSION_2_0 = 20;
const ZIP_FLAG_UTF8 = 0x0800;
const ZIP_METHOD_STORE = 0;
const ZIP_MAX_ENTRIES = 0xffff;
const ZIP_MAX_UINT32 = 0xffffffff;

const TEXT_ENCODER = new TextEncoder();

const CRC32_TABLES = (() => {
  const t0 = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let bit = 0; bit < 8; bit += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    t0[i] = c >>> 0;
  }
  const t1 = new Uint32Array(256);
  const t2 = new Uint32Array(256);
  const t3 = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    t1[i] = (t0[i] >>> 8) ^ t0[t0[i] & 0xff];
    t2[i] = (t1[i] >>> 8) ^ t0[t1[i] & 0xff];
    t3[i] = (t2[i] >>> 8) ^ t0[t2[i] & 0xff];
  }
  return { t0, t1, t2, t3 };
})();

const CRC32_TABLE = CRC32_TABLES.t0;

function toUint8Array(data, label = 'data') {
  if (data instanceof Uint8Array) {
    return data;
  }
  if (data instanceof ArrayBuffer) {
    return new Uint8Array(data);
  }
  if (ArrayBuffer.isView(data)) {
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  }
  throw new TypeError(`${label} must be a Uint8Array, ArrayBuffer, or ArrayBufferView.`);
}

function encodeDosDateTime(value) {
  const date = value instanceof Date && !Number.isNaN(value.getTime()) ? value : new Date();
  const year = Math.max(1980, Math.min(2107, date.getFullYear()));
  const month = date.getMonth() + 1;
  const day = date.getDate();
  const hours = date.getHours();
  const minutes = date.getMinutes();
  const seconds = Math.floor(date.getSeconds() / 2);

  const dosTime = ((hours & 0x1f) << 11) | ((minutes & 0x3f) << 5) | (seconds & 0x1f);
  const dosDate = (((year - 1980) & 0x7f) << 9) | ((month & 0x0f) << 5) | (day & 0x1f);
  return { dosTime, dosDate };
}

function sanitizeSegment(text, maxLen = 64, extension = '') {
  let cleaned = String(text ?? '').trim();
  if (extension) {
    const escapedExt = extension.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    cleaned = cleaned.replace(new RegExp(`\\.${escapedExt}$`, 'i'), '');
  }
  cleaned = cleaned
    .replace(/[\\/:*?"<>|\u0000-\u001f]+/g, '-')
    .replace(/\s+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^[-.]+|[-.]+$/g, '');

  const codePoints = Array.from(cleaned);
  if (codePoints.length > maxLen) {
    cleaned = codePoints.slice(0, maxLen).join('').replace(/^[-.]+|[-.]+$/g, '');
  }
  return cleaned;
}

/**
 * Compute exact IEEE 802.3 CRC-32 checksum over a byte sequence using fast slice-by-4 table.
 *
 * @param {Uint8Array | ArrayBuffer | ArrayBufferView} bytes
 * @returns {number} Unsigned 32-bit CRC-32 integer
 */
export function crc32(bytes) {
  const view = toUint8Array(bytes, 'bytes');
  let crc = 0xffffffff;
  const len = view.length;
  let offset = 0;

  const { t0, t1, t2, t3 } = CRC32_TABLES;

  // Align byteOffset to a 4-byte boundary for Uint32Array access
  const align = (4 - (view.byteOffset & 3)) & 3;
  const preLen = len < align ? len : align;
  while (offset < preLen) {
    crc = t0[(crc ^ view[offset]) & 0xff] ^ (crc >>> 8);
    offset += 1;
  }

  // Slice-by-4 main loop over 32-bit words
  const u32Words = Math.floor((len - offset) / 4);
  if (u32Words > 0) {
    const u32 = new Uint32Array(view.buffer, view.byteOffset + offset, u32Words);
    for (let j = 0; j < u32Words; j += 1) {
      const one = u32[j] ^ crc;
      crc = t3[one & 0xff] ^ t2[(one >>> 8) & 0xff] ^ t1[(one >>> 16) & 0xff] ^ t0[(one >>> 24) & 0xff];
    }
    offset += u32Words * 4;
  }

  // Trailing bytes
  while (offset < len) {
    crc = t0[(crc ^ view[offset]) & 0xff] ^ (crc >>> 8);
    offset += 1;
  }

  return (crc ^ 0xffffffff) >>> 0;
}

/**
 * Build an uncompressed (ZIP STORE, method 0) archive with UTF-8 filename flags.
 *
 * @param {Array<{ name: string, data: Uint8Array | ArrayBuffer | ArrayBufferView, lastModified?: Date }>} entries
 * @returns {Uint8Array}
 */
export function buildZipArchive(entries = []) {
  if (!entries || typeof entries[Symbol.iterator] !== 'function') {
    throw new TypeError('buildZipArchive requires an iterable of { name, data } entries.');
  }

  const list = Array.from(entries);
  if (list.length > ZIP_MAX_ENTRIES) {
    throw new RangeError(`ZIP archive supports at most ${ZIP_MAX_ENTRIES} entries.`);
  }

  const prepared = [];
  let localSectionSize = 0;
  let centralDirSize = 0;

  for (let i = 0; i < list.length; i += 1) {
    const entry = list[i];
    if (!entry || typeof entry.name !== 'string' || entry.name.length === 0) {
      throw new Error(`ZIP entry at index ${i} must have a non-empty string name.`);
    }

    const nameBytes = TEXT_ENCODER.encode(entry.name);
    if (nameBytes.length > 0xffff) {
      throw new RangeError(`ZIP entry name at index ${i} exceeds 65535 UTF-8 bytes.`);
    }

    const dataBytes = toUint8Array(entry.data, `entries[${i}].data`);
    if (dataBytes.length > ZIP_MAX_UINT32) {
      throw new RangeError(`ZIP entry data at index ${i} exceeds 4 GiB ZIP32 limit.`);
    }

    const { dosTime, dosDate } = encodeDosDateTime(entry.lastModified);
    const crc = crc32(dataBytes);
    const localHeaderOffset = localSectionSize;

    localSectionSize += 30 + nameBytes.length + dataBytes.length;
    centralDirSize += 46 + nameBytes.length;

    if (localSectionSize + centralDirSize + 22 > ZIP_MAX_UINT32) {
      throw new RangeError('Total ZIP archive size exceeds 4 GiB ZIP32 limit.');
    }

    prepared.push({
      nameBytes,
      dataBytes,
      dosTime,
      dosDate,
      crc,
      localHeaderOffset,
    });
  }

  const totalSize = localSectionSize + centralDirSize + 22;
  const output = new Uint8Array(totalSize);
  let offset = 0;

  // Single-pass fast byte packing for Local File Headers + raw STORE payloads
  for (let i = 0; i < prepared.length; i += 1) {
    const item = prepared[i];
    const { nameBytes, dataBytes, dosTime, dosDate, crc } = item;
    const size = dataBytes.length;
    const nlen = nameBytes.length;

    output[offset] = 0x50; output[offset + 1] = 0x4b; output[offset + 2] = 0x03; output[offset + 3] = 0x04;
    output[offset + 4] = 20; output[offset + 5] = 0;
    output[offset + 6] = 0x00; output[offset + 7] = 0x08;
    output[offset + 8] = 0; output[offset + 9] = 0;
    output[offset + 10] = dosTime & 0xff; output[offset + 11] = (dosTime >>> 8) & 0xff;
    output[offset + 12] = dosDate & 0xff; output[offset + 13] = (dosDate >>> 8) & 0xff;
    output[offset + 14] = crc & 0xff; output[offset + 15] = (crc >>> 8) & 0xff;
    output[offset + 16] = (crc >>> 16) & 0xff; output[offset + 17] = (crc >>> 24) & 0xff;
    output[offset + 18] = size & 0xff; output[offset + 19] = (size >>> 8) & 0xff;
    output[offset + 20] = (size >>> 16) & 0xff; output[offset + 21] = (size >>> 24) & 0xff;
    output[offset + 22] = size & 0xff; output[offset + 23] = (size >>> 8) & 0xff;
    output[offset + 24] = (size >>> 16) & 0xff; output[offset + 25] = (size >>> 24) & 0xff;
    output[offset + 26] = nlen & 0xff; output[offset + 27] = (nlen >>> 8) & 0xff;
    output[offset + 28] = 0; output[offset + 29] = 0;
    offset += 30;

    output.set(nameBytes, offset);
    offset += nlen;

    output.set(dataBytes, offset);
    offset += size;
  }

  const centralDirOffset = offset;

  // Single-pass fast byte packing for Central Directory File Headers
  for (let i = 0; i < prepared.length; i += 1) {
    const item = prepared[i];
    const { nameBytes, dataBytes, dosTime, dosDate, crc, localHeaderOffset } = item;
    const size = dataBytes.length;
    const nlen = nameBytes.length;

    output[offset] = 0x50; output[offset + 1] = 0x4b; output[offset + 2] = 0x01; output[offset + 3] = 0x02;
    output[offset + 4] = 20; output[offset + 5] = 0;
    output[offset + 6] = 20; output[offset + 7] = 0;
    output[offset + 8] = 0x00; output[offset + 9] = 0x08;
    output[offset + 10] = 0; output[offset + 11] = 0;
    output[offset + 12] = dosTime & 0xff; output[offset + 13] = (dosTime >>> 8) & 0xff;
    output[offset + 14] = dosDate & 0xff; output[offset + 15] = (dosDate >>> 8) & 0xff;
    output[offset + 16] = crc & 0xff; output[offset + 17] = (crc >>> 8) & 0xff;
    output[offset + 18] = (crc >>> 16) & 0xff; output[offset + 19] = (crc >>> 24) & 0xff;
    output[offset + 20] = size & 0xff; output[offset + 21] = (size >>> 8) & 0xff;
    output[offset + 22] = (size >>> 16) & 0xff; output[offset + 23] = (size >>> 24) & 0xff;
    output[offset + 24] = size & 0xff; output[offset + 25] = (size >>> 8) & 0xff;
    output[offset + 26] = (size >>> 16) & 0xff; output[offset + 27] = (size >>> 24) & 0xff;
    output[offset + 28] = nlen & 0xff; output[offset + 29] = (nlen >>> 8) & 0xff;
    output[offset + 30] = 0; output[offset + 31] = 0;
    output[offset + 32] = 0; output[offset + 33] = 0;
    output[offset + 34] = 0; output[offset + 35] = 0;
    output[offset + 36] = 0; output[offset + 37] = 0;
    output[offset + 38] = 0; output[offset + 39] = 0; output[offset + 40] = 0; output[offset + 41] = 0;
    output[offset + 42] = localHeaderOffset & 0xff; output[offset + 43] = (localHeaderOffset >>> 8) & 0xff;
    output[offset + 44] = (localHeaderOffset >>> 16) & 0xff; output[offset + 45] = (localHeaderOffset >>> 24) & 0xff;
    offset += 46;

    output.set(nameBytes, offset);
    offset += nlen;
  }

  // Write End of Central Directory Record
  const entryCount = prepared.length;
  output[offset] = 0x50; output[offset + 1] = 0x4b; output[offset + 2] = 0x05; output[offset + 3] = 0x06;
  output[offset + 4] = 0; output[offset + 5] = 0;
  output[offset + 6] = 0; output[offset + 7] = 0;
  output[offset + 8] = entryCount & 0xff; output[offset + 9] = (entryCount >>> 8) & 0xff;
  output[offset + 10] = entryCount & 0xff; output[offset + 11] = (entryCount >>> 8) & 0xff;
  output[offset + 12] = centralDirSize & 0xff; output[offset + 13] = (centralDirSize >>> 8) & 0xff;
  output[offset + 14] = (centralDirSize >>> 16) & 0xff; output[offset + 15] = (centralDirSize >>> 24) & 0xff;
  output[offset + 16] = centralDirOffset & 0xff; output[offset + 17] = (centralDirOffset >>> 8) & 0xff;
  output[offset + 18] = (centralDirOffset >>> 16) & 0xff; output[offset + 19] = (centralDirOffset >>> 24) & 0xff;
  output[offset + 20] = 0; output[offset + 21] = 0;

  return output;
}

/**
 * Build a ZIP archive Blob with MIME type `application/zip`.
 *
 * @param {Array<{ name: string, data: Uint8Array | ArrayBuffer | ArrayBufferView, lastModified?: Date }>} entries
 * @returns {Blob}
 */
export function buildZipBlob(entries = []) {
  const bytes = buildZipArchive(entries);
  return new Blob([bytes], { type: 'application/zip' });
}

/**
 * Generate sanitized, strictly unique export filenames for an ordered list of layers.
 * Enforces case-insensitive uniqueness for macOS APFS and Windows NTFS safety while
 * preserving readable Unicode/Japanese/ASCII layer names.
 *
 * @param {Array<{ name?: string, id?: string }>} layers
 * @param {{ prefix?: string, extension?: string }} [options]
 * @returns {string[]}
 */
export function buildUniqueExportFilenames(
  layers = [],
  { prefix = DEFAULT_EXPORT_PREFIX, extension = 'png' } = {}
) {
  if (!layers || typeof layers[Symbol.iterator] !== 'function') {
    throw new TypeError('buildUniqueExportFilenames requires an iterable of layers.');
  }

  const cleanExt = sanitizeSegment(String(extension ?? '').replace(/^\.+/, ''), 16) || 'png';
  const cleanPrefix =
    prefix === ''
      ? ''
      : sanitizeSegment(prefix, 48) || DEFAULT_EXPORT_PREFIX;

  const usedLower = new Set();
  const result = [];
  let index = 0;

  for (const layer of layers) {
    index += 1;
    const rawName = layer && typeof layer === 'object' ? layer.name : '';
    const rawId = layer && typeof layer === 'object' ? layer.id : '';
    const cleanName =
      sanitizeSegment(rawName, 64, cleanExt) ||
      sanitizeSegment(rawId, 32, cleanExt) ||
      `layer-${index}`;

    const stem = cleanPrefix ? `${cleanPrefix}_${cleanName}` : cleanName;
    let candidate = `${stem}.${cleanExt}`;
    let suffix = 2;

    while (usedLower.has(candidate.toLowerCase())) {
      candidate = `${stem}_${suffix}.${cleanExt}`;
      suffix += 1;
    }

    usedLower.add(candidate.toLowerCase());
    result.push(candidate);
  }

  return result;
}

/**
 * Trigger a browser ZIP file download via Blob + URL.createObjectURL with delayed revoke
 * for macOS Safari download-manager reliability.
 *
 * @param {Blob} blob
 * @param {string} filename
 * @param {{ doc?: Document | null, urlApi?: typeof URL | null, revokeDelayMs?: number }} [options]
 * @returns {{ blob: Blob, filename: string, byteLength: number, downloaded: boolean }}
 */
export function triggerZipDownload(
  blob,
  filename,
  {
    doc = typeof document !== 'undefined' ? document : null,
    urlApi = typeof URL !== 'undefined' ? URL : null,
    revokeDelayMs = DEFAULT_REVOKE_DELAY_MS,
  } = {}
) {
  if (!doc || !urlApi || typeof urlApi.createObjectURL !== 'function') {
    return { blob, filename, byteLength: blob ? blob.size : 0, downloaded: false };
  }

  const objectUrl = urlApi.createObjectURL(blob);
  const anchor = doc.createElement('a');
  anchor.href = objectUrl;
  anchor.download = filename;
  anchor.rel = 'noopener';
  anchor.style.display = 'none';

  const container = doc.body || doc.documentElement;
  if (container) {
    container.appendChild(anchor);
  }
  anchor.click();
  if (anchor.parentNode) {
    anchor.parentNode.removeChild(anchor);
  }

  if (typeof urlApi.revokeObjectURL === 'function') {
    if (revokeDelayMs > 0 && typeof setTimeout === 'function') {
      setTimeout(() => {
        try {
          urlApi.revokeObjectURL(objectUrl);
        } catch {
          // Ignore
        }
      }, revokeDelayMs);
    } else {
      try {
        urlApi.revokeObjectURL(objectUrl);
      } catch {
        // Ignore
      }
    }
  }

  return { blob, filename, byteLength: blob ? blob.size : 0, downloaded: true };
}
