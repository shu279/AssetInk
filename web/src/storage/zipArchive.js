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

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let bit = 0; bit < 8; bit += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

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
 * Compute exact IEEE 802.3 CRC-32 checksum over a byte sequence.
 *
 * @param {Uint8Array | ArrayBuffer | ArrayBufferView} bytes
 * @returns {number} Unsigned 32-bit CRC-32 integer
 */
export function crc32(bytes) {
  const view = toUint8Array(bytes, 'bytes');
  let crc = 0xffffffff;
  for (let i = 0; i < view.length; i += 1) {
    crc = CRC32_TABLE[(crc ^ view[i]) & 0xff] ^ (crc >>> 8);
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
  const view = new DataView(output.buffer);
  let offset = 0;

  // Write Local File Headers + raw STORE payloads
  for (const item of prepared) {
    const { nameBytes, dataBytes, dosTime, dosDate, crc } = item;
    const size = dataBytes.length;

    view.setUint32(offset, ZIP_LOCAL_FILE_HEADER_SIG, true);
    view.setUint16(offset + 4, ZIP_VERSION_2_0, true);
    view.setUint16(offset + 6, ZIP_FLAG_UTF8, true);
    view.setUint16(offset + 8, ZIP_METHOD_STORE, true);
    view.setUint16(offset + 10, dosTime, true);
    view.setUint16(offset + 12, dosDate, true);
    view.setUint32(offset + 14, crc, true);
    view.setUint32(offset + 18, size, true);
    view.setUint32(offset + 22, size, true);
    view.setUint16(offset + 26, nameBytes.length, true);
    view.setUint16(offset + 28, 0, true);
    offset += 30;

    output.set(nameBytes, offset);
    offset += nameBytes.length;

    output.set(dataBytes, offset);
    offset += dataBytes.length;
  }

  const centralDirOffset = offset;

  // Write Central Directory File Headers
  for (const item of prepared) {
    const { nameBytes, dataBytes, dosTime, dosDate, crc, localHeaderOffset } = item;
    const size = dataBytes.length;

    view.setUint32(offset, ZIP_CENTRAL_DIR_HEADER_SIG, true);
    view.setUint16(offset + 4, ZIP_VERSION_2_0, true);
    view.setUint16(offset + 6, ZIP_VERSION_2_0, true);
    view.setUint16(offset + 8, ZIP_FLAG_UTF8, true);
    view.setUint16(offset + 10, ZIP_METHOD_STORE, true);
    view.setUint16(offset + 12, dosTime, true);
    view.setUint16(offset + 14, dosDate, true);
    view.setUint32(offset + 16, crc, true);
    view.setUint32(offset + 20, size, true);
    view.setUint32(offset + 24, size, true);
    view.setUint16(offset + 28, nameBytes.length, true);
    view.setUint16(offset + 30, 0, true);
    view.setUint16(offset + 32, 0, true);
    view.setUint16(offset + 34, 0, true);
    view.setUint16(offset + 36, 0, true);
    view.setUint32(offset + 38, 0, true);
    view.setUint32(offset + 42, localHeaderOffset, true);
    offset += 46;

    output.set(nameBytes, offset);
    offset += nameBytes.length;
  }

  // Write End of Central Directory Record
  view.setUint32(offset, ZIP_END_OF_CENTRAL_DIR_SIG, true);
  view.setUint16(offset + 4, 0, true);
  view.setUint16(offset + 6, 0, true);
  view.setUint16(offset + 8, prepared.length, true);
  view.setUint16(offset + 10, prepared.length, true);
  view.setUint32(offset + 12, centralDirSize, true);
  view.setUint32(offset + 16, centralDirOffset, true);
  view.setUint16(offset + 20, 0, true);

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
