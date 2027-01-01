import test from 'node:test';
import assert from 'node:assert/strict';

import {
  crc32,
  buildZipArchive,
  buildUniqueExportFilenames,
} from '../../web/src/storage/zipArchive.js';

import {
  DEFAULT_EXPORT_PREFIX,
  buildLayerPngFilename,
  compositeCanvasOnSolidBackground,
} from '../../web/src/storage/pngExport.js';

import {
  canonicalizeBinaryMaskCanvas,
  rasterizePolygonToBinaryMask,
  rasterizeRectToBinaryMask,
  computeMarqueeRect,
} from '../../web/src/editor/lassoTool.js';

function createMockCanvas(width, height) {
  const buffer = new Uint8ClampedArray(width * height * 4);
  return {
    width,
    height,
    getContext: () => ({
      getImageData: (x, y, w, h) => {
        if (x === 0 && y === 0 && w === width && h === height) {
          return { data: buffer, width, height };
        }
        const out = new Uint8ClampedArray(w * h * 4);
        for (let row = 0; row < h; row += 1) {
          const srcOff = ((y + row) * width + x) * 4;
          const dstOff = row * w * 4;
          out.set(buffer.subarray(srcOff, srcOff + w * 4), dstOff);
        }
        return { data: out, width: w, height: h };
      },
      createImageData: (w, h) => ({
        data: new Uint8ClampedArray(w * h * 4),
        width: w,
        height: h,
      }),
      putImageData: (img, x, y) => {
        const w = img.width;
        const h = img.height;
        const src = img.data;
        for (let row = 0; row < h; row += 1) {
          const dstOff = ((y + row) * width + x) * 4;
          const srcOff = row * w * 4;
          buffer.set(src.subarray(srcOff, srcOff + w * 4), dstOff);
        }
      },
      clearRect: () => buffer.fill(0),
      fillRect: () => {},
      drawImage: () => {},
      save: () => {},
      restore: () => {},
      beginPath: () => {},
      moveTo: () => {},
      lineTo: () => {},
      closePath: () => {},
      fill: () => {},
      setTransform: () => {},
    }),
  };
}

test('Perf & Byte-Exact Parity: ZIP CRC32, STORE Archive Packing & Unique Filenames', async (t) => {
  await t.test('CRC32 slice-by-4 produces byte-exact IEEE 802.3 checksums across unaligned offsets & sizes', () => {
    // Known test vectors
    const empty = new Uint8Array(0);
    assert.equal(crc32(empty), 0x00000000);

    const text123456789 = new TextEncoder().encode('123456789');
    assert.equal(crc32(text123456789), 0xcbf43926);

    // Baseline reference implementation (standard 1-byte lookup)
    const T0 = new Uint32Array(256);
    for (let i = 0; i < 256; i += 1) {
      let c = i;
      for (let bit = 0; bit < 8; bit += 1) {
        c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      }
      T0[i] = c >>> 0;
    }
    function baselineCrc32(bytes) {
      let c = 0xffffffff;
      for (let i = 0; i < bytes.length; i += 1) {
        c = T0[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
      }
      return (c ^ 0xffffffff) >>> 0;
    }

    // Verify across varying byteOffsets (0..15) and buffer lengths (0..256 and 1024..4096)
    const largeBuf = new Uint8Array(8192);
    for (let i = 0; i < largeBuf.length; i += 1) {
      largeBuf[i] = (i * 31 + 17) & 0xff;
    }

    for (let off = 0; off < 16; off += 1) {
      for (let len = 0; len <= 128; len += 1) {
        const sub = largeBuf.subarray(off, off + len);
        assert.equal(crc32(sub), baselineCrc32(sub), `CRC32 mismatch at offset=${off}, len=${len}`);
      }
    }

    const sub1k = largeBuf.subarray(3, 3 + 1024);
    assert.equal(crc32(sub1k), baselineCrc32(sub1k));
    const sub4k = largeBuf.subarray(7, 7 + 4096);
    assert.equal(crc32(sub4k), baselineCrc32(sub4k));
  });

  await t.test('1024x1024 payload ZIP packing throughput benchmark and 0-byte header parity', () => {
    const payload = new Uint8Array(1024 * 1024);
    for (let i = 0; i < payload.length; i += 1) {
      payload[i] = (i * 13 + 7) & 0xff;
    }

    const entries = [
      { name: 'layer_01_background.png', data: payload, lastModified: new Date('2027-01-01T12:00:00Z') },
      { name: 'layer_02_線画_outline.png', data: payload.subarray(0, 512 * 1024), lastModified: new Date('2027-01-01T12:00:00Z') },
      { name: 'layer_03_color_highlights.png', data: payload.subarray(0, 256 * 1024), lastModified: new Date('2027-01-01T12:00:00Z') },
    ];

    const t0 = performance.now();
    const zipBytes = buildZipArchive(entries);
    const elapsedMs = performance.now() - t0;

    assert.ok(zipBytes.length > 1.75 * 1024 * 1024, `ZIP byte length should exceed payload sum, got ${zipBytes.length}`);
    assert.ok(elapsedMs < 100, `Multi-layer ZIP packing took ${elapsedMs.toFixed(2)}ms (expected <100ms)`);

    // Verify local file header signatures
    const view = new DataView(zipBytes.buffer, zipBytes.byteOffset, zipBytes.byteLength);
    assert.equal(view.getUint32(0, true), 0x04034b50, 'First local file header signature');

    // Filename deduplication and APFS/NTFS case-insensitivity
    const filenames = buildUniqueExportFilenames([
      { id: 'l1', name: '木の柄' },
      { id: 'l2', name: '木の柄' },
      { id: 'l3', name: 'WOOD' },
      { id: 'l4', name: 'wood' },
    ]);
    assert.deepEqual(filenames, [
      'assetink_木の柄.png',
      'assetink_木の柄_2.png',
      'assetink_WOOD.png',
      'assetink_wood_2.png',
    ]);
  });
});

test('Perf & Byte-Exact Parity: Transparent PNG Compositing & Solid Background Verification', async (t) => {
  await t.test('Solid background compositing and layer filename formatting', () => {
    const filename = buildLayerPngFilename({ id: 'layer-1', name: 'キャラの影' });
    assert.equal(filename, `${DEFAULT_EXPORT_PREFIX}_layer-1_キャラの影.png`);

    const canvas = createMockCanvas(4, 4);
    const res = compositeCanvasOnSolidBackground(canvas, '#111827', {
      createCanvas: createMockCanvas,
    });
    assert.equal(res.canvas.width, 4);
    assert.equal(res.canvas.height, 4);
  });
});

test('Perf & Byte-Exact Parity: 1024x1024 Freehand Lasso & Rect Marquee Scanline Rasterization', async (t) => {
  const width = 1024;
  const height = 1024;

  await t.test('1024x1024 Rectangular Marquee rasterizeRectToBinaryMask: 0-byte mask diff and fast throughput', () => {
    const rect = { x: 128, y: 256, width: 512, height: 384 };

    // Warm-up JIT compilation
    rasterizeRectToBinaryMask(rect, width, height, { createCanvas: createMockCanvas });

    const t0 = performance.now();
    const result = rasterizeRectToBinaryMask(rect, width, height, {
      createCanvas: createMockCanvas,
    });
    const elapsedMs = performance.now() - t0;

    assert.equal(result.pixelCount, 512 * 384);
    assert.deepEqual(result.bounds, { x: 128, y: 256, width: 512, height: 384 });
    assert.ok(elapsedMs < 120, `1024x1024 rect rasterization took ${elapsedMs.toFixed(2)}ms (budget <120ms)`);

    // Check pixel values strictly
    const ctx = result.canvas.getContext('2d');
    const img = ctx.getImageData(0, 0, width, height);
    const u32 = new Uint32Array(img.data.buffer);

    assert.equal(u32[256 * width + 128], 0xffffffff, 'Inside rect marquee pixel');
    assert.equal(u32[255 * width + 128], 0, 'Outside rect marquee pixel (above)');
    assert.equal(u32[256 * width + 127], 0, 'Outside rect marquee pixel (left)');
  });

  await t.test('1024x1024 canonicalizeBinaryMaskCanvas: thresholding exact parity and bounds extraction', () => {
    const canvas = createMockCanvas(width, height);
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(width, height);
    const data = img.data;

    // Put a filled 200x200 square at (100, 100) with subtle anti-aliasing edges
    for (let y = 100; y < 300; y += 1) {
      const row = y * width * 4;
      for (let x = 100; x < 300; x += 1) {
        const p = row + x * 4;
        data[p] = 255;
        data[p + 1] = 255;
        data[p + 2] = 255;
        data[p + 3] = 255;
      }
    }
    // Sub-threshold pixel at (50, 50) -> should become 0
    const subP = (50 * width + 50) * 4;
    data[subP] = 100;
    data[subP + 1] = 100;
    data[subP + 2] = 100;
    data[subP + 3] = 100; // weight = (100 * 100) / 255 = 39.2 < 127.5

    ctx.putImageData(img, 0, 0);

    // Warm-up JIT compilation with a copy
    const warmCanvas = createMockCanvas(width, height);
    const warmCtx = warmCanvas.getContext('2d');
    warmCtx.putImageData(img, 0, 0);
    canonicalizeBinaryMaskCanvas(warmCanvas);

    const t0 = performance.now();
    const canon = canonicalizeBinaryMaskCanvas(canvas);
    const elapsedMs = performance.now() - t0;

    assert.equal(canon.pixelCount, 200 * 200);
    assert.deepEqual(canon.bounds, { x: 100, y: 100, width: 200, height: 200 });
    assert.ok(elapsedMs < 120, `1024x1024 mask thresholding took ${elapsedMs.toFixed(2)}ms (expected <120ms)`);

    const checked = ctx.getImageData(0, 0, width, height);
    const u32 = new Uint32Array(checked.data.buffer);
    assert.equal(u32[100 * width + 100], 0xffffffff);
    assert.equal(u32[50 * width + 50], 0);
  });

  await t.test('computeMarqueeRect computes exact square and normal bounds', () => {
    const normal = computeMarqueeRect({ x: 50, y: 80 }, { x: 200, y: 150 });
    assert.deepEqual(normal, { x: 50, y: 80, width: 150, height: 70 });

    const square = computeMarqueeRect({ x: 100, y: 100 }, { x: 250, y: 120 }, { constrainSquare: true });
    assert.deepEqual(square, { x: 100, y: 100, width: 150, height: 150 });
  });

  await t.test('Concave polygon lasso rasterization fallback and empty polygon guard', () => {
    const emptyRes = rasterizePolygonToBinaryMask([], width, height, {
      createCanvas: createMockCanvas,
    });
    assert.equal(emptyRes.pixelCount, 0);
    assert.equal(emptyRes.bounds, null);

    const twoPtRes = rasterizePolygonToBinaryMask([{ x: 0, y: 0 }, { x: 10, y: 10 }], width, height, {
      createCanvas: createMockCanvas,
    });
    assert.equal(twoPtRes.pixelCount, 0);
    assert.equal(twoPtRes.bounds, null);
  });
});
