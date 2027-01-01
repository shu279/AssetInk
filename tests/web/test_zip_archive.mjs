import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import test from 'node:test';

import {
  DEFAULT_EXPORT_PREFIX,
  DEFAULT_REVOKE_DELAY_MS,
  buildUniqueExportFilenames,
  buildZipArchive,
  buildZipBlob,
  crc32,
  triggerZipDownload,
} from '../../web/src/storage/zipArchive.js';

function makeFakePngBytes(seedByte, payloadLength = 64) {
  // Minimal PNG-like binary signature + deterministic payload bytes
  const sig = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  const bytes = new Uint8Array(sig.length + payloadLength);
  bytes.set(sig, 0);
  for (let i = 0; i < payloadLength; i += 1) {
    bytes[sig.length + i] = (seedByte + i * 31) & 0xff;
  }
  return bytes;
}

function inspectZipWithPython(zipBytes) {
  const pyScript = [
    'import base64, io, json, sys, zipfile',
    'raw = sys.stdin.buffer.read()',
    'with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:',
    '    bad = zf.testzip()',
    '    entries = []',
    '    for info in zf.infolist():',
    '        entries.append({',
    '            "filename": info.filename,',
    '            "compress_type": info.compress_type,',
    '            "flag_bits": info.flag_bits,',
    '            "CRC": info.CRC,',
    '            "file_size": info.file_size,',
    '            "compress_size": info.compress_size,',
    '            "data_b64": base64.b64encode(zf.read(info.filename)).decode("ascii"),',
    '        })',
    '    print(json.dumps({"bad": bad, "entries": entries}))',
  ].join('\n');

  const stdout = execFileSync('python3', ['-c', pyScript], {
    input: Buffer.from(zipBytes),
    encoding: 'utf8',
  });
  return JSON.parse(stdout);
}

test('crc32 computes exact IEEE 802.3 checksums', () => {
  assert.equal(crc32(new Uint8Array(0)), 0x00000000);
  assert.equal(crc32(new TextEncoder().encode('123456789')), 0xcbf43926);

  const sample = makeFakePngBytes(0x42, 128);
  const subView = sample.subarray(4, 68);
  const pyCrc = Number(
    execFileSync(
      'python3',
      ['-c', 'import sys, zlib; print(zlib.crc32(sys.stdin.buffer.read()) & 0xffffffff)'],
      { input: Buffer.from(subView), encoding: 'utf8' }
    ).trim()
  );
  assert.equal(crc32(subView), pyCrc);
  assert.equal(crc32(subView.slice().buffer), pyCrc);

  assert.throws(() => crc32('not-bytes'), TypeError);
});

test('buildZipArchive produces valid empty ZIP archive verified by Python zipfile', () => {
  const zipBytes = buildZipArchive([]);
  assert.ok(zipBytes instanceof Uint8Array);
  assert.equal(zipBytes.length, 22);

  const view = new DataView(zipBytes.buffer, zipBytes.byteOffset, zipBytes.byteLength);
  assert.equal(view.getUint32(0, true), 0x06054b50);
  assert.equal(view.getUint16(8, true), 0);
  assert.equal(view.getUint16(10, true), 0);
  assert.equal(view.getUint32(12, true), 0);
  assert.equal(view.getUint32(16, true), 0);

  const inspected = inspectZipWithPython(zipBytes);
  assert.equal(inspected.bad, null);
  assert.deepEqual(inspected.entries, []);
});

test('buildZipArchive writes valid STORE headers, UTF-8 flags, and single PNG payload', () => {
  const png = makeFakePngBytes(0x11, 256);
  const zipBytes = buildZipArchive([{ name: 'assetink_single.png', data: png }]);

  const view = new DataView(zipBytes.buffer, zipBytes.byteOffset, zipBytes.byteLength);
  // Local File Header signature & flags
  assert.equal(view.getUint32(0, true), 0x04034b50);
  assert.equal(view.getUint16(6, true), 0x0800);
  assert.equal(view.getUint16(8, true), 0);
  assert.equal(view.getUint32(14, true), crc32(png));
  assert.equal(view.getUint32(18, true), png.length);
  assert.equal(view.getUint32(22, true), png.length);

  const inspected = inspectZipWithPython(zipBytes);
  assert.equal(inspected.bad, null);
  assert.equal(inspected.entries.length, 1);
  const entry = inspected.entries[0];
  assert.equal(entry.filename, 'assetink_single.png');
  assert.equal(entry.compress_type, 0);
  assert.equal(entry.flag_bits & 0x0800, 0x0800);
  assert.equal(entry.CRC, crc32(png));
  assert.equal(entry.file_size, png.length);
  assert.equal(entry.compress_size, png.length);
  assert.deepEqual(new Uint8Array(Buffer.from(entry.data_b64, 'base64')), png);
});

test('buildZipArchive & buildUniqueExportFilenames handle Japanese, duplicate, and case-variant layers', () => {
  const layers = [
    { id: 'l1', name: '薬瓶', data: makeFakePngBytes(1, 100) },
    { id: 'l2', name: '棚', data: makeFakePngBytes(2, 120) },
    { id: 'l3', name: 'Layer 1', data: makeFakePngBytes(3, 140) },
    { id: 'l4', name: 'Layer 1', data: makeFakePngBytes(4, 160) },
    { id: 'l5', name: 'Layer 1', data: makeFakePngBytes(5, 180) },
    { id: 'l6', name: 'bottle', data: makeFakePngBytes(6, 200) },
    { id: 'l7', name: 'Bottle', data: makeFakePngBytes(7, 220) },
  ];

  const filenames = buildUniqueExportFilenames(layers);
  assert.deepEqual(filenames, [
    'assetink_薬瓶.png',
    'assetink_棚.png',
    'assetink_Layer-1.png',
    'assetink_Layer-1_2.png',
    'assetink_Layer-1_3.png',
    'assetink_bottle.png',
    'assetink_Bottle_2.png',
  ]);

  const entries = layers.map((layer, idx) => ({
    name: filenames[idx],
    data: layer.data,
    lastModified: new Date(2027, 0, 1, 12, 0, 0),
  }));

  const zipBytes = buildZipArchive(entries);
  const blob = buildZipBlob(entries);
  assert.equal(blob.type, 'application/zip');
  assert.equal(blob.size, zipBytes.length);

  const inspected = inspectZipWithPython(zipBytes);
  assert.equal(inspected.bad, null);
  assert.equal(inspected.entries.length, layers.length);

  for (let i = 0; i < layers.length; i += 1) {
    const item = inspected.entries[i];
    assert.equal(item.filename, filenames[i]);
    assert.equal(item.compress_type, 0);
    assert.equal(item.flag_bits & 0x0800, 0x0800);
    assert.equal(item.CRC, crc32(layers[i].data));
    assert.deepEqual(new Uint8Array(Buffer.from(item.data_b64, 'base64')), layers[i].data);
  }
});

test('buildUniqueExportFilenames sanitizes unsafe chars, handles fallbacks, and avoids suffix collisions', () => {
  assert.equal(DEFAULT_EXPORT_PREFIX, 'assetink');

  const filenames = buildUniqueExportFilenames([
    { id: 'id_a', name: '  my/bad:name*?.png  ' },
    { id: 'id_b', name: '///' },
    { id: 'id_c', name: '' },
    { name: '   ' },
    { name: 'Layer 1_2' },
    { name: 'Layer 1' },
    { name: 'Layer 1' },
  ]);

  assert.deepEqual(filenames, [
    'assetink_my-bad-name.png',
    'assetink_id_b.png',
    'assetink_id_c.png',
    'assetink_layer-4.png',
    'assetink_Layer-1_2.png',
    'assetink_Layer-1.png',
    'assetink_Layer-1_3.png',
  ]);

  const noPrefix = buildUniqueExportFilenames([{ name: 'Hero' }, { name: 'hero' }], {
    prefix: '',
    extension: '.PNG',
  });
  assert.deepEqual(noPrefix, ['Hero.PNG', 'hero_2.PNG']);
});

test('buildZipArchive validates inputs cleanly', () => {
  assert.throws(() => buildZipArchive(null), TypeError);
  assert.throws(() => buildZipArchive([{ name: '', data: new Uint8Array(1) }]), Error);
  assert.throws(() => buildZipArchive([{ name: 'a.png', data: 'bad' }]), TypeError);
});

test('triggerZipDownload handles headless fallback and Safari-safe delayed revoke', async () => {
  const blob = buildZipBlob([{ name: 'test.png', data: makeFakePngBytes(9, 16) }]);

  const noDom = triggerZipDownload(blob, 'pack.zip', { doc: null, urlApi: null });
  assert.equal(noDom.downloaded, false);
  assert.equal(noDom.filename, 'pack.zip');
  assert.equal(noDom.byteLength, blob.size);

  const appended = [];
  const removed = [];
  const clicked = [];
  const revoked = [];

  const anchor = {
    style: {},
    click() {
      clicked.push(this.download);
    },
    parentNode: {
      removeChild(node) {
        removed.push(node);
      },
    },
  };

  const mockDoc = {
    body: {
      appendChild(node) {
        appended.push(node);
      },
    },
    createElement(tag) {
      assert.equal(tag, 'a');
      return anchor;
    },
  };

  const mockUrl = {
    createObjectURL(b) {
      assert.equal(b, blob);
      return 'blob:mock-zip-1';
    },
    revokeObjectURL(url) {
      revoked.push(url);
    },
  };

  assert.equal(DEFAULT_REVOKE_DELAY_MS, 1500);
  const res = triggerZipDownload(blob, 'layers.zip', {
    doc: mockDoc,
    urlApi: mockUrl,
    revokeDelayMs: 25,
  });

  assert.equal(res.downloaded, true);
  assert.equal(res.filename, 'layers.zip');
  assert.equal(res.byteLength, blob.size);
  assert.equal(anchor.href, 'blob:mock-zip-1');
  assert.equal(anchor.download, 'layers.zip');
  assert.equal(anchor.rel, 'noopener');
  assert.equal(appended.length, 1);
  assert.equal(removed.length, 1);
  assert.deepEqual(clicked, ['layers.zip']);
  assert.deepEqual(revoked, []);

  await new Promise((resolve) => setTimeout(resolve, 60));
  assert.deepEqual(revoked, ['blob:mock-zip-1']);
});
