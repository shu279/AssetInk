/**
 * Issue #149 IP-Adapter Preload & Load-Count Health Telemetry Client Test Suite.
 *
 * Verifies:
 * 1. ConnectionManager parses new /health payloads with:
 *    - ip_adapter_load_count -> state.ipAdapterLoadCount
 *    - ip_adapter_preload_mode -> state.ipAdapterPreloadMode
 *    - ip_adapter_preload_state -> state.ipAdapterPreloadState
 *    - ip_adapter_preload_ms -> state.ipAdapterPreloadMs
 * 2. ConnectionManager parses legacy /health payloads (where IP-Adapter preload fields are omitted):
 *    - all fields cleanly default to null without throwing or errors.
 * 3. ConnectionManager handles disconnected / null health state safely (all default to null).
 * 4. normalizeIpAdapterHealthTelemetry helper directly handles edge cases:
 *    - null / undefined / empty object / malformed values.
 * 5. Telemetry update across connect() and refreshHealth() lifecycle.
 * 6. Zero Japanese characters across test and modified files.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  ConnectionManager,
  normalizeIpAdapterHealthTelemetry,
  normalizePromptEmbedCacheHealthTelemetry,
  normalizePreviewPresetHealthTelemetry,
  CONNECTION_STATES,
} from '../../web/src/editor/connectionManager.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');

test('normalizeIpAdapterHealthTelemetry handles missing, null, or malformed health payloads cleanly', () => {
  // Null or non-object payloads
  assert.deepEqual(normalizeIpAdapterHealthTelemetry(null), {
    ipAdapterLoadCount: null,
    ipAdapterPreloadMode: null,
    ipAdapterPreloadState: null,
    ipAdapterPreloadMs: null,
  });

  assert.deepEqual(normalizeIpAdapterHealthTelemetry(undefined), {
    ipAdapterLoadCount: null,
    ipAdapterPreloadMode: null,
    ipAdapterPreloadState: null,
    ipAdapterPreloadMs: null,
  });

  assert.deepEqual(normalizeIpAdapterHealthTelemetry('not-an-object'), {
    ipAdapterLoadCount: null,
    ipAdapterPreloadMode: null,
    ipAdapterPreloadState: null,
    ipAdapterPreloadMs: null,
  });

  // Legacy payload with all IP-Adapter fields omitted
  const legacyHealth = {
    api_version: 'v1',
    status: 'ready',
    server_kind: 'gpu',
    model_loaded: true,
    model_load_count: 1,
    lora_load_count: 0,
    gpu: { available: true, device_name: 'NVIDIA A100' },
  };

  assert.deepEqual(normalizeIpAdapterHealthTelemetry(legacyHealth), {
    ipAdapterLoadCount: null,
    ipAdapterPreloadMode: null,
    ipAdapterPreloadState: null,
    ipAdapterPreloadMs: null,
  });

  // Partially malformed payload
  const malformedHealth = {
    ip_adapter_load_count: 'invalid',
    ip_adapter_preload_mode: '   ',
    ip_adapter_preload_state: '',
    ip_adapter_preload_ms: NaN,
  };

  assert.deepEqual(normalizeIpAdapterHealthTelemetry(malformedHealth), {
    ipAdapterLoadCount: null,
    ipAdapterPreloadMode: null,
    ipAdapterPreloadState: null,
    ipAdapterPreloadMs: null,
  });
});

test('normalizeIpAdapterHealthTelemetry correctly normalizes valid IP-Adapter telemetry fields', () => {
  // Modern payload with preload mode 'background' in 'loading' state
  const bgLoadingHealth = {
    api_version: 'v1',
    status: 'ready',
    server_kind: 'gpu',
    model_loaded: true,
    ip_adapter_load_count: 0,
    ip_adapter_preload_mode: 'background',
    ip_adapter_preload_state: 'loading',
    ip_adapter_preload_ms: 0.0,
  };

  assert.deepEqual(normalizeIpAdapterHealthTelemetry(bgLoadingHealth), {
    ipAdapterLoadCount: 0,
    ipAdapterPreloadMode: 'background',
    ipAdapterPreloadState: 'loading',
    ipAdapterPreloadMs: 0.0,
  });

  // Modern payload with preload completed in 'sync' mode
  const syncReadyHealth = {
    api_version: 'v1',
    status: 'ready',
    server_kind: 'gpu',
    model_loaded: true,
    ip_adapter_load_count: 1,
    ip_adapter_preload_mode: 'sync',
    ip_adapter_preload_state: 'ready',
    ip_adapter_preload_ms: 543.21,
  };

  assert.deepEqual(normalizeIpAdapterHealthTelemetry(syncReadyHealth), {
    ipAdapterLoadCount: 1,
    ipAdapterPreloadMode: 'sync',
    ipAdapterPreloadState: 'ready',
    ipAdapterPreloadMs: 543.21,
  });

  // Modern payload with preload disabled in 'off' mode
  const offHealth = {
    api_version: 'v1',
    status: 'ready',
    server_kind: 'gpu',
    model_loaded: true,
    ip_adapter_load_count: 0,
    ip_adapter_preload_mode: 'off',
    ip_adapter_preload_state: 'disabled',
    ip_adapter_preload_ms: 0.0,
  };

  assert.deepEqual(normalizeIpAdapterHealthTelemetry(offHealth), {
    ipAdapterLoadCount: 0,
    ipAdapterPreloadMode: 'off',
    ipAdapterPreloadState: 'disabled',
    ipAdapterPreloadMs: 0.0,
  });
});

test('ConnectionManager.getState() exposes safe null defaults when disconnected or legacy server connected', async () => {
  const manager = new ConnectionManager({ storage: null });
  const initial = manager.getState();

  assert.equal(initial.connectionState, CONNECTION_STATES.DISCONNECTED);
  assert.equal(initial.ipAdapterLoadCount, null);
  assert.equal(initial.ipAdapterPreloadMode, null);
  assert.equal(initial.ipAdapterPreloadState, null);
  assert.equal(initial.ipAdapterPreloadMs, null);

  // Mock API client returning legacy health payload
  const legacyHealth = {
    api_version: 'v1',
    status: 'ready',
    server_kind: 'gpu',
    model_loaded: true,
    gpu: { available: true },
  };

  const mockApi = {
    async checkHealth() {
      return { ok: true, status: 'ready', data: legacyHealth };
    },
    async getCapabilities() {
      return { ok: true, data: { server_kind: 'gpu' } };
    },
  };

  const connectedManager = new ConnectionManager({ apiClient: mockApi, storage: null });
  const connectRes = await connectedManager.connect();
  assert.equal(connectRes.ok, true);

  const state = connectedManager.getState();
  assert.equal(state.connectionState, CONNECTION_STATES.CONNECTED);
  assert.equal(state.ipAdapterLoadCount, null);
  assert.equal(state.ipAdapterPreloadMode, null);
  assert.equal(state.ipAdapterPreloadState, null);
  assert.equal(state.ipAdapterPreloadMs, null);
});

test('ConnectionManager.getState() exposes IP-Adapter preload & load-count telemetry on connect and refreshHealth', async () => {
  let healthPayload = {
    api_version: 'v1',
    status: 'ready',
    server_kind: 'gpu',
    model_loaded: true,
    ip_adapter_load_count: 0,
    ip_adapter_preload_mode: 'background',
    ip_adapter_preload_state: 'loading',
    ip_adapter_preload_ms: 0.0,
    preview_preset: 'nonlcm_karras_fast',
    texture_prior_enabled: true,
    prompt_embed_cache: {
      enabled: true,
      hits: 12,
      misses: 4,
      entries: 8,
      maxsize: 64,
    },
  };

  const mockApi = {
    async checkHealth() {
      return { ok: true, status: 'ready', data: { ...healthPayload } };
    },
    async getCapabilities() {
      return { ok: true, data: { server_kind: 'gpu' } };
    },
  };

  const manager = new ConnectionManager({ apiClient: mockApi, storage: null });

  // Initial connect: loading state
  const connRes = await manager.connect();
  assert.equal(connRes.ok, true);

  let state = manager.getState();
  assert.equal(state.connectionState, CONNECTION_STATES.CONNECTED);
  assert.equal(state.ipAdapterLoadCount, 0);
  assert.equal(state.ipAdapterPreloadMode, 'background');
  assert.equal(state.ipAdapterPreloadState, 'loading');
  assert.equal(state.ipAdapterPreloadMs, 0.0);
  assert.equal(state.previewPreset, 'nonlcm_karras_fast');
  assert.equal(state.texturePriorEnabled, true);
  assert.deepEqual(state.promptEmbedCache, {
    enabled: true,
    hits: 12,
    misses: 4,
    entries: 8,
    maxsize: 64,
  });
  assert.equal(state.promptEmbedCacheHits, 12);
  assert.equal(state.promptEmbedCacheMisses, 4);
  assert.equal(state.promptEmbedCacheEntries, 8);
  assert.equal(state.promptEmbedCacheMaxsize, 64);

  // Server completes background preload: refreshHealth updates state
  healthPayload = {
    ...healthPayload,
    ip_adapter_load_count: 1,
    ip_adapter_preload_state: 'ready',
    ip_adapter_preload_ms: 612.85,
    prompt_embed_cache: {
      enabled: true,
      hits: 14,
      misses: 4,
      entries: 8,
      maxsize: 64,
    },
  };

  const refreshRes = await manager.refreshHealth();
  assert.equal(refreshRes.ok, true);

  state = manager.getState();
  assert.equal(state.ipAdapterLoadCount, 1);
  assert.equal(state.ipAdapterPreloadMode, 'background');
  assert.equal(state.ipAdapterPreloadState, 'ready');
  assert.equal(state.ipAdapterPreloadMs, 612.85);
  assert.equal(state.promptEmbedCacheHits, 14);

  // Disconnect cleanly resets health and returns telemetry fields to null
  manager.disconnect();
  state = manager.getState();
  assert.equal(state.connectionState, CONNECTION_STATES.DISCONNECTED);
  assert.equal(state.health, null);
  assert.equal(state.ipAdapterLoadCount, null);
  assert.equal(state.ipAdapterPreloadMode, null);
  assert.equal(state.ipAdapterPreloadState, null);
  assert.equal(state.ipAdapterPreloadMs, null);
  assert.equal(state.previewPreset, null);
  assert.equal(state.texturePriorEnabled, null);
  assert.equal(state.promptEmbedCache, null);
  assert.equal(state.promptEmbedCacheHits, null);
  assert.equal(state.promptEmbedCacheMisses, null);
  assert.equal(state.promptEmbedCacheEntries, null);
  assert.equal(state.promptEmbedCacheMaxsize, null);
});

test('normalizePromptEmbedCacheHealthTelemetry and normalizePreviewPresetHealthTelemetry safely handle edge cases', () => {
  assert.deepEqual(normalizePromptEmbedCacheHealthTelemetry(null), {
    promptEmbedCache: null,
    promptEmbedCacheHits: null,
    promptEmbedCacheMisses: null,
    promptEmbedCacheEntries: null,
    promptEmbedCacheMaxsize: null,
  });

  assert.deepEqual(normalizePromptEmbedCacheHealthTelemetry({ prompt_embed_cache: 'invalid' }), {
    promptEmbedCache: null,
    promptEmbedCacheHits: null,
    promptEmbedCacheMisses: null,
    promptEmbedCacheEntries: null,
    promptEmbedCacheMaxsize: null,
  });

  const parsed = normalizePromptEmbedCacheHealthTelemetry({
    prompt_embed_cache: {
      hits: 5.8,
      misses: -2,
      entries: 10,
      maxsize: 32,
      fallbacks: 1,
    },
  });

  assert.equal(parsed.promptEmbedCacheHits, 5);
  assert.equal(parsed.promptEmbedCacheMisses, 0);
  assert.equal(parsed.promptEmbedCacheEntries, 10);
  assert.equal(parsed.promptEmbedCacheMaxsize, 32);
  assert.deepEqual(parsed.promptEmbedCache, {
    enabled: true,
    hits: 5,
    misses: 0,
    entries: 10,
    maxsize: 32,
    fallbacks: 1,
  });

  assert.deepEqual(normalizePreviewPresetHealthTelemetry(null), {
    previewPreset: null,
    texturePriorEnabled: null,
  });

  assert.deepEqual(normalizePreviewPresetHealthTelemetry({ preview_preset: ' lcm_default ', texture_prior_enabled: false }), {
    previewPreset: 'lcm_default',
    texturePriorEnabled: false,
  });
});

test('web/src/editor/connectionManager.js and test file contain 100% English source and zero Japanese characters', () => {
  const filesToCheck = [
    path.join(REPO_ROOT, 'web', 'src', 'editor', 'connectionManager.js'),
    __filename,
  ];

  const jpRegex = /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f]/;

  for (const filePath of filesToCheck) {
    const text = fs.readFileSync(filePath, 'utf-8');
    const hasJp = jpRegex.test(text);
    assert.equal(
      hasJp,
      false,
      `File ${path.basename(filePath)} must contain zero Japanese characters!`
    );
  }
});
