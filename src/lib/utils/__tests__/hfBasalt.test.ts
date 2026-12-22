// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { fetchHuggingFaceConfig } from '../hfConfigParser';
import type { HfFileChoice } from '../hfGguf';
import { computeInferenceWeightBuckets, resolveModel } from '../llmVramEngine';

const repo = 'jesdga/Qwen4-35B-A3B-Basalt';
const sha = 'e986e975935d96b01f491dd9f9bf4ca9dce112d5';
const hub = 'https://huggingface.co';
const api = `${hub}/api/models/${repo}`;
const pinned = `${hub}/${repo}/resolve/${sha}/`;
const nvfp4 = {
  rfilename: 'Qwen4-35B-A3B-NVFP4.basalt',
  size: 34_384_266_513,
  lfs: {
    size: 34_384_266_513,
    sha256: '09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0',
  },
};
const mxfp8 = {
  rfilename: 'Qwen4-35B-A3B-MXFP8.basalt',
  size: 61_871_688_510,
  lfs: {
    size: 61_871_688_510,
    sha256: '70435cdeaa6df633b8244d4b0ae115926338e8c713f7007f22d8def74e6b73c6',
  },
};
const metadata = {
  id: repo,
  sha,
  library_name: 'basalt',
  cardData: { base_model: 'Qwen/Qwen4-35B-A3B' },
  siblings: [mxfp8, nvfp4],
};

function mockHub(t: TestContext, patch: object = {}) {
  const requests: string[] = [];
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    requests.push(url);
    return Response.json({ ...metadata, ...patch });
  });
  t.after(() => {
    for (const url of requests) {
      assert.ok(url.startsWith(hub + '/api/models/') && url.endsWith('?blobs=true'), url);
    }
  });
  return requests;
}

test('Basalt repo offers exact files pinned to the verified Hub commit, without config or weight reads', async (t) => {
  const requests = mockHub(t);
  const choices = [nvfp4, mxfp8].map(({ rfilename, size }) => ({
    url: pinned + rfilename,
    filename: rfilename,
    fileSize: size,
  }));
  await assert.rejects(
    fetchHuggingFaceConfig(`${hub}/${repo}`),
    (err: Error & { choices: HfFileChoice[] }) => {
      assert.deepEqual(err.choices, choices);
      return true;
    },
  );
  const result = await fetchHuggingFaceConfig(choices[0].url);
  assert.equal(result.spec.basalt?.quantId, 'nvfp4');
  assert.deepEqual(requests, [api + '?blobs=true', api + '/revision/' + sha + '?blobs=true']);
});

for (const [file, quantId, text, layers, table, routed, mtp] of [
  [nvfp4, 'nvfp4', 32_581_881_856, 20_007_482_880, 11_520_258_048, 18_119_557_120, 283_491_104],
  [mxfp8, 'mxfp8', 58_010_872_320, 35_195_998_720, 21_760_487_424, 33_218_887_680, 284_165_408],
] as const) {
  test(
    'Basalt ' + quantId + ' preserves native text inventory and separates the two drafters',
    async (t) => {
      const requests = mockHub(t);
      const progress: string[] = [];
      const parsed = await fetchHuggingFaceConfig(
        `${hub}/${repo}/blob/main/${file.rfilename}?download=true`,
        {
          onProgress: ({ stage }) => progress.push(stage),
        },
      );
      assert.deepEqual(requests, [api + '?blobs=true']);
      assert.deepEqual(progress, ['repository', 'configuration', 'metadata', 'analysis']);
      assert.equal(parsed.spec.localOnly, true);
      assert.equal(parsed.detectedLabQuantId, 'native');
      assert.equal(parsed.maxContext, 1_048_576);
      const model = resolveModel('custom', parsed.spec);
      assert.equal(model.sourceKind, 'basalt');
      assert.equal(model.hfRepoId, repo);
      assert.equal(model.hfRevision, sha);
      assert.equal(model.nativeQuantId, 'native');
      assert.equal(model.nativeQuantLabel, quantId.toUpperCase());
      assert.ok(model.shortName.endsWith(quantId.toUpperCase()));
      assert.equal(model.basalt?.quantId, quantId);
      assert.equal(model.basalt.filename, file.rfilename);
      assert.equal(model.basalt.fileSize, file.size);
      assert.equal(model.basalt.sha256, file.lfs.sha256);
      assert.equal(model.basalt.mtpBytes, mtp);
      assert.equal(model.basalt.dflashBytes, 549_472_768);
      assert.equal(model.mtpHeads, 1);
      assert.equal(model.supportsDflash, true);
      assert.equal(model.defaultContext, 8192);
      const w = computeInferenceWeightBuckets(model, 'native');
      const bytes = (gib: number) => Math.round(gib * 2 ** 30);
      assert.equal(bytes(w.totalWeightsGB), text);
      assert.equal(bytes(w.transformerLayersGB), layers);
      assert.equal(bytes(w.routedExpertsGB), routed);
      assert.equal(bytes(w.sparseTableGB), table);
      assert.equal(bytes(w.nonLayerGB), text - layers - table);
      assert.equal(bytes(w.nonExpertWeightsGB), text - routed - table);
      assert.ok(text + model.basalt.mtpBytes + model.basalt.dflashBytes < file.size);
    },
  );
}

test('an explicit Basalt file must match its own filename, size and LFS hash, even when another valid pack exists', async (t) => {
  for (const files of [
    [],
    [nvfp4, nvfp4],
    [{ ...nvfp4, size: nvfp4.size + 1 }],
    [{ ...nvfp4, lfs: { ...nvfp4.lfs, size: nvfp4.size - 1 } }],
    [{ ...nvfp4, lfs: { ...nvfp4.lfs, sha256: '0'.repeat(64) } }],
    [{ ...nvfp4, lfs: undefined }],
  ]) {
    mockHub(t, { siblings: [...files, mxfp8] });
    await assert.rejects(fetchHuggingFaceConfig(pinned + nvfp4.rfilename), /could not match/i);
  }
});

test('Basalt profiles cannot be selected by a similar repo name or a stale revision', async (t) => {
  mockHub(t);
  await assert.rejects(
    fetchHuggingFaceConfig(pinned.replace('jesdga/', 'other/') + nvfp4.rfilename),
    /unsupported/i,
  );
  await assert.rejects(
    fetchHuggingFaceConfig(pinned.replace(sha, 'a'.repeat(40)) + nvfp4.rfilename),
    /revision differs/i,
  );
  mockHub(t, { cardData: { base_model: 'other/model' } });
  await assert.rejects(fetchHuggingFaceConfig(repo), /unsupported/i);
});
