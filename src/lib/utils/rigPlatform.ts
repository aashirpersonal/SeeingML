// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
import { getGpuPreset, type GpuPreset } from './llmVramEngine';
import type { RigSpec } from './rigPhysicsEngine';

// Only pair operating systems and device families modelled in the Lab.
// A supported runtime by itself says nothing about this combination.
export function platformDeviceIssue(os: RigSpec['osEnv'], gpu: GpuPreset): string | null {
  if (gpu.isCpuOnly) return null;
  if (os === 'macos_metal' && !gpu.isAppleSilicon) {
    return 'The Lab models macOS on Apple silicon. Choose a Mac or change the operating system.';
  }
  if (gpu.isAppleSilicon && os !== 'macos_metal') {
    return 'This Mac uses Metal. Choose macOS to simulate it.';
  }
  if (gpu.id === 'dgx-spark-128' && os === 'windows_wddm') {
    return 'Choose Linux for the DGX Spark simulation.';
  }
  return null;
}

export function rigPlatformIssue(rig: RigSpec): string | null {
  for (const slot of rig.gpus) {
    const issue = platformDeviceIssue(rig.osEnv, getGpuPreset(slot.gpuId));
    if (issue) return issue;
  }
  return null;
}
