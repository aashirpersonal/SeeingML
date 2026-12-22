// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { useEffect, useRef, useState, type ReactNode } from 'react';
import {
  CLUSTER_INTERCONNECTS,
  CPU_FAMILIES,
  GPU_PRESETS,
  LAB_STORAGE_TIERS,
  PCIE_HOST_LINKS,
  RAM_GENERATIONS,
  getCpuFamily,
  getGpuPreset,
  getRamGenSpec,
  matchCpuFamilyFromQuery,
  type ClusterInterconnectId,
  type GpuPreset,
  type HostLinkId,
  type RamGenId,
} from '@lib/utils/llmVramEngine';
import type { RigSpec } from '@lib/utils/rigPhysicsEngine';
import { MAX_GPU_SLOTS } from '@lib/utils/rigLabQuery';
import { ToolIcon } from '../ToolControls';
import { PartArt } from './PartArt';
import {
  capacityGB,
  cleanShortChip,
  configureUnifiedRig,
  findGpuChoices,
  gpuChoice,
  matchesSearchQuery,
  reassignSlots,
  vramGB,
  type GpuChoice,
} from './rigSetupHardware';
import {
  availableLink,
  hostGen,
  installCard,
  installCpu,
  installUnified,
  nodeCounts,
  pcFromUnified,
} from './partsActions';
import type { SlotKind as Part } from './deskState';
import './PartsPicker.css';

export interface PartsPickerProps {
  part: Part;
  index: number;
  rig: RigSpec;
  chipLabel: string | null;
  installed: boolean;
  cpuInstalled?: boolean;
  ramInstalled?: boolean;
  chooseCompute?: boolean;
  computeInstalled?: boolean;
  onInstall: (rig: RigSpec, chipLabel?: string | null) => void;
  onRemove: () => void;
}

type EditorProps = Pick<PartsPickerProps, 'rig' | 'onInstall'>;

interface Choice {
  key: string;
  name: string;
  detail: string;
  value?: string;
  change?: string;
  current?: boolean;
  install: () => void;
}

function PickerRow({ kind, item }: { kind: Part; item: Choice }) {
  return (
    <button
      type="button"
      className="pp-item"
      onClick={item.install}
      aria-current={item.current || undefined}
    >
      <span className="pp-art">
        <PartArt kind={kind} installed />
      </span>
      <span className="pp-info">
        <strong>{item.name}</strong>
        <span>{item.detail}</span>
      </span>
      {item.value && (
        <span className="pp-number">
          {item.value}
          {item.change && (
            <small aria-label={item.change + ' compared with current capacity'}>
              {item.change}
            </small>
          )}
        </span>
      )}
      {item.current && (
        <span className="pp-check">
          <ToolIcon name="check" />
        </span>
      )}
    </button>
  );
}

function Results({ kind, items, reset }: { kind: Part; items: Choice[]; reset?: () => void }) {
  const [limit, setLimit] = useState(16);
  return (
    <>
      {items.length === 0 && (
        <div className="pp-empty" role="status">
          No matches for this search.
          {reset && (
            <button type="button" onClick={reset}>
              Clear filters
            </button>
          )}
        </div>
      )}
      <div className="pp-list">
        {items.slice(0, limit).map((item) => (
          <PickerRow key={item.key} kind={kind} item={item} />
        ))}
      </div>
      {items.length > limit && (
        <button type="button" className="pp-more" onClick={() => setLimit(limit + 16)}>
          Show more <span>({items.length - limit} remaining)</span>
        </button>
      )}
    </>
  );
}

function Search({
  query,
  onQuery,
  label,
  placeholder,
  onEnter,
}: {
  query: string;
  onQuery: (q: string) => void;
  label: string;
  placeholder: string;
  onEnter?: () => void;
}) {
  const field = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (window.matchMedia('(pointer: fine)').matches) field.current?.focus({ preventScroll: true });
  }, []);
  return (
    <label className="pp-search">
      <svg
        width="16"
        height="16"
        viewBox="0 0 20 20"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        aria-hidden="true"
      >
        <circle cx="8.5" cy="8.5" r="6" />
        <path d="m13 13 5 5" strokeLinecap="round" />
      </svg>
      <input
        ref={field}
        type="search"
        value={query}
        onChange={(e) => {
          const picker = e.currentTarget.closest('.pp-root');
          if (picker && picker.scrollTop > 0) {
            const before = e.currentTarget.closest('.pp-filters')?.previousElementSibling;
            if (before)
              picker.scrollTop += Math.min(
                0,
                before.getBoundingClientRect().bottom - picker.getBoundingClientRect().top,
              );
            else picker.scrollTop = 0;
          }
          onQuery(e.target.value);
        }}
        autoComplete="off"
        spellCheck={false}
        aria-label={label}
        placeholder={placeholder}
        onKeyDown={(e) => {
          if (e.nativeEvent.isComposing) return;
          if (e.key === 'Enter' && query.trim() && onEnter) {
            e.preventDefault();
            onEnter();
          }
          if (e.key === 'Escape' && query) {
            e.stopPropagation();
            e.preventDefault();
            onQuery('');
          }
        }}
      />
    </label>
  );
}

function Settings({
  children,
  onSave,
  valid = true,
  title = 'Advanced settings',
}: {
  children: ReactNode;
  onSave: () => void;
  valid?: boolean;
  title?: string;
}) {
  return (
    <details className="pp-settings">
      <summary>
        <ToolIcon name="settings" />
        {title}
        <ToolIcon name="down" />
      </summary>
      <div>
        {children}
        <button type="button" className="pp-apply" onClick={onSave} disabled={!valid}>
          Apply settings
        </button>
      </div>
    </details>
  );
}

function GraphicsSettings({ rig, index, onInstall }: EditorProps & { index: number }) {
  const slot = rig.gpus[index];
  const card = getGpuPreset(slot.gpuId);
  const [capacity, setCapacity] = useState(String(slot.customVramGB ?? card.vramGB));
  const [link, setLink] = useState(slot.linkType);
  const currentDisplay =
    slot.isDisplayPrimary ?? (index === 0 && !rig.gpus.some((s) => s.isDisplayPrimary));
  const [display, setDisplay] = useState(currentDisplay);
  const [bandwidth, setBandwidth] = useState(String(slot.customBandwidthGBs ?? ''));
  const gb = vramGB(capacity);
  const bw = Number(bandwidth);
  const bwValid = !bandwidth || (bw >= 1 && bw <= 100000);
  const changedCapacity = gb !== card.vramGB;
  const apply = () => {
    const gpus = rig.gpus.map((s, i) =>
      i === index
        ? {
            ...s,
            customVramGB: changedCapacity ? gb : undefined,
            customBandwidthGBs: bandwidth ? bw : undefined,
            linkType: link,
            isDisplayPrimary: display === currentDisplay ? slot.isDisplayPrimary : display,
          }
        : display && !currentDisplay
          ? { ...s, isDisplayPrimary: false }
          : s,
    );
    onInstall({ ...rig, gpus });
  };
  return (
    <Settings title="VRAM, link and display" valid={!!gb && bwValid} onSave={apply}>
      <label className="pp-field">
        VRAM (GB)
        <input
          type="number"
          min="1"
          max="4096"
          step="any"
          inputMode="decimal"
          value={capacity}
          onChange={(e) => setCapacity(e.target.value)}
          aria-invalid={!gb}
        />
      </label>
      {!gb && <p className="pp-error">Enter 1 to 4,096 GB.</p>}
      <label className="pp-field">
        Bandwidth (GB/s)
        <input
          type="number"
          min="1"
          max="100000"
          step="any"
          inputMode="decimal"
          value={bandwidth}
          onChange={(e) => setBandwidth(e.target.value)}
          aria-invalid={!bwValid}
          placeholder={changedCapacity ? 'Unknown' : String(card.bandwidthGBs)}
        />
      </label>
      {!bwValid && <p className="pp-error">Enter 1 to 100,000 GB/s or leave blank.</p>}
      {changedCapacity && !bandwidth && (
        <p className="pp-note">Custom VRAM without bandwidth gives memory estimates only.</p>
      )}
      <label className="pp-field">
        Connection
        <select
          value={link ?? ''}
          onChange={(e) => setLink((e.target.value as HostLinkId) || undefined)}
        >
          <option value="">Automatic</option>
          {PCIE_HOST_LINKS.filter((l) => l.id === slot.linkType || availableLink(rig, card, l)).map(
            (l) => (
              <option value={l.id} key={l.id}>
                {l.shortLabel}
              </option>
            ),
          )}
        </select>
      </label>
      <label className="pp-field">
        Drives the display
        <input type="checkbox" checked={display} onChange={(e) => setDisplay(e.target.checked)} />
      </label>
    </Settings>
  );
}

function GraphicsPicker({ rig, index, onInstall }: PartsPickerProps) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<GpuChoice['kind'] | 'All'>('All');
  const [brand, setBrand] = useState('');
  const slot = rig.gpus[index];
  const current = slot && !getGpuPreset(slot.gpuId).isCpuOnly ? slot : undefined;
  const capacity = current && (current.customVramGB ?? getGpuPreset(current.gpuId).vramGB);
  const choices = findGpuChoices(query, 'All').filter(
    (c) => (!brand || c.preset.vendor === brand) && (filter === 'All' || c.kind === filter),
  );
  const items: Choice[] = choices.map((choice) => {
    const { preset, label, vramGB: gb, kind } = choice;
    const info =
      gb === preset.vramGB ? preset.bandwidthGBs.toLocaleString('en-US') + ' GB/s' : 'Memory only';
    return {
      key: preset.id + '-' + gb,
      name: label,
      detail: kind + ' · ' + info,
      value: gb + ' GB',
      change:
        capacity && gb !== capacity
          ? (gb > capacity ? '+' : '') + Number((gb - capacity).toFixed(3)) + ' GB'
          : undefined,
      current: current?.gpuId === preset.id && (current.customVramGB ?? preset.vramGB) === gb,
      install: () => onInstall(installCard(rig, choice, index)),
    };
  });
  const full = !current && index >= MAX_GPU_SLOTS;
  if (full)
    return (
      <p className="pp-note">
        All {MAX_GPU_SLOTS} slots are in use. Select a GPU on the grid to replace it.
      </p>
    );
  return (
    <>
      {current && <GraphicsSettings rig={rig} index={index} onInstall={onInstall} />}
      <div className="pp-filters">
        <Search
          query={query}
          onQuery={setQuery}
          label="Search GPUs"
          placeholder="Search GPUs or VRAM"
          onEnter={items.length === 1 ? items[0].install : undefined}
        />
        <div className="pp-inline">
          <select
            aria-label="GPU type"
            value={filter}
            onChange={(e) => setFilter(e.target.value as typeof filter)}
          >
            <option value="All">All types</option>
            <option>Desktop</option>
            <option>Laptop</option>
            <option>Workstation</option>
            <option>Server</option>
          </select>
          <select aria-label="GPU vendor" value={brand} onChange={(e) => setBrand(e.target.value)}>
            <option value="">All brands</option>
            <option value="nvidia">NVIDIA</option>
            <option value="amd">AMD</option>
            <option value="intel">Intel</option>
          </select>
        </div>
      </div>
      <Results
        key={query + brand + filter}
        items={items}
        kind="gpu"
        reset={() => {
          setBrand('');
          setQuery('');
          setFilter('All');
        }}
      />
    </>
  );
}

function CpuSettings({ rig, onInstall }: EditorProps) {
  const cpu = getCpuFamily(rig.cpuFamilyId);
  const [gen, setGen] = useState(hostGen(rig));
  const [sockets, setSockets] = useState(rig.cpuOverrides?.sockets ?? cpu.defaultSockets);
  return (
    <Settings
      title={cpu.maxSockets > 1 ? 'PCIe and CPU sockets' : 'PCIe connection'}
      onSave={() => {
        onInstall({
          ...rig,
          cpuOverrides: { ...rig.cpuOverrides, hostPcieGen: gen, sockets },
          gpus: reassignSlots(rig.gpus, hostGen(rig), gen),
        });
      }}
    >
      <label className="pp-field">
        PCIe generation
        <select value={gen} onChange={(e) => setGen(Number(e.target.value) as 3 | 4 | 5)}>
          {[3, 4, 5].map((n) => (
            <option key={n} value={n}>
              PCIe {n}.0
            </option>
          ))}
        </select>
      </label>
      {cpu.maxSockets > 1 && (
        <label className="pp-field">
          CPU sockets
          <select value={sockets} onChange={(e) => setSockets(Number(e.target.value))}>
            {[1, 2, 4]
              .filter((n) => n <= cpu.maxSockets)
              .map((n) => (
                <option key={n}>{n}</option>
              ))}
          </select>
        </label>
      )}
    </Settings>
  );
}

function CpuPicker({
  rig,
  chipLabel,
  installed,
  cpuInstalled = installed,
  onInstall,
}: PartsPickerProps) {
  const [query, setQuery] = useState('');
  const q = query.trim();
  const match = q.length > 1 ? matchCpuFamilyFromQuery(q) : null;
  const families = CPU_FAMILIES.filter((family) =>
    matchesSearchQuery(
      q,
      [family.label, family.shortLabel, ...family.aliases, family.defaultRamGen].join(' '),
    ),
  );
  if (match) {
    const index = families.indexOf(match.family);
    if (index >= 0) families.splice(index, 1);
    families.unshift(match.family);
  }
  const items: Choice[] = families.map((family) => {
    const detected = family === match?.family ? match : undefined;
    const label = detected && /\d{3,}/.test(q) ? q : undefined;
    const result = installCpu(rig, cpuInstalled, chipLabel, family, detected, label);
    const gen = getRamGenSpec(result.rig.cpuOverrides?.ramGen ?? family.defaultRamGen);
    const detail = gen.shortLabel + ' · PCIe ' + hostGen(result.rig) + '.0';
    return {
      key: family.id,
      name: label ?? family.shortLabel,
      detail: label ? family.shortLabel + ' · ' + detail : detail,
      current: cpuInstalled && rig.cpuFamilyId === family.id && (!label || chipLabel === label),
      install: () => onInstall(result.rig, result.chipLabel),
    };
  });
  return (
    <>
      {cpuInstalled && <CpuSettings rig={rig} onInstall={onInstall} />}
      <div className="pp-filters">
        <Search
          query={query}
          onQuery={setQuery}
          label="Search processors"
          placeholder="Search CPU, e.g. Ryzen 7 5800H"
          onEnter={items.length === 1 ? items[0].install : undefined}
        />
      </div>
      <p className="pp-note">Estimates use the matching processor family.</p>
      <Results items={items} kind="cpu" reset={() => setQuery('')} />
    </>
  );
}

function UnifiedSettings({ rig, onInstall, chip }: EditorProps & { chip: GpuPreset }) {
  const [count, setCount] = useState(rig.gpus.length);
  const [link, setLink] = useState<ClusterInterconnectId | undefined>(rig.clusterInterconnect);
  return (
    <Settings
      title="Cluster settings"
      onSave={() => onInstall(configureUnifiedRig(rig, chip, chip, count, link), null)}
    >
      <label className="pp-field">
        Nodes
        <select value={count} onChange={(e) => setCount(Number(e.target.value))}>
          {nodeCounts(chip).map((n) => (
            <option key={n} value={n}>
              {n} × {chip.vramGB} GB
            </option>
          ))}
        </select>
      </label>
      {count > 1 && (
        <label className="pp-field">
          Connection
          <select
            value={link ?? 'auto'}
            onChange={(e) => setLink(e.target.value as ClusterInterconnectId)}
          >
            <option value="auto">Automatic</option>
            {CLUSTER_INTERCONNECTS.filter((l) => l.id !== 'nvlink').map((l) => (
              <option key={l.id} value={l.id}>
                {l.shortLabel}
              </option>
            ))}
          </select>
        </label>
      )}
    </Settings>
  );
}

function UnifiedPicker({
  mac,
  rig,
  onInstall,
  chip,
}: EditorProps & { mac: boolean; chip: GpuPreset | null }) {
  const [query, setQuery] = useState('');
  const chips = GPU_PRESETS.filter(
    (g) =>
      g.isUnified &&
      Boolean(g.isAppleSilicon) === mac &&
      matchesSearchQuery(query, [g.name, g.shortName, g.id, g.vramGB + 'GB', g.vendor].join(' ')),
  );
  // Prefer current generations, then group memory variants of the same chip.
  const items: Choice[] = chips
    .sort((a, b) => {
      const x = cleanShortChip(a.shortName);
      const y = cleanShortChip(b.shortName);
      if (x === y) return a.vramGB - b.vramGB;
      return y.localeCompare(x, 'en', { numeric: true });
    })
    .map((g) => ({
      key: g.id,
      name: cleanShortChip(g.shortName),
      detail:
        g.bandwidthGBs +
        ' GB/s · ' +
        (mac ? 'macOS' : g.id === 'dgx-spark-128' ? 'Linux' : 'AI box'),
      value: g.vramGB + ' GB',
      current: chip?.id === g.id,
      install: () => onInstall(installUnified(rig, chip, g), null),
    }));
  return (
    <>
      {chip && mac === Boolean(chip.isAppleSilicon) && (
        <UnifiedSettings rig={rig} onInstall={onInstall} chip={chip} />
      )}
      <div className="pp-filters">
        <Search
          query={query}
          onQuery={setQuery}
          label={mac ? 'Search Macs' : 'Search AI boxes'}
          placeholder={mac ? 'Search M4, Mac mini, 64 GB…' : 'Search DGX Spark, Strix Halo…'}
          onEnter={items.length === 1 ? items[0].install : undefined}
        />
      </div>
      <p className="pp-note">Choose the chip and its unified memory capacity.</p>
      <Results key={query} items={items} kind="unified" reset={() => setQuery('')} />
    </>
  );
}

function RamPicker({ rig, onInstall, installed, cpuInstalled }: PartsPickerProps) {
  const cpu = getCpuFamily(rig.cpuFamilyId);
  const [input, setInput] = useState(installed ? String(rig.hostRamGB) : '');
  const [gen, setGen] = useState<RamGenId | ''>(rig.cpuOverrides?.ramGen ?? '');
  const [channels, setChannels] = useState<number | ''>(rig.cpuOverrides?.channels ?? '');
  const custom = capacityGB(input, 32768, 4);
  const apply = (gb: number) => {
    const changed =
      gen !== (rig.cpuOverrides?.ramGen ?? '') || channels !== (rig.cpuOverrides?.channels ?? '');
    const cpuOverrides = changed
      ? {
          ...rig.cpuOverrides,
          ramGen: gen || undefined,
          channels: channels || undefined,
          customRamBwGBs: undefined,
        }
      : rig.cpuOverrides;
    onInstall({ ...rig, hostRamGB: gb, cpuOverrides });
  };
  return (
    <>
      <div className="pp-inline pp-custom">
        <label>
          <input
            type="number"
            min="4"
            max="32768"
            inputMode="numeric"
            value={input}
            aria-label="Total RAM in GB"
            placeholder="Total RAM"
            aria-invalid={!!input && !custom}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && custom) {
                e.preventDefault();
                apply(custom);
              }
            }}
          />
          <span>GB</span>
        </label>
        <button
          type="button"
          className="pp-apply"
          disabled={!custom}
          onClick={() => custom && apply(custom)}
        >
          {installed ? 'Apply' : 'Install'}
        </button>
      </div>
      {input && !custom && <p className="pp-error">Enter a whole number from 4 to 32,768 GB.</p>}
      <div className="pp-sizes" role="group" aria-label="Install RAM">
        {[8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512].map((gb) => (
          <button
            key={gb}
            type="button"
            className="pp-size"
            aria-current={(installed && rig.hostRamGB === gb) || undefined}
            onClick={() => apply(gb)}
          >
            {gb} GB
          </button>
        ))}
      </div>
      <label className="pp-field">
        Memory type
        <select value={gen} onChange={(e) => setGen(e.target.value as RamGenId | '')}>
          <option value="">
            Auto{cpuInstalled && ' · ' + getRamGenSpec(cpu.defaultRamGen).shortLabel}
          </option>
          {RAM_GENERATIONS.map((r) => (
            <option key={r.id} value={r.id}>
              {r.shortLabel}
            </option>
          ))}
        </select>
      </label>
      <label className="pp-field">
        Channels
        <select
          value={channels}
          onChange={(e) => setChannels(e.target.value ? Number(e.target.value) : '')}
        >
          <option value="">Auto{cpuInstalled && ' · ' + cpu.defaultChannels}</option>
          {Array.from({ length: 16 }, (_, n) => (
            <option key={n} value={n + 1}>
              {n + 1}
            </option>
          ))}
        </select>
      </label>
      <p className="pp-note">
        Pick a capacity to install it, or enter the total across all memory sticks.
      </p>
    </>
  );
}

function StoragePicker({ rig, onInstall, installed }: PartsPickerProps) {
  const items = LAB_STORAGE_TIERS.map((s) => ({
    key: s.id,
    name: s.shortLabel,
    detail: 'Estimated spill reads',
    value: s.spillReadBwGBs + ' GB/s',
    current: installed && s.id === rig.storageTier,
    install: () => onInstall({ ...rig, storageTier: s.id }),
  }));
  return (
    <>
      <p className="pp-note">Storage affects speed when model data spills to disk.</p>
      <Results items={items} kind="storage" />
    </>
  );
}

const platforms = ['GPU', 'Mac', 'AI box', 'CPU only'] as const;
type Platform = (typeof platforms)[number];

function PlatformArt({ platform }: { platform: Platform }) {
  if (platform === 'Mac') {
    return (
      <svg width="42" height="29" viewBox="0 0 42 29" fill="none" aria-hidden="true">
        <path d="M3 12 8 5Q9 3 12 3H30Q33 3 34 5L39 12" fill="#a6a6b9" />
        <rect x="2.5" y="10.5" width="37" height="15" rx="3" fill="#4b4b60" stroke="#bebed1" />
        <path d="M7 18h4m3 0h4" stroke="#181822" strokeWidth="2" strokeLinecap="round" />
        <circle cx="31" cy="18" r="1.5" fill="#c9b8ff" />
        <path d="M9 26h24" stroke="#858599" strokeWidth="2" strokeLinecap="round" />
      </svg>
    );
  }
  const kind = platform === 'GPU' ? 'gpu' : platform === 'AI box' ? 'unified' : 'cpu';
  return <PartArt kind={kind} installed />;
}

function replacementWarning(
  current: Platform | null,
  next: Platform,
  cardCount: number,
  hasParts: boolean,
) {
  if (current === next || (!current && !hasParts)) return null;
  const unified = current === 'Mac' || current === 'AI box';
  if (next === 'Mac' || next === 'AI box') {
    return unified
      ? 'Choosing a device replaces your current unified system.'
      : 'The new device replaces your CPU, GPU and RAM. Your storage stays in place.';
  }
  if (unified) return 'This replaces your unified system. Choose a CPU and RAM next.';
  if (next === 'CPU only' && current === 'GPU') {
    return cardCount === 1 ? 'This removes your GPU.' : 'This removes all ' + cardCount + ' GPUs.';
  }
  return null;
}

// A platform change is explicit. Once a part is installed its editor only edits that part.
function ComputePicker({ unified, ...props }: PartsPickerProps & { unified: GpuPreset | null }) {
  const { rig, onInstall, computeInstalled, cpuInstalled, ramInstalled } = props;
  const cards = rig.gpus.filter((slot) => !getGpuPreset(slot.gpuId).isCpuOnly);
  const current: Platform | null = unified
    ? unified.isAppleSilicon
      ? 'Mac'
      : 'AI box'
    : cards.length
      ? 'GPU'
      : computeInstalled
        ? 'CPU only'
        : null;
  const [platform, setPlatform] = useState<Platform>(current ?? 'GPU');
  const pc = unified ? pcFromUnified(rig) : rig;
  const installPc = (next: RigSpec) => onInstall(next, unified ? null : undefined);
  const cpuOnly = () => installPc({ ...pc, gpus: [], clusterInterconnect: undefined });
  const warning = replacementWarning(
    current,
    platform,
    cards.length,
    !!(cpuInstalled || ramInstalled),
  );

  return (
    <>
      <div className="pp-platforms" role="group" aria-label="Computer type">
        {platforms.map((item) => {
          const direct = item === 'CPU only' && !current;
          return (
            <button
              key={item}
              type="button"
              aria-label={direct ? 'Use CPU only' : undefined}
              aria-pressed={platform === item}
              onClick={direct ? cpuOnly : () => setPlatform(item)}
            >
              <span className="pp-art">
                <PlatformArt platform={item} />
              </span>
              {item}
            </button>
          );
        })}
      </div>
      {warning && (
        <p className="pp-warning" role="status">
          {warning}
        </p>
      )}
      {platform === 'GPU' && current === 'GPU' && (
        <p className="pp-note">
          Choosing a card replaces GPU 1. Use + on the grid to add another GPU.
        </p>
      )}
      {platform === 'CPU only' ? (
        current === 'CPU only' ? (
          <p className="pp-note">This rig uses the CPU and system RAM.</p>
        ) : (
          <button className="pp-apply" type="button" onClick={cpuOnly}>
            Use CPU only
          </button>
        )
      ) : platform === 'GPU' ? (
        <GraphicsPicker {...props} rig={pc} index={0} onInstall={installPc} />
      ) : (
        <UnifiedPicker
          key={platform}
          rig={rig}
          chip={unified}
          mac={platform === 'Mac'}
          onInstall={onInstall}
        />
      )}
    </>
  );
}

function ComponentBrowser(props: PartsPickerProps) {
  const { part, index, rig, installed, chipLabel, onInstall, onRemove } = props;
  const gpu = rig.gpus[0] && getGpuPreset(rig.gpus[0].gpuId);
  const unified = gpu?.isUnified ? gpu : null;
  if (props.chooseCompute)
    return (
      <div className="pp-root">
        <ComputePicker {...props} unified={unified} />
      </div>
    );
  const slot = rig.gpus[index];
  const cpuOnly = part === 'gpu' && (!slot || getGpuPreset(slot.gpuId).isCpuOnly);
  let current: string | undefined;
  if (installed) {
    if (part === 'storage')
      current = LAB_STORAGE_TIERS.find((s) => s.id === rig.storageTier)?.shortLabel;
    else if (unified) current = unified.shortName;
    else if (part === 'cpu') current = chipLabel ?? getCpuFamily(rig.cpuFamilyId).shortLabel;
    else if (part === 'ram') current = rig.hostRamGB + ' GB RAM';
    else if (cpuOnly) current = 'CPU only';
    else if (slot) {
      const g = gpuChoice(getGpuPreset(slot.gpuId), slot.customVramGB);
      current = g.label + ' · ' + g.vramGB + ' GB';
    }
  }
  return (
    <div className="pp-root">
      {current && (
        <div className="pp-installed">
          <span className="pp-art">
            <PartArt kind={cpuOnly ? 'cpu' : part} installed />
          </span>
          <span className="pp-info">
            <span>Installed</span>
            <strong>{current}</strong>
          </span>
          <button type="button" className="pp-remove" onClick={onRemove}>
            Remove
          </button>
        </div>
      )}
      {part === 'storage' ? (
        <StoragePicker {...props} />
      ) : part === 'ram' ? (
        <RamPicker {...props} />
      ) : part === 'unified' ? (
        <UnifiedPicker
          rig={rig}
          chip={unified}
          mac={!!unified?.isAppleSilicon}
          onInstall={onInstall}
        />
      ) : part === 'cpu' ? (
        <CpuPicker {...props} />
      ) : (
        <GraphicsPicker {...props} />
      )}
    </div>
  );
}

export function PartsPicker(props: PartsPickerProps) {
  return <ComponentBrowser key={props.part + '-' + props.index} {...props} />;
}
