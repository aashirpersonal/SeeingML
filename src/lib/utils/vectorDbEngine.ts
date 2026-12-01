/**
 * Deterministic client-side Vector Database & ANN Engine.
 * Implements real, inspectable algorithms with zero faked traces:
 *  - Curated 120 / 240 semantic document corpus with 16D unit embeddings coupled to 3D floor positions
 *  - HNSW (Hierarchical Navigable Small World, Malkov & Yashunin 2018) builder & step-by-step search trace
 *  - Exact Brute-Force Flat Scan (ground truth for exact Recall@K)
 *  - IVF (Inverted File Index) K-Means Voronoi partitioner & nprobe search
 *  - Product Quantization (PQ) subspace K-Means encoder & Asymmetric Distance Computation (ADC)
 *  - Pareto Recall@K vs. Distance Checks sweep and 10M-vector scale estimator
 */

export interface ClusterMeta {
  readonly id: number;
  readonly key: string;
  readonly name: string;
  readonly shortName: string;
  readonly center: readonly [number, number];
  readonly darkColor: string;
  readonly lightColor: string;
}

export interface VectorDoc {
  readonly id: number;
  readonly title: string;
  readonly snippet: string;
  readonly clusterId: number;
  readonly x: number;
  readonly z: number;
  readonly vec: readonly number[];
  /** Synthetic metadata attributes for Lab 4 filtered HNSW demonstration */
  readonly year: number;
  readonly verified: boolean;
}

export interface PresetQuery {
  readonly id: string;
  readonly label: string;
  readonly text: string;
  readonly targetClusterId: number;
  readonly secondaryClusterId?: number;
  readonly x: number;
  readonly z: number;
  readonly vec: readonly number[];
  readonly note: string;
}

export interface HnswParams {
  readonly M: number;
  readonly efConstruction: number;
  readonly maxLayers?: number;
  readonly seed?: number;
}

export interface HnswIndex {
  readonly docs: readonly VectorDoc[];
  readonly params: Required<HnswParams>;
  readonly entryPointId: number;
  readonly topLayer: number;
  /** nodeLayer[id] = highest layer (0, 1, or 2) where node exists */
  readonly nodeLayers: readonly number[];
  /** neighbors[layer][nodeId] = array of connected neighbor IDs */
  readonly neighbors: readonly (readonly (readonly number[])[])[];
  /** Convenience lists of node IDs present on each layer */
  readonly layerNodes: readonly (readonly number[])[];
  readonly totalEdges: number;
  readonly avgDegreeL0: number;
}

export type TraceEventKind =
  | 'entry'
  | 'greedy-hop'
  | 'descend'
  | 'beam-expand'
  | 'complete';

export interface HnswTraceStep {
  readonly index: number;
  readonly kind: TraceEventKind;
  readonly layer: number;
  readonly fromNodeId: number | null;
  readonly nodeId: number;
  readonly evaluatedIds: readonly number[];
  readonly acceptedIds: readonly number[];
  readonly cumulativeDistChecks: number;
  readonly currentBestId: number;
  readonly currentBestSim: number;
  readonly summary: string;
}

export interface SearchMatch {
  readonly docId: number;
  readonly similarity: number;
  readonly distance: number;
  readonly isTrueTopK: boolean;
}

export interface HnswSearchResult {
  readonly steps: readonly HnswTraceStep[];
  readonly visitedByLayer: readonly (readonly number[])[];
  readonly pathEdges: readonly {
    readonly fromId: number;
    readonly toId: number;
    readonly fromLayer: number;
    readonly toLayer: number;
    readonly kind: 'hop' | 'descend' | 'beam';
    readonly stepIndex: number;
  }[];
  readonly matches: readonly SearchMatch[];
  readonly distanceChecks: number;
  readonly recallAtK: number;
  readonly hopCount: number;
  readonly trueTopKIds: readonly number[];
}

export interface FlatSearchResult {
  readonly matches: readonly SearchMatch[];
  readonly distanceChecks: number;
  readonly recallAtK: number;
  readonly scanOrder: readonly number[];
}

export interface IvfIndex {
  readonly nlist: number;
  readonly centroids: readonly {
    readonly id: number;
    readonly x: number;
    readonly z: number;
    readonly vec: readonly number[];
    readonly docIds: readonly number[];
  }[];
  readonly docToCentroid: readonly number[];
}

export interface IvfSearchResult {
  readonly probedCentroidIds: readonly number[];
  readonly prunedCentroidIds: readonly number[];
  readonly scannedDocIds: readonly number[];
  readonly matches: readonly SearchMatch[];
  readonly centroidChecks: number;
  readonly docChecks: number;
  readonly distanceChecks: number;
  readonly recallAtK: number;
  readonly boundaryMissIds: readonly number[];
}

export interface PqModel {
  readonly dim: number;
  readonly subspaces: number;
  readonly subDim: number;
  readonly kStar: number;
  /** codebooks[m][centroidIdx] = Float vector of length subDim */
  readonly codebooks: readonly (readonly (readonly number[])[])[];
  /** codes[docId][m] = centroid index in [0, kStar - 1] */
  readonly codes: readonly (readonly number[])[];
  readonly avgReconstructionError: number;
}

export interface PqQueryEvaluation {
  readonly querySubvectors: readonly (readonly number[])[];
  /** lookupTable[m][c] = squared L2 distance from query subvector m to centroid c */
  readonly lookupTable: readonly (readonly number[])[];
  readonly pqMatches: readonly SearchMatch[];
  readonly rerankedMatches: readonly SearchMatch[];
  readonly recallPq: number;
  readonly recallReranked: number;
  readonly sampleDocId: number;
  readonly sampleCodes: readonly number[];
  readonly sampleExactDist: number;
  readonly sampleAdcDist: number;
}

export interface ParetoPoint {
  readonly method: 'hnsw' | 'ivf' | 'flat';
  readonly paramLabel: string;
  readonly paramValue: number;
  readonly avgDistChecks: number;
  readonly avgRecall: number;
  readonly speedup: number;
}

// ─── Seeded Deterministic PRNG (Mulberry32) ──────────────────────────────────

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// ─── Vector Math Helpers ─────────────────────────────────────────────────────

export function normalize(v: number[]): number[] {
  let sumSq = 0;
  for (let i = 0; i < v.length; i++) sumSq += v[i] * v[i];
  const norm = Math.sqrt(sumSq) || 1;
  const out = new Array<number>(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / norm;
  return out;
}

export function dot(a: readonly number[], b: readonly number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** Cosine similarity for unit-normalized vectors, clamped to [-1, 1] */
export function cosineSimilarity(a: readonly number[], b: readonly number[]): number {
  const s = dot(a, b);
  return s > 1 ? 1 : s < -1 ? -1 : s;
}

/** Cosine distance in [0, 2] */
export function cosineDistance(a: readonly number[], b: readonly number[]): number {
  return 1 - cosineSimilarity(a, b);
}

export function l2Squared(a: readonly number[], b: readonly number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

// ─── Semantic Clusters & Real-World Knowledge Corpus ─────────────────────────

export const CLUSTERS: readonly ClusterMeta[] = [
  {
    id: 0,
    key: 'space',
    name: 'Space & Astrophysics',
    shortName: 'Space',
    center: [-4.4, -2.9],
    darkColor: '#8d80e8',
    lightColor: '#4f43a8',
  },
  {
    id: 1,
    key: 'ai',
    name: 'AI & Computing',
    shortName: 'AI & Compute',
    center: [-4.5, 2.3],
    darkColor: '#d96ca8',
    lightColor: '#a8306e',
  },
  {
    id: 2,
    key: 'climate',
    name: 'Climate & Oceans',
    shortName: 'Oceans',
    center: [0.1, 4.3],
    darkColor: '#4ec0d1',
    lightColor: '#0e8fa0',
  },
  {
    id: 3,
    key: 'medicine',
    name: 'Medicine & Biology',
    shortName: 'Medicine',
    center: [4.6, 2.0],
    darkColor: '#52c28e',
    lightColor: '#1a8a5e',
  },
  {
    id: 4,
    key: 'culinary',
    name: 'Culinary & Coffee',
    shortName: 'Culinary',
    center: [4.3, -3.0],
    darkColor: '#e39e52',
    lightColor: '#b86e1a',
  },
  {
    id: 5,
    key: 'history',
    name: 'History & Architecture',
    shortName: 'History',
    center: [0.0, -3.8],
    darkColor: '#e07a66',
    lightColor: '#b04434',
  },
] as const;

interface RawDocSeed {
  title: string;
  snippet: string;
  /** Semantic sub-axis inside the cluster (-1..+1, -1..+1) so semantically related docs sit together */
  subPos?: readonly [number, number];
  /** Optional subtle pull toward a secondary cluster to form natural bridges */
  bridgeTo?: number;
  bridgeWeight?: number;
}

const RAW_CORPUS_BY_CLUSTER: readonly (readonly RawDocSeed[])[] = [
  // 0: Space & Astrophysics (20) — subPos groups exoplanet/water-moon docs in (+0.7, +0.6) corner
  [
    { title: 'James Webb Exoplanet Spectra', snippet: 'Mid-infrared transmission spectroscopy revealing water vapor and carbon dioxide on distant worlds.', subPos: [0.85, 0.72] },
    { title: 'Europa Subsurface Saltwater Ocean', snippet: 'Tidal heating beneath Jupiter moon ice crust maintaining a global liquid ocean.', subPos: [0.95, 0.92], bridgeTo: 2, bridgeWeight: 0.22 },
    { title: 'Enceladus Cryovolcanic Water Plumes', snippet: 'South-polar geysers venting frozen ocean spray and organic molecules into Saturn orbit.', subPos: [0.78, 0.88], bridgeTo: 2, bridgeWeight: 0.2 },
    { title: 'Habitable Zone Starlight Spectroscopy', snippet: 'Analyzing transit dips and atmospheric water absorption bands around red dwarf stars.', subPos: [0.65, 0.58] },
    { title: 'Lunar South Pole Shadowed Water Ice', snippet: 'Cold traps inside deep polar craters preserving frozen water volatiles for billions of years.', subPos: [0.52, 0.75] },
    { title: 'Event Horizon Black Hole Shadow', snippet: 'Global radio interferometry resolving glowing plasma rings around supermassive event horizons.', subPos: [-0.82, -0.55] },
    { title: 'Pulsar Timing Gravitational Waves', snippet: 'Millisecond neutron stars acting as galactic clocks to detect nanohertz spacetime ripples.', subPos: [-0.65, -0.78] },
    { title: 'Voyager Interstellar Heliopause', snippet: 'Plasma density jump measured as twin probes crossed beyond the solar wind bubble.', subPos: [-0.9, 0.18] },
    { title: 'Martian Jezero Crater River Delta', snippet: 'Layered sedimentary clay minerals deposited by ancient surface rivers on Mars.', subPos: [0.35, 0.42] },
    { title: 'Gravitational Lensing Dark Matter Maps', snippet: 'Background galaxy arcs bent by unseen dark matter halos across cluster cores.', subPos: [-0.52, -0.3] },
    { title: 'Solar Coronal Mass Ejection Physics', snippet: 'Magnetic reconnection flinging magnetized plasma storms toward planetary magnetospheres.', subPos: [-0.15, -0.85] },
    { title: 'Lagrange Point Halo Orbits', snippet: 'Three-body orbital equilibrium letting space observatories shield optics from solar heat.', subPos: [0.4, 0.12] },
    { title: 'Neutron Star Kilonova Gold Synthesis', snippet: 'Rapid neutron capture inside colliding dense stars forging heavy elements.', subPos: [-0.88, -0.22] },
    { title: 'Cosmic Microwave Background Anisotropy', snippet: 'Microkelvin temperature ripples encoding the acoustic oscillations of the early universe.', subPos: [-0.42, 0.65] },
    { title: 'Asteroid Bennu Regolith Carbon Samples', snippet: 'Pristine hydrated clay and amino acid precursors returned from near-Earth rubble piles.', subPos: [0.18, 0.85] },
    { title: 'Ion Thruster Xenon Hall Propulsion', snippet: 'Electric fields accelerating ionized gas for high-efficiency deep-space maneuvers.', subPos: [-0.18, -0.28] },
    { title: 'Supernova Type Ia Standard Candles', snippet: 'Consistent peak luminosity of exploding white dwarfs measuring cosmic expansion.', subPos: [-0.6, 0.35] },
    { title: 'Adaptive Optics Laser Guide Stars', snippet: 'Deformable telescope mirrors cancelling atmospheric turbulence thousands of times per second.', subPos: [0.32, -0.45] },
    { title: 'Oort Cloud Long-Period Comets', snippet: 'Distant icy planetesimals nudged inward by passing stars and galactic tides.', subPos: [0.12, 0.18] },
    { title: 'Titan Liquid Methane Dune Lakes', snippet: 'Hydrocarbon rain carving river valleys across Saturn largest moon at 94 Kelvin.', subPos: [0.75, 0.25] },
  ],
  // 1: AI & Computing (20) — GPU / Attention / KV Cache docs clustered around (+0.75, -0.65)
  [
    { title: 'FlashAttention SRAM IO-Awareness', snippet: 'Tiling query-key-value blocks in fast on-chip SRAM to cut HBM memory traffic during attention.', subPos: [0.85, -0.78] },
    { title: 'GPU Tensor Core Matrix Tiling', snippet: 'Fused warp-level multiply-accumulate hardware accelerating low-precision transformer layers.', subPos: [0.72, -0.62] },
    { title: 'PagedAttention KV Cache Blocks', snippet: 'Virtual memory paging eliminating fragmentation in serving long-context LLM inference.', subPos: [0.92, -0.52] },
    { title: 'Transformer Multi-Head Self-Attention', snippet: 'Parallel dot-product heads attending to syntax, coreference, and long-range semantics.', subPos: [0.58, -0.82] },
    { title: 'Triton Custom GPU Kernel Fusion', snippet: 'Writing fused layernorm and softmax kernels directly in Python-like block syntax.', subPos: [0.64, -0.35] },
    { title: 'CUDA Warp Divergence & Coalescing', snippet: 'Aligning thread memory accesses to saturate global GPU bandwidth.', subPos: [0.82, -0.18] },
    { title: 'HNSW Small-World Skip Graphs', snippet: 'Multi-layer proximity graphs routing vector queries in logarithmic hops with high recall.', subPos: [-0.72, 0.74] },
    { title: 'Speculative Decoding Draft Verification', snippet: 'Small draft models proposing token chunks verified in one parallel target forward pass.', subPos: [0.22, -0.68] },
    { title: 'LoRA Low-Rank Weight Adapters', snippet: 'Injecting trainable rank-8 matrices into frozen projections for cheap domain fine-tuning.', subPos: [-0.45, -0.62] },
    { title: 'Rotary Positional Embeddings (RoPE)', snippet: 'Encoding relative token distances by rotating query and key subspaces in complex planes.', subPos: [0.15, -0.32] },
    { title: 'Mixture of Experts Sparse Routing', snippet: 'Gating networks activating only top-2 feed-forward experts per token for fast scaling.', subPos: [-0.15, -0.82] },
    { title: 'INT4 Weight-Only Quantization (AWQ)', snippet: 'Protecting salient activation channels while shrinking transformer weights fourfold.', subPos: [0.28, 0.15] },
    { title: 'Contrastive Dual-Encoder Embeddings', snippet: 'InfoNCE training pulling matching query-passage pairs together on the hypersphere.', subPos: [-0.42, 0.45] },
    { title: 'Byte-Pair Encoding Subword Vocabularies', snippet: 'Iterative pair merging balancing rare-word coverage against sequence length.', subPos: [-0.85, -0.12] },
    { title: 'SIMD AVX-512 Vector Distance Kernels', snippet: 'Hardware vector lanes computing 16 float multiply-adds per clock cycle for ANN search.', subPos: [-0.28, 0.85] },
    { title: 'Hybrid BM25 & Dense RRF Retrieval', snippet: 'Reciprocal rank fusion combining exact keyword matches with semantic embedding similarity.', subPos: [-0.62, 0.32] },
    { title: 'DiskANN Vamana Graph on NVMe SSDs', snippet: 'Serving billion-scale vector search from flash storage using compressed PQ in RAM.', subPos: [-0.88, 0.55] },
    { title: 'Cross-Encoder Neural Reranking', snippet: 'Joint bidirectional attention over query and top-50 passages to sharpen final precision.', subPos: [-0.35, 0.08] },
    { title: 'Distributed Sharding & Raft Consensus', snippet: 'Partitioning vector collections across replicas with consistent metadata filtering.', subPos: [-0.75, -0.58] },
    { title: 'Direct Preference Optimization (DPO)', snippet: 'Aligning LLM outputs from human preference pairs without training a reward model.', subPos: [-0.12, -0.18] },
  ],
  // 2: Climate & Oceans (20) — Arctic ice + overturning currents clustered around (-0.65, +0.72)
  [
    { title: 'Atlantic Meridional Overturning Current', snippet: 'Cold salty North Atlantic water sinking to drive global thermohaline ocean heat transport.', subPos: [-0.72, 0.82] },
    { title: 'Arctic Sea-Ice Albedo Feedback Loop', snippet: 'Melting bright ice exposing dark ocean water that absorbs more solar radiation.', subPos: [-0.85, 0.65] },
    { title: 'Greenland Freshwater Plume Stratification', snippet: 'Glacial meltwater freshening surface layers and slowing deep ocean convection.', subPos: [-0.58, 0.92], bridgeTo: 0, bridgeWeight: 0.1 },
    { title: 'Antarctic Circumpolar Wind Upwelling', snippet: 'Unbroken Southern Ocean currents lifting nutrient-rich abyssal water toward the surface.', subPos: [-0.48, 0.58] },
    { title: 'Permafrost Thaw Methane Flux', snippet: 'Microbial decomposition in warming tundra soils releasing trapped greenhouse gases.', subPos: [-0.88, 0.28] },
    { title: 'Coral Reef Thermal Symbiosis Bleaching', snippet: 'Marine heatwaves causing reef polyps to expel photosynthetic zooxanthellae algae.', subPos: [0.75, -0.52] },
    { title: 'Deep-Sea Hydrothermal Vent Ecosystems', snippet: 'Chemosynthetic bacteria converting sulfide plumes into energy far below sunlight.', subPos: [0.22, -0.82] },
    { title: 'El Nino Southern Oscillation Trade Winds', snippet: 'Equatorial Pacific pressure swings shifting global rainfall and jet stream tracks.', subPos: [0.35, 0.68] },
    { title: 'Kelp Forest Blue Carbon Sequestration', snippet: 'Fast-growing coastal macroalgae exporting organic carbon into deep ocean sediments.', subPos: [0.68, 0.18] },
    { title: 'Ocean Acidification Aragonite Saturation', snippet: 'Dissolved atmospheric CO2 lowering carbonate availability for shell-forming plankton.', subPos: [0.48, -0.18] },
    { title: 'Offshore Wind Turbine Wake Aerodynamics', snippet: 'Managing turbulent downwind velocity deficits across dense marine turbine arrays.', subPos: [0.85, 0.55] },
    { title: 'Mangrove Coastal Storm Surge Attenuation', snippet: 'Dense intertidal root networks dissipating hurricane wave energy along coastlines.', subPos: [0.78, -0.12] },
    { title: 'Phytoplankton Spring Bloom Fertilization', snippet: 'Windblown desert dust fueling microscopic marine photosynthesis visible from orbit.', subPos: [0.12, 0.22] },
    { title: 'Glacial Isostatic Crust Rebound', snippet: 'Continental lithosphere slowly rising millennia after heavy ice sheets melt away.', subPos: [-0.55, 0.12] },
    { title: 'Marine Heatwave Blob Persistence', snippet: 'High-pressure atmospheric ridges trapping warm surface anomalies for months.', subPos: [0.42, -0.68] },
    { title: 'Mesopelagic Twilight Zone Carbon Pump', snippet: 'Daily vertical migration of lanternfish transporting surface carbon downward.', subPos: [-0.15, -0.45] },
    { title: 'Atmospheric River Moisture Plumes', snippet: 'Narrow tropospheric corridors carrying tropical water vapor into mountain snowpacks.', subPos: [0.05, 0.78] },
    { title: 'Salt Marsh Peat Sediment Accretion', snippet: 'Tidal wetlands trapping silt and keeping pace with gradual sea-level rise.', subPos: [-0.25, -0.82] },
    { title: 'Subsurface Argo Float Profiling Network', snippet: 'Autonomous drifting buoys measuring global ocean temperature and salinity to 2,000 meters.', subPos: [-0.32, 0.35] },
    { title: 'Geothermal Enhanced Dry Rock Reservoirs', snippet: 'Circulating fluid through fractured hot granite for baseload zero-carbon heat.', subPos: [-0.78, -0.42] },
  ],
  // 3: Medicine & Biology (20) — CRISPR / Gene Therapy / mRNA clustered around (+0.68, +0.72)
  [
    { title: 'CRISPR-Cas9 Prime & Base Editing', snippet: 'Programmable guide RNA complexes rewriting single DNA letters without double-strand breaks.', subPos: [0.82, 0.85] },
    { title: 'mRNA Lipid Nanoparticle Cell Delivery', snippet: 'Ionizable lipid shells ferrying therapeutic messenger RNA safely into target cytoplasm.', subPos: [0.68, 0.72] },
    { title: 'AAV Viral Vector Gene Replacement', snippet: 'Adeno-associated capsids delivering healthy gene copies to retinal and neuromuscular tissue.', subPos: [0.9, 0.55] },
    { title: 'RNA Interference siRNA Gene Silencing', snippet: 'Small double-stranded RNAs guiding RISC complexes to degrade target transcripts.', subPos: [0.58, 0.88] },
    { title: 'CAR-T Engineered Immune Cell Therapy', snippet: 'Reprogramming patient T-lymphocytes with chimeric receptors to recognize tumor antigens.', subPos: [0.48, 0.52] },
    { title: 'AlphaFold Protein Structure Prediction', snippet: 'Predicting atomic 3D folded protein coordinates directly from amino-acid sequences.', subPos: [-0.82, 0.15], bridgeTo: 1, bridgeWeight: 0.18 },
    { title: 'Gut Microbiome Short-Chain Fatty Acids', snippet: 'Colonic bacteria fermenting dietary fiber into butyrate that regulates immune tone.', subPos: [-0.45, -0.78] },
    { title: 'Circadian Suprachiasmatic Melatonin Clock', snippet: 'Retinal blue-light receptors synchronizing peripheral gene expression across tissues.', subPos: [-0.75, -0.45] },
    { title: 'Synaptic Pruning & Neuroplasticity', snippet: 'Microglia trimming weak neural connections while strengthening active memory pathways.', subPos: [-0.52, 0.58] },
    { title: 'Mitochondrial ATP Synthase Proton Rotor', snippet: 'Electrochemical membrane gradients spinning molecular turbines to synthesize cellular ATP.', subPos: [0.12, -0.75] },
    { title: 'Monoclonal Antibody Checkpoint Blockade', snippet: 'Blocking PD-1 inhibitory brakes so cytotoxic T-cells clear evasive cancer cells.', subPos: [0.65, -0.15] },
    { title: 'Single-Cell RNA Sequencing Atlases', snippet: 'Profiling gene expression inside individual cells to map rare developmental states.', subPos: [0.28, 0.35] },
    { title: 'Blood-Brain Barrier Tight Junctions', snippet: 'Selective endothelial capillaries shielding neural tissue while admitting glucose.', subPos: [-0.62, 0.25] },
    { title: 'Epigenetic DNA Methylation Clocks', snippet: 'Reversible chemical tags silencing or activating chromatin without altering base sequence.', subPos: [0.18, 0.78] },
    { title: 'Telomere Length & Cellular Senescence', snippet: 'Protective chromosome end-caps shortening with division until repair checkpoints trigger.', subPos: [-0.15, 0.42] },
    { title: 'Bacteriophage Antibiotic-Resistant Therapy', snippet: 'Targeted viruses lysing multidrug-resistant bacterial biofilms without harming host cells.', subPos: [0.42, -0.58] },
    { title: 'Stem Cell Organoid Tissue Models', snippet: 'Self-organizing miniature human gut and brain organoids accelerating drug screening.', subPos: [-0.12, -0.25] },
    { title: 'Adaptive B-Cell Somatic Hypermutation', snippet: 'Germinal centers evolving high-affinity antibodies within days of antigen exposure.', subPos: [0.85, -0.42] },
    { title: 'Optogenetics Channelrhodopsin Gating', snippet: 'Controlling millisecond neuron firing with light-sensitive microbial ion channels.', subPos: [-0.82, 0.62] },
    { title: 'Cryo-Electron Microscopy Ribosome Imaging', snippet: 'Flash-frozen biomolecules imaged at near-atomic resolution in native conformations.', subPos: [-0.28, -0.62] },
  ],
  // 4: Culinary & Coffee (20) — Coffee roasting & brewing clustered around (+0.78, -0.72)
  [
    { title: 'Coffee Bean Roasting Maillard Caramelization', snippet: 'Amino acids and sugars browning past 160 C to create nutty, chocolate, and caramel aromatics.', subPos: [0.86, -0.82] },
    { title: 'First Crack Pyrolysis in Coffee Drums', snippet: 'Internal steam pressure fracturing green coffee cellulose while expanding bean volume.', subPos: [0.72, -0.88] },
    { title: 'Ethiopian Washed Pour-Over Extraction', snippet: 'Fine grind size and 93 C water balancing jasmine florals against clean citrus acidity.', subPos: [0.9, -0.56] },
    { title: 'Espresso 9-Bar Crema Emulsion Physics', snippet: 'Pressurized hot water emulsifying roasted coffee oils and trapping dissolved CO2 bubbles.', subPos: [0.62, -0.65] },
    { title: 'Cold Brew Low-Acid Chlorogenic Diffusion', snippet: 'Long room-temperature steeping extracting sweet aromatics while muting bitter lactones.', subPos: [0.48, -0.48] },
    { title: 'Burr Grinder Bimodal Particle Size', snippet: 'Uniform flat-burr grinds reducing bitter over-extracted fines and sour boulders.', subPos: [0.78, -0.28] },
    { title: 'Water Mineral Alkalinity in Coffee Brewing', snippet: 'Magnesium ions binding fruit aromatics while bicarbonate buffers sharp organic acids.', subPos: [0.35, -0.78] },
    { title: 'Sourdough Wild Yeast & Lactic Fermentation', snippet: 'Symbiotic lactobacilli and yeast developing organic acids and open gluten crumb.', subPos: [-0.72, 0.65] },
    { title: 'Neapolitan Wood-Fired High-Heat Blistering', snippet: '90-second 450 C radiant baking puffing hydrated dough rims before moisture escapes.', subPos: [-0.55, 0.85] },
    { title: 'Umami Glutamate & Inosinate Dashi Synergy', snippet: 'Kombu kelp and bonito flakes multiplying savory taste receptor binding exponentially.', subPos: [-0.62, -0.58] },
    { title: 'Tempering Cocoa Butter Form V Crystals', snippet: 'Controlled cooling curves aligning chocolate fat polymorphs for glossy snap.', subPos: [0.18, -0.15] },
    { title: 'Sous-Vide Precision Collagen Gelatinization', snippet: 'Holding tough cuts at 62 C for 24 hours to convert connective tissue without drying muscle.', subPos: [-0.25, 0.18] },
    { title: 'Koji Aspergillus Starch Saccharification', snippet: 'Filamentous mold enzymes breaking rice starch and soy proteins into miso umami.', subPos: [-0.85, -0.22] },
    { title: 'Emulsion Lecithin Droplet Stabilization', snippet: 'Egg yolk phospholipids bridging oil and vinegar phases in mayonnaise and hollandaise.', subPos: [0.15, 0.65] },
    { title: 'Cast Iron Polymerized Lipid Seasoning', snippet: 'Heating unsaturated oils past smoke point to bond a durable non-stick carbon matrix.', subPos: [-0.18, 0.78] },
    { title: 'Croissant Laminated Butter Steam Layers', snippet: 'Cold folded dough sheets releasing water vapor into dozens of crisp flaky pockets.', subPos: [-0.38, 0.55] },
    { title: 'Matcha Shade-Grown L-Theanine Chemistry', snippet: 'Shading tea bushes before harvest preserving sweet amino acids and vibrant chlorophyll.', subPos: [0.58, 0.32] },
    { title: 'Lacto-Fermented Kimchi Salt Brine Ecology', snippet: '2% salinity suppressing spoilage microbes while Leuconostoc builds tangy effervescence.', subPos: [-0.78, 0.25] },
    { title: 'Caramelized Onion Allium Fructan Breakdown', snippet: 'Slow pan sweating cleaving pungent sulfur chains into deep mahogany sweetness.', subPos: [0.22, -0.45] },
    { title: 'Smoked Brisket Bark & Myoglobin Ring', snippet: 'Nitrogen dioxide from wood smoke fixing pink nitric oxide myoglobin under spiced crust.', subPos: [-0.45, -0.15] },
  ],
  // 5: History & Architecture (20) — Roman marine concrete & harbors clustered around (+0.2, +0.85) toward Oceans
  [
    { title: 'Roman Concrete Pozzolana Seawater Healing', snippet: 'Volcanic ash and hot-mixed quicklime clasts reacting with seawater to crystallize stronger concrete.', subPos: [0.15, 0.92], bridgeTo: 2, bridgeWeight: 0.25 },
    { title: 'Roman Harbor Piers & Marine Mortar', snippet: 'Submerged Caesarea and Pozzuoli breakwaters resisting 2,000 years of Mediterranean wave erosion.', subPos: [0.35, 0.85], bridgeTo: 2, bridgeWeight: 0.24 },
    { title: 'Pantheon Unreinforced Coffered Dome', snippet: 'Gradually lighter pumice aggregate letting a 43-meter span stand unsupported since 125 CE.', subPos: [-0.15, 0.72] },
    { title: 'Venetian Submerged Larch Pile Foundations', snippet: 'Oxygen-free lagoon mud petrifying densely driven timber posts beneath stone palazzi.', subPos: [0.52, 0.75], bridgeTo: 2, bridgeWeight: 0.18 },
    { title: 'Roman Aqueduct Arcades & Inverted Siphons', snippet: 'Precision millimeter-per-meter stone gradients carrying spring water across deep valleys.', subPos: [-0.08, 0.45] },
    { title: 'Gothic Flying Buttress Lateral Load Paths', snippet: 'External stone arches channeling roof vault thrust outward to enable soaring stained glass.', subPos: [-0.78, -0.45] },
    { title: 'Kyoto Wooden Joinery Earthquake Flexibility', snippet: 'Nail-free mortise-and-tenon cypress joints absorbing seismic shear without snapping.', subPos: [0.75, -0.58] },
    { title: 'Silk Road Samarkand Blue-Tile Caravanserais', snippet: 'Fortified roadside courtyards connecting East Asian silk merchants with Mediterranean trade.', subPos: [0.85, -0.12] },
    { title: 'Antikythera Geared Astronomical Computer', snippet: 'Hellenistic bronze differential gears predicting lunar anomalies and eclipse cycles.', subPos: [-0.82, 0.35] },
    { title: 'Inca Ashlar Polygonal Dry-Stone Masonry', snippet: 'Interlocking earthquake-proof granite blocks fitted tightly without a drop of mortar.', subPos: [-0.45, -0.82] },
    { title: 'Persian Qanat Underground Aqueducts', snippet: 'Gently sloped mountain tunnels delivering snowmelt across arid plateaus without evaporation.', subPos: [0.42, -0.25] },
    { title: 'Byzantine Hagia Sophia Pendentive Vaults', snippet: 'Curved spherical masonry triangles seating a circular dome cleanly over a square floor.', subPos: [-0.52, 0.12] },
    { title: 'Nabataean Petra Flash-Flood Cisterns', snippet: 'Rock-cut ceramic pipes and dams harvesting desert winter storms for year-round reservoirs.', subPos: [0.18, -0.52] },
    { title: 'Medieval Islamic Muqarnas Honeycomb Vaults', snippet: 'Recursive geometric niches diffusing courtyard daylight across Alhambra ceilings.', subPos: [0.58, -0.78] },
    { title: 'Angkor Wat Hydraulic Baray Reservoir Grid', snippet: 'Kilometer-scale monsoon canals stabilizing sandy temple foundations and rice irrigation.', subPos: [0.78, 0.32] },
    { title: 'Great Zimbabwe Dry-Granite Curved Walls', snippet: 'Monumental free-standing stone enclosures balanced by battered wall profiles.', subPos: [-0.12, -0.88] },
    { title: 'Nordic Clinker-Built Viking Longships', snippet: 'Overlapping split-oak planks giving ocean-going vessels flexible strength in North Sea swells.', subPos: [-0.62, 0.68] },
    { title: 'Renaissance Brunelleschi Brick Dome', snippet: 'Self-supporting spiraling brick rings built over Florence Cathedral without wooden centering.', subPos: [-0.35, -0.28] },
    { title: 'Machu Picchu Terraced Drainage Sublayers', snippet: 'Graded gravel and sand backfill preventing mountain landslides during tropical downpours.', subPos: [-0.85, -0.15] },
    { title: 'Windcatcher Badgir Passive Desert Cooling', snippet: 'Towers funneling prevailing breezes over subterranean water channels to cool Yazd homes.', subPos: [0.22, -0.12] },
  ],
];

const EXTRA_VARIANTS = [
  'Field Notes',
  'Deep Analysis',
] as const;

/**
 * Constructs a deterministic 16D unit embedding coupled cleanly to 3D floor coordinates (x, z),
 * intra-cluster sub-topic coordinates, and cluster semantics so spatial proximity in the 3D scene
 * directly mirrors true cosine similarity.
 */
function buildEmbedding(
  x: number,
  z: number,
  clusterId: number,
  subPos: readonly [number, number],
  rng: () => number,
  secondaryClusterId?: number,
  secondaryWeight = 0,
): number[] {
  const vec = new Array<number>(16).fill(0);

  // Dims 0..2: Hemisphere projection of spatial (x, z) coordinates (dominant similarity driver)
  const nx = Math.max(-1, Math.min(1, x / 6.2));
  const nz = Math.max(-1, Math.min(1, z / 6.2));
  const r2 = Math.min(0.92, nx * nx + nz * nz);
  const ny = Math.sqrt(Math.max(0.08, 1 - r2));
  vec[0] = nx * 1.18;
  vec[1] = nz * 1.18;
  vec[2] = ny * 0.65;

  // Dims 3..8: Soft cluster semantic signature
  vec[3 + clusterId] += 0.65;
  if (secondaryClusterId !== undefined && secondaryWeight > 0) {
    vec[3 + secondaryClusterId] += 0.65 * secondaryWeight;
  }

  // Dims 9..11: Intra-cluster semantic sub-topic coordinates (sharpens Top-5 semantic precision)
  vec[9] = subPos[0] * 0.45;
  vec[10] = subPos[1] * 0.45;
  vec[11] = (subPos[0] * subPos[1]) * 0.25;

  // Dims 12..15: Fine-grained document variation (gives PQ genuine multi-subspace quantization error)
  for (let d = 12; d < 16; d++) {
    const clusterHarmonic = Math.sin((clusterId + 1) * (d - 10) * 1.1 + subPos[0]) * 0.18;
    vec[d] = clusterHarmonic + gaussian(rng) * 0.12;
  }

  return normalize(vec);
}

/**
 * Generates the deterministic semantic document corpus (120 or 240 documents across 6 clusters).
 */
export function buildCorpus(size: 120 | 240 = 120): VectorDoc[] {
  const rng = mulberry32(size === 120 ? 20260417 : 20260499);
  const docs: VectorDoc[] = [];
  const perCluster = size / CLUSTERS.length; // 20 or 40

  let id = 0;
  for (let c = 0; c < CLUSTERS.length; c++) {
    const meta = CLUSTERS[c];
    const baseSeeds = RAW_CORPUS_BY_CLUSTER[c];

    for (let i = 0; i < perCluster; i++) {
      const seedItem = baseSeeds[i % baseSeeds.length];
      const pass = Math.floor(i / baseSeeds.length);
      const title =
        pass === 0
          ? seedItem.title
          : `${seedItem.title}: ${EXTRA_VARIANTS[(pass - 1) % EXTRA_VARIANTS.length]}`;

      const baseSub = seedItem.subPos ?? [Math.cos(i * 2.4) * 0.7, Math.sin(i * 2.4) * 0.7];
      const subX = baseSub[0] + (pass > 0 ? (rng() - 0.5) * 0.26 : (rng() - 0.5) * 0.08);
      const subZ = baseSub[1] + (pass > 0 ? (rng() - 0.5) * 0.26 : (rng() - 0.5) * 0.08);

      let x = meta.center[0] + subX * 1.65;
      let z = meta.center[1] + subZ * 1.65;

      // Subtle semantic pull for bridge documents
      if (seedItem.bridgeTo !== undefined && seedItem.bridgeWeight) {
        const target = CLUSTERS[seedItem.bridgeTo];
        x = x * (1 - seedItem.bridgeWeight) + target.center[0] * seedItem.bridgeWeight;
        z = z * (1 - seedItem.bridgeWeight) + target.center[1] * seedItem.bridgeWeight;
      }

      // Keep inside floor slab boundaries [-5.85, +5.85]
      x = Math.max(-5.85, Math.min(5.85, x));
      z = Math.max(-5.55, Math.min(5.55, z));

      const vec = buildEmbedding(
        x,
        z,
        c,
        [subX, subZ],
        rng,
        seedItem.bridgeTo,
        seedItem.bridgeWeight ?? 0,
      );

      // Synthetic metadata used in Lab 4 filtered HNSW demonstration
      const year = 2022 + Math.floor(rng() * 5); // 2022..2026
      const verified = rng() < 0.35;

      docs.push({
        id,
        title,
        snippet: seedItem.snippet,
        clusterId: c,
        x: Number(x.toFixed(3)),
        z: Number(z.toFixed(3)),
        vec,
        year,
        verified,
      });
      id++;
    }
  }

  return docs;
}

/**
 * Curated real-world semantic queries aligned to the corpus embedding space.
 */
export function buildPresetQueries(): PresetQuery[] {
  const rng = mulberry32(991234);
  const rawQueries: {
    id: string;
    label: string;
    text: string;
    targetClusterId: number;
    secondaryClusterId?: number;
    secondaryWeight?: number;
    subPos: readonly [number, number];
    note: string;
  }[] = [
    {
      id: 'space-water',
      label: 'Alien Ocean Moons',
      text: 'How do space telescopes detect water on alien moons?',
      targetClusterId: 0,
      secondaryClusterId: 2,
      secondaryWeight: 0.16,
      subPos: [0.82, 0.78],
      note: 'Crosses from Space toward Oceans; watch Layer 2 leap across the map straight toward Europa, Enceladus, and JWST spectra.',
    },
    {
      id: 'coffee-roast',
      label: 'Coffee Caramelization',
      text: 'Why does roasting coffee beans create caramel flavors?',
      targetClusterId: 4,
      subPos: [0.78, -0.74],
      note: 'Targets Maillard roasting chemistry, first-crack pyrolysis, and coffee extraction inside Culinary & Coffee.',
    },
    {
      id: 'llm-gpu',
      label: 'GPU Attention Speed',
      text: 'How do modern LLMs speed up self-attention on GPUs?',
      targetClusterId: 1,
      subPos: [0.76, -0.64],
      note: 'Targets FlashAttention SRAM tiling, Tensor Cores, PagedAttention KV caches, and Triton kernel fusion.',
    },
    {
      id: 'roman-harbors',
      label: 'Ancient Roman Harbors',
      text: 'Why do ancient Roman harbors survive seawater for 2,000 years?',
      targetClusterId: 5,
      secondaryClusterId: 2,
      secondaryWeight: 0.22,
      subPos: [0.22, 0.86],
      note: 'Bridge query between History and Oceans. Try lowering efSearch or IVF nprobe to see a boundary miss!',
    },
    {
      id: 'gene-editing',
      label: 'CRISPR Gene Therapy',
      text: 'How do gene therapies edit DNA inside living human cells?',
      targetClusterId: 3,
      subPos: [0.75, 0.74],
      note: 'Navigates to Medicine & Biology, landing on CRISPR base editing, mRNA lipid nanoparticles, and AAV vectors.',
    },
    {
      id: 'arctic-currents',
      label: 'Melting Ice & Currents',
      text: 'What happens to ocean currents when Arctic ice melts?',
      targetClusterId: 2,
      subPos: [-0.68, 0.76],
      note: 'Targets AMOC thermohaline circulation, sea-ice albedo feedback, and Greenland freshwater stratification.',
    },
  ];

  return rawQueries.map((q) => {
    const cMeta = CLUSTERS[q.targetClusterId];
    let x = cMeta.center[0] + q.subPos[0] * 1.65;
    let z = cMeta.center[1] + q.subPos[1] * 1.65;
    if (q.secondaryClusterId !== undefined && q.secondaryWeight) {
      const target = CLUSTERS[q.secondaryClusterId];
      x = x * (1 - q.secondaryWeight) + target.center[0] * q.secondaryWeight;
      z = z * (1 - q.secondaryWeight) + target.center[1] * q.secondaryWeight;
    }
    x = Number(Math.max(-5.7, Math.min(5.7, x)).toFixed(3));
    z = Number(Math.max(-5.4, Math.min(5.4, z)).toFixed(3));

    return {
      id: q.id,
      label: q.label,
      text: q.text,
      targetClusterId: q.targetClusterId,
      secondaryClusterId: q.secondaryClusterId,
      x,
      z,
      vec: buildEmbedding(
        x,
        z,
        q.targetClusterId,
        q.subPos,
        rng,
        q.secondaryClusterId,
        q.secondaryWeight ?? 0,
      ),
      note: q.note,
    };
  });
}

/**
 * Builds a custom ad-hoc query centered near a clicked document or random point.
 */
export function buildQueryNearDoc(doc: VectorDoc): PresetQuery {
  const rng = mulberry32(doc.id * 7919 + 17);
  const jitterX = (rng() - 0.5) * 0.4;
  const jitterZ = (rng() - 0.5) * 0.4;
  const x = Math.max(-5.7, Math.min(5.7, doc.x + jitterX));
  const z = Math.max(-5.4, Math.min(5.4, doc.z + jitterZ));
  const vec = normalize(
    doc.vec.map((v) => v + (rng() - 0.5) * 0.06),
  );
  return {
    id: `doc-${doc.id}`,
    label: `Near: ${doc.title.slice(0, 22)}`,
    text: `Documents similar to "${doc.title}"`,
    targetClusterId: doc.clusterId,
    x: Number(x.toFixed(3)),
    z: Number(z.toFixed(3)),
    vec,
    note: `Live query fired near "${doc.title}" in ${CLUSTERS[doc.clusterId].name}.`,
  };
}

export function buildRandomQuery(seed: number): PresetQuery {
  const rng = mulberry32(seed);
  const clusterId = Math.floor(rng() * CLUSTERS.length);
  const cluster = CLUSTERS[clusterId];
  const subX = (rng() - 0.5) * 1.7;
  const subZ = (rng() - 0.5) * 1.7;
  const x = Math.max(-5.5, Math.min(5.5, cluster.center[0] + subX * 1.4));
  const z = Math.max(-5.2, Math.min(5.2, cluster.center[1] + subZ * 1.4));
  const vec = buildEmbedding(x, z, clusterId, [subX, subZ], rng);
  return {
    id: `random-${seed}`,
    label: `Random (${cluster.shortName})`,
    text: `Random probe inside ${cluster.name} semantic region`,
    targetClusterId: clusterId,
    x: Number(x.toFixed(3)),
    z: Number(z.toFixed(3)),
    vec,
    note: `Randomly dropped query vector at (${x.toFixed(1)}, ${z.toFixed(1)}) near ${cluster.name}.`,
  };
}

// ─── Exact Brute-Force Flat Scan ─────────────────────────────────────────────

export function searchFlat(
  docs: readonly VectorDoc[],
  queryVec: readonly number[],
  k = 5,
): FlatSearchResult {
  const scored = docs.map((d) => {
    const sim = cosineSimilarity(queryVec, d.vec);
    return { docId: d.id, similarity: sim, distance: 1 - sim };
  });
  scored.sort((a, b) => a.distance - b.distance);
  const matches: SearchMatch[] = scored.slice(0, k).map((item) => ({
    ...item,
    isTrueTopK: true,
  }));
  return {
    matches,
    distanceChecks: docs.length,
    recallAtK: 100,
    scanOrder: docs.map((d) => d.id),
  };
}

// ─── Real Deterministic HNSW Builder & Tracer ────────────────────────────────

/**
 * Diversity-preserving neighbor selection heuristic (Algorithm 4, Malkov & Yashunin 2018).
 * Keeps closer candidates that are not already shadowed by a nearer selected neighbor,
 * preventing disconnected cluster islands.
 */
function selectNeighborsHeuristic(
  docs: readonly VectorDoc[],
  candidates: readonly { id: number; dist: number }[],
  maxLinks: number,
): number[] {
  const sorted = [...candidates].sort((a, b) => a.dist - b.dist);
  const selected: number[] = [];
  const pruned: number[] = [];

  for (const cand of sorted) {
    if (selected.length >= maxLinks) break;
    let isDiverse = true;
    for (const keptId of selected) {
      const distBetween = cosineDistance(docs[cand.id].vec, docs[keptId].vec);
      if (distBetween < cand.dist * 0.92) {
        isDiverse = false;
        break;
      }
    }
    if (isDiverse) {
      selected.push(cand.id);
    } else {
      pruned.push(cand.id);
    }
  }

  // Backfill from pruned list so degree stays healthy
  for (const id of pruned) {
    if (selected.length >= maxLinks) break;
    selected.push(id);
  }
  return selected;
}

/**
 * Internal beam search on a single layer used during HNSW graph construction.
 */
function searchLayerInternal(
  docs: readonly VectorDoc[],
  neighborsLayer: readonly number[][],
  queryVec: readonly number[],
  entryId: number,
  ef: number,
): { id: number; dist: number }[] {
  const visited = new Set<number>([entryId]);
  const entryDist = cosineDistance(queryVec, docs[entryId].vec);
  const candidates: { id: number; dist: number }[] = [{ id: entryId, dist: entryDist }];
  const results: { id: number; dist: number }[] = [{ id: entryId, dist: entryDist }];

  while (candidates.length > 0) {
    candidates.sort((a, b) => a.dist - b.dist);
    const current = candidates.shift()!;
    results.sort((a, b) => a.dist - b.dist);
    const worstResult = results[results.length - 1];

    if (results.length >= ef && current.dist > worstResult.dist) {
      break;
    }

    for (const nbrId of neighborsLayer[current.id]) {
      if (visited.has(nbrId)) continue;
      visited.add(nbrId);
      const d = cosineDistance(queryVec, docs[nbrId].vec);
      if (results.length < ef || d < results[results.length - 1].dist) {
        candidates.push({ id: nbrId, dist: d });
        results.push({ id: nbrId, dist: d });
        if (results.length > ef) {
          results.sort((a, b) => a.dist - b.dist);
          results.pop();
        }
      }
    }
  }

  results.sort((a, b) => a.dist - b.dist);
  return results;
}

/**
 * Builds a real 3-layer HNSW index over the corpus using exponential layer promotion,
 * hierarchical greedy insertion, and Algorithm 4 heuristic pruning.
 */
export function buildHnswIndex(
  docs: readonly VectorDoc[],
  rawParams: HnswParams,
): HnswIndex {
  const M = Math.max(3, Math.min(16, rawParams.M));
  const efConstruction = Math.max(8, Math.min(80, rawParams.efConstruction));
  const maxLayers = rawParams.maxLayers ?? 3;
  const seed = rawParams.seed ?? 4207;
  const rng = mulberry32(seed);
  const n = docs.length;

  // Exponential decay level multiplier tuned so 120..240 nodes yield a vivid 3-tier hierarchy
  // (~7% on Layer 2, ~26% on Layer 1, 100% on Layer 0).
  const mL = 1 / Math.log(3.6);
  const nodeLayers = new Array<number>(n).fill(0);

  for (let i = 0; i < n; i++) {
    const u = Math.max(1e-7, rng());
    const lvl = Math.min(maxLayers - 1, Math.floor(-Math.log(u) * mL));
    nodeLayers[i] = lvl;
  }

  // Guarantee at least 1 hub node per cluster reaches Layer 2 so the top express highway spans all 6 regions
  const perCluster = Math.floor(n / CLUSTERS.length);
  for (let c = 0; c < CLUSTERS.length; c++) {
    const start = c * perCluster;
    const end = Math.min(n, start + perCluster);
    let hasL2 = false;
    for (let i = start; i < end; i++) {
      if (nodeLayers[i] === maxLayers - 1) {
        hasL2 = true;
        break;
      }
    }
    if (!hasL2 && start < n) {
      nodeLayers[start + (c % Math.max(1, perCluster))] = maxLayers - 1;
    }
  }

  const neighbors: number[][][] = Array.from({ length: maxLayers }, () =>
    Array.from({ length: n }, () => []),
  );

  // Pick a deterministic Layer-2 entry point in Culinary (cluster 4) so default queries traverse across space
  let entryPointId = 0;
  for (let i = 0; i < n; i++) {
    if (nodeLayers[i] === maxLayers - 1 && docs[i].clusterId === 4) {
      entryPointId = i;
      break;
    }
  }

  // Insertion order: start with entry point, then deterministically shuffled rest
  const insertOrder = Array.from({ length: n }, (_, i) => i).filter((i) => i !== entryPointId);
  for (let i = insertOrder.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [insertOrder[i], insertOrder[j]] = [insertOrder[j], insertOrder[i]];
  }

  let currentTopLayer = nodeLayers[entryPointId];

  for (const nodeId of insertOrder) {
    const targetLayer = nodeLayers[nodeId];
    const queryVec = docs[nodeId].vec;
    let currId = entryPointId;
    let currDist = cosineDistance(queryVec, docs[currId].vec);

    // Phase 1: Greedy descent on layers strictly above targetLayer
    for (let l = currentTopLayer; l > targetLayer; l--) {
      let improved = true;
      while (improved) {
        improved = false;
        for (const nbrId of neighbors[l][currId]) {
          const d = cosineDistance(queryVec, docs[nbrId].vec);
          if (d < currDist) {
            currDist = d;
            currId = nbrId;
            improved = true;
          }
        }
      }
    }

    // Phase 2: Beam search & bidirectional connection on layers targetLayer .. 0
    for (let l = Math.min(targetLayer, currentTopLayer); l >= 0; l--) {
      const candidates = searchLayerInternal(docs, neighbors[l], queryVec, currId, efConstruction);
      const maxLinks = l === 0 ? M * 2 : M;
      const chosen = selectNeighborsHeuristic(docs, candidates, maxLinks);

      neighbors[l][nodeId] = [...chosen];

      for (const nbrId of chosen) {
        if (!neighbors[l][nbrId].includes(nodeId)) {
          neighbors[l][nbrId].push(nodeId);
        }
        if (neighbors[l][nbrId].length > maxLinks) {
          const nbrVec = docs[nbrId].vec;
          const nbrCands = neighbors[l][nbrId].map((otherId) => ({
            id: otherId,
            dist: cosineDistance(nbrVec, docs[otherId].vec),
          }));
          neighbors[l][nbrId] = selectNeighborsHeuristic(docs, nbrCands, maxLinks);
        }
      }

      if (candidates.length > 0) {
        currId = candidates[0].id;
      }
    }

    if (targetLayer > currentTopLayer) {
      currentTopLayer = targetLayer;
      entryPointId = nodeId;
    }
  }

  // Ensure every node on Layer 2 / Layer 1 has at least 1 link on its layer if other nodes exist there
  const layerNodes: number[][] = Array.from({ length: maxLayers }, (_, l) => {
    const ids: number[] = [];
    for (let i = 0; i < n; i++) {
      if (nodeLayers[i] >= l) ids.push(i);
    }
    return ids;
  });

  for (let l = 1; l < maxLayers; l++) {
    const nodesOnL = layerNodes[l];
    for (const id of nodesOnL) {
      if (neighbors[l][id].length === 0 && nodesOnL.length > 1) {
        let bestId = -1;
        let bestD = Infinity;
        for (const other of nodesOnL) {
          if (other === id) continue;
          const d = cosineDistance(docs[id].vec, docs[other].vec);
          if (d < bestD) {
            bestD = d;
            bestId = other;
          }
        }
        if (bestId >= 0) {
          neighbors[l][id].push(bestId);
          if (!neighbors[l][bestId].includes(id)) {
            neighbors[l][bestId].push(id);
          }
        }
      }
    }
  }

  let totalUndirectedEdges = 0;
  let totalL0Degree = 0;
  for (let l = 0; l < maxLayers; l++) {
    for (let i = 0; i < n; i++) {
      totalUndirectedEdges += neighbors[l][i].length;
      if (l === 0) totalL0Degree += neighbors[l][i].length;
    }
  }

  return {
    docs,
    params: { M, efConstruction, maxLayers, seed },
    entryPointId,
    topLayer: currentTopLayer,
    nodeLayers,
    neighbors,
    layerNodes,
    totalEdges: Math.round(totalUndirectedEdges / 2),
    avgDegreeL0: Number((totalL0Degree / n).toFixed(1)),
  };
}

/**
 * Executes a real HNSW query (greedy descent on Layers 2..1, beam search of width efSearch on Layer 0)
 * and records every step, evaluated neighbor, hop, vertical descent, and exact Recall@K.
 */
export function searchHnsw(
  index: HnswIndex,
  queryVec: readonly number[],
  options: { efSearch: number; k?: number },
): HnswSearchResult {
  const k = options.k ?? 5;
  const efSearch = Math.max(1, options.efSearch);
  const { docs, neighbors, entryPointId, topLayer } = index;

  // Ground truth exact Top-K for honest Recall@K measurement
  const flatTruth = searchFlat(docs, queryVec, k);
  const trueTopKSet = new Set(flatTruth.matches.map((m) => m.docId));

  // Track unique vector distance evaluations (realistic caching: never double-count same vector)
  const distCache = new Map<number, number>();
  const getDist = (id: number): number => {
    const cached = distCache.get(id);
    if (cached !== undefined) return cached;
    const d = cosineDistance(queryVec, docs[id].vec);
    distCache.set(id, d);
    return d;
  };

  const steps: HnswTraceStep[] = [];
  const visitedSets = Array.from({ length: index.params.maxLayers }, () => new Set<number>());
  const pathEdges: {
    fromId: number;
    toId: number;
    fromLayer: number;
    toLayer: number;
    kind: 'hop' | 'descend' | 'beam';
    stepIndex: number;
  }[] = [];

  let currId = entryPointId;
  let currDist = getDist(currId);
  visitedSets[topLayer].add(currId);

  steps.push({
    index: 0,
    kind: 'entry',
    layer: topLayer,
    fromNodeId: null,
    nodeId: currId,
    evaluatedIds: [currId],
    acceptedIds: [currId],
    cumulativeDistChecks: distCache.size,
    currentBestId: currId,
    currentBestSim: 1 - currDist,
    summary: `Enter Layer ${topLayer} express highway at "${docs[currId].title}" (cosine ${(1 - currDist).toFixed(2)}).`,
  });

  let hopCount = 0;

  // Greedy descent on upper layers (Layer 2 -> Layer 1)
  for (let l = topLayer; l >= 1; l--) {
    let improved = true;
    while (improved) {
      improved = false;
      const evaluated: number[] = [];
      let bestNbr = -1;
      let bestNbrDist = currDist;

      for (const nbrId of neighbors[l][currId]) {
        const d = getDist(nbrId);
        evaluated.push(nbrId);
        visitedSets[l].add(nbrId);
        if (d < bestNbrDist) {
          bestNbrDist = d;
          bestNbr = nbrId;
        }
      }

      if (bestNbr !== -1) {
        const prevId = currId;
        currId = bestNbr;
        currDist = bestNbrDist;
        improved = true;
        hopCount++;

        const stepIdx = steps.length;
        pathEdges.push({
          fromId: prevId,
          toId: currId,
          fromLayer: l,
          toLayer: l,
          kind: 'hop',
          stepIndex: stepIdx,
        });

        steps.push({
          index: stepIdx,
          kind: 'greedy-hop',
          layer: l,
          fromNodeId: prevId,
          nodeId: currId,
          evaluatedIds: evaluated,
          acceptedIds: [currId],
          cumulativeDistChecks: distCache.size,
          currentBestId: currId,
          currentBestSim: 1 - currDist,
          summary: `Layer ${l} greedy hop to "${docs[currId].title}" (cosine ${(1 - currDist).toFixed(2)}, ${distCache.size} checks).`,
        });
      }
    }

    // Vertical descent to layer l - 1
    const nextLayer = l - 1;
    visitedSets[nextLayer].add(currId);
    const stepIdx = steps.length;
    pathEdges.push({
      fromId: currId,
      toId: currId,
      fromLayer: l,
      toLayer: nextLayer,
      kind: 'descend',
      stepIndex: stepIdx,
    });
    steps.push({
      index: stepIdx,
      kind: 'descend',
      layer: nextLayer,
      fromNodeId: currId,
      nodeId: currId,
      evaluatedIds: [],
      acceptedIds: [currId],
      cumulativeDistChecks: distCache.size,
      currentBestId: currId,
      currentBestSim: 1 - currDist,
      summary: `Local minimum on Layer ${l}. Drop vertically via "${docs[currId].title}" down to Layer ${nextLayer}.`,
    });
  }

  // Layer 0 Beam Search with width efSearch
  const visitedL0 = new Set<number>([currId]);
  const candidates: { id: number; dist: number }[] = [{ id: currId, dist: currDist }];
  const results: { id: number; dist: number }[] = [{ id: currId, dist: currDist }];

  while (candidates.length > 0) {
    candidates.sort((a, b) => a.dist - b.dist);
    const current = candidates.shift()!;
    results.sort((a, b) => a.dist - b.dist);

    if (results.length >= efSearch && current.dist > results[results.length - 1].dist) {
      break;
    }

    const evaluated: number[] = [];
    const accepted: number[] = [];

    for (const nbrId of neighbors[0][current.id]) {
      if (visitedL0.has(nbrId)) continue;
      visitedL0.add(nbrId);
      visitedSets[0].add(nbrId);
      const d = getDist(nbrId);
      evaluated.push(nbrId);

      if (results.length < efSearch || d < results[results.length - 1].dist) {
        candidates.push({ id: nbrId, dist: d });
        results.push({ id: nbrId, dist: d });
        accepted.push(nbrId);
        if (results.length > efSearch) {
          results.sort((a, b) => a.dist - b.dist);
          results.pop();
        }
      }
    }

    if (evaluated.length > 0) {
      results.sort((a, b) => a.dist - b.dist);
      const stepIdx = steps.length;
      for (const accId of accepted) {
        pathEdges.push({
          fromId: current.id,
          toId: accId,
          fromLayer: 0,
          toLayer: 0,
          kind: 'beam',
          stepIndex: stepIdx,
        });
      }
      hopCount++;
      steps.push({
        index: stepIdx,
        kind: 'beam-expand',
        layer: 0,
        fromNodeId: current.id,
        nodeId: current.id,
        evaluatedIds: evaluated,
        acceptedIds: accepted,
        cumulativeDistChecks: distCache.size,
        currentBestId: results[0].id,
        currentBestSim: 1 - results[0].dist,
        summary: `Layer 0 beam expands "${docs[current.id].title}": checked ${evaluated.length} neighbors, kept ${accepted.length} in efSearch=${efSearch} queue.`,
      });
    }
  }

  // Collect final Top-K from all nodes discovered during traversal (ordered by distance)
  const discovered = Array.from(distCache.entries())
    .map(([id, dist]) => ({ id, dist }))
    .sort((a, b) => a.dist - b.dist);
  const topK = discovered.slice(0, k);
  const matches: SearchMatch[] = topK.map((r) => ({
    docId: r.id,
    similarity: 1 - r.dist,
    distance: r.dist,
    isTrueTopK: trueTopKSet.has(r.id),
  }));

  const hits = matches.filter((m) => m.isTrueTopK).length;
  const recallAtK = Math.round((hits / k) * 100);

  steps.push({
    index: steps.length,
    kind: 'complete',
    layer: 0,
    fromNodeId: null,
    nodeId: matches[0]?.docId ?? currId,
    evaluatedIds: [],
    acceptedIds: matches.map((m) => m.docId),
    cumulativeDistChecks: distCache.size,
    currentBestId: matches[0]?.docId ?? currId,
    currentBestSim: matches[0]?.similarity ?? 1 - currDist,
    summary: `Finished with ${distCache.size} / ${docs.length} distance checks (${(docs.length / Math.max(1, distCache.size)).toFixed(1)}x faster than flat scan) and ${recallAtK}% Recall@${k}.`,
  });

  return {
    steps,
    visitedByLayer: visitedSets.map((s) => Array.from(s)),
    pathEdges,
    matches,
    distanceChecks: distCache.size,
    recallAtK,
    hopCount,
    trueTopKIds: flatTruth.matches.map((m) => m.docId),
  };
}

// ─── Real IVF (Inverted File Index) K-Means Voronoi Engine ───────────────────

export function buildIvfIndex(
  docs: readonly VectorDoc[],
  nlist = 8,
  seed = 7731,
): IvfIndex {
  const rng = mulberry32(seed);
  const n = docs.length;
  const k = Math.max(2, Math.min(nlist, n));

  // K-Means++ deterministic initialization
  const centroidVecs: number[][] = [];
  const firstIdx = Math.floor(rng() * n);
  centroidVecs.push([...docs[firstIdx].vec]);

  while (centroidVecs.length < k) {
    const dists = docs.map((d) => {
      let minD = Infinity;
      for (const c of centroidVecs) {
        const dist = cosineDistance(d.vec, c);
        if (dist < minD) minD = dist;
      }
      return minD * minD;
    });
    const sum = dists.reduce((acc, v) => acc + v, 0) || 1;
    let pick = rng() * sum;
    let chosen = 0;
    for (let i = 0; i < n; i++) {
      pick -= dists[i];
      if (pick <= 0) {
        chosen = i;
        break;
      }
    }
    centroidVecs.push([...docs[chosen].vec]);
  }

  const assignments = new Array<number>(n).fill(0);

  // 12 Lloyd iterations
  for (let iter = 0; iter < 12; iter++) {
    let changed = false;
    for (let i = 0; i < n; i++) {
      let bestC = 0;
      let bestD = Infinity;
      for (let c = 0; c < k; c++) {
        const d = cosineDistance(docs[i].vec, centroidVecs[c]);
        if (d < bestD) {
          bestD = d;
          bestC = c;
        }
      }
      if (assignments[i] !== bestC) {
        assignments[i] = bestC;
        changed = true;
      }
    }
    if (!changed && iter > 2) break;

    for (let c = 0; c < k; c++) {
      const sumVec = new Array<number>(16).fill(0);
      let count = 0;
      for (let i = 0; i < n; i++) {
        if (assignments[i] === c) {
          for (let d = 0; d < 16; d++) sumVec[d] += docs[i].vec[d];
          count++;
        }
      }
      if (count > 0) {
        centroidVecs[c] = normalize(sumVec);
      }
    }
  }

  const centroids = Array.from({ length: k }, (_, c) => {
    const docIds: number[] = [];
    let sumX = 0;
    let sumZ = 0;
    for (let i = 0; i < n; i++) {
      if (assignments[i] === c) {
        docIds.push(i);
        sumX += docs[i].x;
        sumZ += docs[i].z;
      }
    }
    const count = Math.max(1, docIds.length);
    return {
      id: c,
      x: Number((sumX / count).toFixed(3)),
      z: Number((sumZ / count).toFixed(3)),
      vec: centroidVecs[c],
      docIds,
    };
  });

  return {
    nlist: k,
    centroids,
    docToCentroid: assignments,
  };
}

export function searchIvf(
  ivf: IvfIndex,
  docs: readonly VectorDoc[],
  queryVec: readonly number[],
  options: { nprobe: number; k?: number },
): IvfSearchResult {
  const k = options.k ?? 5;
  const nprobe = Math.max(1, Math.min(ivf.nlist, options.nprobe));

  const flatTruth = searchFlat(docs, queryVec, k);
  const trueTopKSet = new Set(flatTruth.matches.map((m) => m.docId));

  // Step 1: Score all nlist centroids
  const scoredCentroids = ivf.centroids.map((c) => ({
    id: c.id,
    dist: cosineDistance(queryVec, c.vec),
  }));
  scoredCentroids.sort((a, b) => a.dist - b.dist);

  const probedCentroidIds = scoredCentroids.slice(0, nprobe).map((c) => c.id);
  const prunedCentroidIds = scoredCentroids.slice(nprobe).map((c) => c.id);

  // Step 2: Exhaustively scan only vectors inside probed Voronoi cells
  const scannedDocIds: number[] = [];
  const scoredDocs: { docId: number; similarity: number; distance: number }[] = [];

  for (const cid of probedCentroidIds) {
    for (const docId of ivf.centroids[cid].docIds) {
      scannedDocIds.push(docId);
      const sim = cosineSimilarity(queryVec, docs[docId].vec);
      scoredDocs.push({ docId, similarity: sim, distance: 1 - sim });
    }
  }

  scoredDocs.sort((a, b) => a.distance - b.distance);
  const matches: SearchMatch[] = scoredDocs.slice(0, k).map((item) => ({
    ...item,
    isTrueTopK: trueTopKSet.has(item.docId),
  }));

  const returnedIds = new Set(matches.map((m) => m.docId));
  const boundaryMissIds = flatTruth.matches
    .map((m) => m.docId)
    .filter((id) => !returnedIds.has(id));

  const hits = matches.filter((m) => m.isTrueTopK).length;
  const recallAtK = Math.round((hits / k) * 100);
  const centroidChecks = ivf.nlist;
  const docChecks = scannedDocIds.length;

  return {
    probedCentroidIds,
    prunedCentroidIds,
    scannedDocIds,
    matches,
    centroidChecks,
    docChecks,
    distanceChecks: centroidChecks + docChecks,
    recallAtK,
    boundaryMissIds,
  };
}

// ─── Real Product Quantization (PQ) Engine ───────────────────────────────────

export function trainProductQuantizer(
  docs: readonly VectorDoc[],
  subspaces = 4,
  kStar = 16,
  seed = 5150,
): PqModel {
  const rng = mulberry32(seed);
  const dim = docs[0].vec.length;
  const subDim = Math.floor(dim / subspaces);
  const n = docs.length;

  const codebooks: number[][][] = [];
  const codes: number[][] = Array.from({ length: n }, () => new Array<number>(subspaces).fill(0));

  for (let m = 0; m < subspaces; m++) {
    const offset = m * subDim;
    const subVecs = docs.map((d) => d.vec.slice(offset, offset + subDim));

    // Initialize kStar centroids deterministically from distinct data samples
    const centroids: number[][] = [];
    const used = new Set<number>();
    while (centroids.length < kStar) {
      const idx = Math.floor(rng() * n);
      if (used.has(idx) && used.size < n) continue;
      used.add(idx);
      centroids.push([...subVecs[idx]]);
    }

    const assign = new Array<number>(n).fill(0);
    for (let iter = 0; iter < 10; iter++) {
      for (let i = 0; i < n; i++) {
        let bestC = 0;
        let bestD = Infinity;
        for (let c = 0; c < kStar; c++) {
          const d = l2Squared(subVecs[i], centroids[c]);
          if (d < bestD) {
            bestD = d;
            bestC = c;
          }
        }
        assign[i] = bestC;
      }

      for (let c = 0; c < kStar; c++) {
        const sum = new Array<number>(subDim).fill(0);
        let cnt = 0;
        for (let i = 0; i < n; i++) {
          if (assign[i] === c) {
            for (let d = 0; d < subDim; d++) sum[d] += subVecs[i][d];
            cnt++;
          }
        }
        if (cnt > 0) {
          for (let d = 0; d < subDim; d++) centroids[c][d] = sum[d] / cnt;
        }
      }
    }

    codebooks.push(centroids);
    for (let i = 0; i < n; i++) {
      codes[i][m] = assign[i];
    }
  }

  // Compute average L2 reconstruction error
  let totalErr = 0;
  for (let i = 0; i < n; i++) {
    let sqErr = 0;
    for (let m = 0; m < subspaces; m++) {
      const offset = m * subDim;
      const cent = codebooks[m][codes[i][m]];
      for (let d = 0; d < subDim; d++) {
        const diff = docs[i].vec[offset + d] - cent[d];
        sqErr += diff * diff;
      }
    }
    totalErr += Math.sqrt(sqErr);
  }

  return {
    dim,
    subspaces,
    subDim,
    kStar,
    codebooks,
    codes,
    avgReconstructionError: Number((totalErr / n).toFixed(4)),
  };
}

export function evaluatePqQuery(
  pq: PqModel,
  docs: readonly VectorDoc[],
  queryVec: readonly number[],
  k = 5,
  oversampleFactor = 4,
): PqQueryEvaluation {
  const flatTruth = searchFlat(docs, queryVec, k);
  const trueTopKSet = new Set(flatTruth.matches.map((m) => m.docId));

  // Slice query into m subvectors and build m x kStar ADC distance lookup table
  const querySubvectors: number[][] = [];
  const lookupTable: number[][] = [];

  for (let m = 0; m < pq.subspaces; m++) {
    const offset = m * pq.subDim;
    const qSub = queryVec.slice(offset, offset + pq.subDim);
    querySubvectors.push(qSub);

    const row = new Array<number>(pq.kStar);
    for (let c = 0; c < pq.kStar; c++) {
      row[c] = l2Squared(qSub, pq.codebooks[m][c]);
    }
    lookupTable.push(row);
  }

  // Asymmetric Distance Computation (ADC): sum m table lookups per document
  const adcScored = docs.map((d) => {
    const code = pq.codes[d.id];
    let adcDistSq = 0;
    for (let m = 0; m < pq.subspaces; m++) {
      adcDistSq += lookupTable[m][code[m]];
    }
    // For unit vectors, ||q - x||^2 = 2 * (1 - cos(q, x)), so cos ~ 1 - distSq / 2
    const approxSim = Math.max(-1, Math.min(1, 1 - adcDistSq / 2));
    return {
      docId: d.id,
      adcDistSq,
      similarity: approxSim,
      distance: 1 - approxSim,
    };
  });

  adcScored.sort((a, b) => a.adcDistSq - b.adcDistSq);

  const pqMatches: SearchMatch[] = adcScored.slice(0, k).map((item) => ({
    docId: item.docId,
    similarity: item.similarity,
    distance: item.distance,
    isTrueTopK: trueTopKSet.has(item.docId),
  }));

  // Oversample top-(k * oversampleFactor) PQ candidates and rerank with exact float32 vectors
  const shortlist = adcScored.slice(0, Math.min(docs.length, k * oversampleFactor));
  const reranked = shortlist
    .map((item) => {
      const exactSim = cosineSimilarity(queryVec, docs[item.docId].vec);
      return {
        docId: item.docId,
        similarity: exactSim,
        distance: 1 - exactSim,
        isTrueTopK: trueTopKSet.has(item.docId),
      };
    })
    .sort((a, b) => a.distance - b.distance)
    .slice(0, k);

  const recallPq = Math.round(
    (pqMatches.filter((m) => m.isTrueTopK).length / k) * 100,
  );
  const recallReranked = Math.round(
    (reranked.filter((m) => m.isTrueTopK).length / k) * 100,
  );

  const sampleDocId = flatTruth.matches[0].docId;
  const sampleCodes = pq.codes[sampleDocId];
  let sampleAdcSq = 0;
  for (let m = 0; m < pq.subspaces; m++) {
    sampleAdcSq += lookupTable[m][sampleCodes[m]];
  }
  const sampleExactDist = Math.sqrt(l2Squared(queryVec, docs[sampleDocId].vec));
  const sampleAdcDist = Math.sqrt(sampleAdcSq);

  return {
    querySubvectors,
    lookupTable,
    pqMatches,
    rerankedMatches: reranked,
    recallPq,
    recallReranked,
    sampleDocId,
    sampleCodes,
    sampleExactDist: Number(sampleExactDist.toFixed(3)),
    sampleAdcDist: Number(sampleAdcDist.toFixed(3)),
  };
}

// ─── Pareto Benchmark Sweep & Production Scale Math ──────────────────────────

export function runRecallLatencySweep(
  docs: readonly VectorDoc[],
  queries: readonly PresetQuery[],
  M = 4,
  efConstruction = 20,
  nlist = 12,
  k = 5,
): ParetoPoint[] {
  const hnsw = buildHnswIndex(docs, { M, efConstruction });
  const ivf = buildIvfIndex(docs, nlist);
  const points: ParetoPoint[] = [];

  const efValues = [1, 2, 4, 8, 14, 24, 38];
  for (const ef of efValues) {
    let sumChecks = 0;
    let sumRecall = 0;
    for (const q of queries) {
      const res = searchHnsw(hnsw, q.vec, { efSearch: ef, k });
      sumChecks += res.distanceChecks;
      sumRecall += res.recallAtK;
    }
    const avgChecks = sumChecks / queries.length;
    points.push({
      method: 'hnsw',
      paramLabel: `efSearch=${ef}`,
      paramValue: ef,
      avgDistChecks: Number(avgChecks.toFixed(1)),
      avgRecall: Math.round(sumRecall / queries.length),
      speedup: Number((docs.length / Math.max(1, avgChecks)).toFixed(1)),
    });
  }

  const nprobeValues = [1, 2, 3, 4, 6, 8];
  for (const np of nprobeValues) {
    let sumChecks = 0;
    let sumRecall = 0;
    for (const q of queries) {
      const res = searchIvf(ivf, docs, q.vec, { nprobe: np, k });
      sumChecks += res.distanceChecks;
      sumRecall += res.recallAtK;
    }
    const avgChecks = sumChecks / queries.length;
    points.push({
      method: 'ivf',
      paramLabel: `nprobe=${np}`,
      paramValue: np,
      avgDistChecks: Number(avgChecks.toFixed(1)),
      avgRecall: Math.round(sumRecall / queries.length),
      speedup: Number((docs.length / Math.max(1, avgChecks)).toFixed(1)),
    });
  }

  points.push({
    method: 'flat',
    paramLabel: 'Exact Flat',
    paramValue: docs.length,
    avgDistChecks: docs.length,
    avgRecall: 100,
    speedup: 1,
  });

  return points;
}

/**
 * Estimates production memory (GB) and per-query distance evaluations at arbitrary dataset scale N
 * for float32 1,536-dim embeddings (standard OpenAI / modern dense embedding width).
 */
export function estimateProductionScale(
  numVectors: number,
  dim = 1536,
  M = 16,
  efSearch = 64,
  nprobe = 16,
  pqSubspaces = 48,
) {
  const bytesPerFloat = 4;
  const rawVectorBytes = dim * bytesPerFloat; // 6,144 B
  // HNSW graph overhead: ~2 * M * 4 bytes (L0) + ~M * 4 bytes upper avg ~ 10 * M bytes
  const hnswGraphBytes = Math.round(M * 10);
  const hnswRamGB = (numVectors * (rawVectorBytes + hnswGraphBytes)) / 1e9;
  const flatRamGB = (numVectors * rawVectorBytes) / 1e9;
  const ivfPqRamGB = (numVectors * (pqSubspaces + 8)) / 1e9; // pqSubspaces bytes + 8B ID/offset
  const hnswSq8RamGB = (numVectors * (dim + hnswGraphBytes)) / 1e9;

  // Approximate distance computations per query
  const nlist = Math.max(64, Math.round(Math.sqrt(numVectors)));
  const flatChecks = numVectors;
  const ivfChecks = Math.round(nlist + (numVectors / nlist) * nprobe);
  // Empirical HNSW scaling: O(M * log(N)) greedy + efSearch * M beam evaluations
  const hnswChecks = Math.min(
    numVectors,
    Math.round(M * Math.log2(Math.max(4, numVectors)) * 2.1 + efSearch * (M * 0.45)),
  );

  // Latency estimate assuming ~120 ns per SIMD AVX-512 1536D dot product
  const nsPerDot = 120;
  const flatMs = (flatChecks * nsPerDot) / 1e6;
  const ivfMs = (ivfChecks * nsPerDot) / 1e6;
  const hnswMs = (hnswChecks * nsPerDot) / 1e6;

  return {
    flatRamGB,
    hnswRamGB,
    hnswSq8RamGB,
    ivfPqRamGB,
    flatChecks,
    ivfChecks,
    hnswChecks,
    flatMs,
    ivfMs,
    hnswMs,
    compressionRatioPq: Math.round(rawVectorBytes / pqSubspaces),
  };
}
