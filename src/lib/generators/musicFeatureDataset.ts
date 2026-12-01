// Music feature dataset generator for the Feature Vectors and Normalisation chapters.
// Generates 120 songs across 4 genres (30 each): jazz, pop, classical, rock.
// Each song has 6 audio features with realistic distributions and one genre label.
// Used by ScatterBoundaryPlayground when 'xFeature' is present in values (music mode),
// and by the scaling mode playground when 'scalingMethod' is present.

export type MusicGenre = 'jazz' | 'pop' | 'classical' | 'rock';

export interface MusicPoint {
  energy: number;       // 0–1, intensity and activity
  acousticness: number; // 0–1, likelihood of acoustic instruments
  tempo: number;        // BPM, typically 60–180
  danceability: number; // 0–1, suitability for dancing
  loudness: number;     // dB, typically −28 to 0
  duration: number;     // seconds, typically 90–600
  label: MusicGenre;
}

// Mulberry32 PRNG — same algorithm used elsewhere in the project.
function mulberry32(seed: number): () => number {
  let s = seed;
  return function () {
    s |= 0;
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Box-Muller transform for N(0,1) samples.
function stdNormal(rand: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

// Genre parameter distributions — means and standard deviations from realistic audio data.
interface GenreParams {
  energyMu: number;       energySd: number;
  acousticnessMu: number; acousticnessSd: number;
  tempMu: number;         tempoSd: number;
  danceabilityMu: number; danceabilitySd: number;
  loudnessMu: number;     loudnessSd: number;
  durationMu: number;     durationSd: number;
}

const GENRE_PARAMS: Record<MusicGenre, GenreParams> = {
  jazz: {
    energyMu: 0.35,       energySd: 0.08,
    acousticnessMu: 0.75, acousticnessSd: 0.10,
    tempMu: 120,          tempoSd: 15,
    danceabilityMu: 0.55, danceabilitySd: 0.10,
    loudnessMu: -14,      loudnessSd: 3,
    durationMu: 240,      durationSd: 50,
  },
  classical: {
    energyMu: 0.25,       energySd: 0.07,
    acousticnessMu: 0.85, acousticnessSd: 0.08,
    tempMu: 100,          tempoSd: 20,
    danceabilityMu: 0.25, danceabilitySd: 0.08,
    loudnessMu: -18,      loudnessSd: 4,
    durationMu: 360,      durationSd: 90,
  },
  pop: {
    energyMu: 0.78,       energySd: 0.10,
    acousticnessMu: 0.12, acousticnessSd: 0.07,
    tempMu: 118,          tempoSd: 12,
    danceabilityMu: 0.72, danceabilitySd: 0.10,
    loudnessMu: -5,       loudnessSd: 2,
    durationMu: 210,      durationSd: 25,
  },
  rock: {
    energyMu: 0.82,       energySd: 0.09,
    acousticnessMu: 0.08, acousticnessSd: 0.05,
    tempMu: 130,          tempoSd: 15,
    danceabilityMu: 0.52, danceabilitySd: 0.10,
    loudnessMu: -7,       loudnessSd: 3,
    durationMu: 255,      durationSd: 45,
  },
};

const GENRES: MusicGenre[] = ['jazz', 'pop', 'classical', 'rock'];
const SONGS_PER_GENRE = 30;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function generateMusicFeatureDataset(seed = 42): MusicPoint[] {
  const rand = mulberry32(seed);
  const songs: MusicPoint[] = [];

  for (const genre of GENRES) {
    const p = GENRE_PARAMS[genre];
    for (let i = 0; i < SONGS_PER_GENRE; i++) {
      songs.push({
        energy:       clamp(p.energyMu       + stdNormal(rand) * p.energySd,       0, 1),
        acousticness: clamp(p.acousticnessMu + stdNormal(rand) * p.acousticnessSd, 0, 1),
        tempo:        clamp(p.tempMu         + stdNormal(rand) * p.tempoSd,        60, 200),
        danceability: clamp(p.danceabilityMu + stdNormal(rand) * p.danceabilitySd, 0, 1),
        loudness:     clamp(p.loudnessMu     + stdNormal(rand) * p.loudnessSd,    -40, 0),
        duration:     clamp(p.durationMu     + stdNormal(rand) * p.durationSd,     90, 600),
        label: genre,
      });
    }
  }

  return songs;
}
