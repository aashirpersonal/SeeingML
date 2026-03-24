import type { SketchFactory } from '../P5Figure';
import EuclideanDistanceSketch from './EuclideanDistanceSketch';
import ManhattanDistanceSketch from './ManhattanDistanceSketch';
import CosineSimilaritySketch from './CosineSimilaritySketch';

export const sketchRegistry: Record<string, SketchFactory> = {
  'euclidean-distance': EuclideanDistanceSketch,
  'manhattan-distance': ManhattanDistanceSketch,
  'cosine-similarity': CosineSimilaritySketch,
};
