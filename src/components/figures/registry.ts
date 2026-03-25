import type { ComponentType } from 'react';
import type { FigureComponentProps } from './types';
import DatasetTableWalkthroughFigure from './DatasetTableWalkthroughFigure';
import TableToScatterFigure from './TableToScatterFigure';
import ContinuousNumberLineFigure from './ContinuousNumberLineFigure';
import CategoricalVsContinuousFigure from './CategoricalVsContinuousFigure';
import EncodingBugVisualFigure from './EncodingBugVisualFigure';
import LogTransformFigure from './LogTransformFigure';
import PropertyEraBinningFigure from './PropertyEraBinningFigure';
import InteractionTermFigure from './InteractionTermFigure';
import EuclideanDistanceFigure from './EuclideanDistanceFigure';
import ManhattanDistanceFigure from './ManhattanDistanceFigure';
import CosineSimilarityFigure from './CosineSimilarityFigure';
import FeatureRedundancyFigure from './FeatureRedundancyFigure';
import FeatureSelectionTaxonomyFigure from './FeatureSelectionTaxonomyFigure';
import SecantToTangentFigure from './SecantToTangentFigure';
import CriticalPointsFigure from './CriticalPointsFigure';
import LossCurveDerivativeFigure from './LossCurveDerivativeFigure';
import ChainRuleNudgeFigure from './ChainRuleNudgeFigure';
import BackpropFlowFigure from './BackpropFlowFigure';
import VanishingGradientFigure from './VanishingGradientFigure';
import GradientContourMapFigure from './GradientContourMapFigure';
import GradientDescentStep2DFigure from './GradientDescentStep2DFigure';
import PartialDerivativeSliceFigure from './PartialDerivativeSliceFigure';
import VectorAsArrowFigure from './VectorAsArrowFigure';
import MagnitudeTriangleFigure from './MagnitudeTriangleFigure';
import ScalarVectorEmbeddingFigure from './ScalarVectorEmbeddingFigure';
import UnitVectorNormalisationFigure from './UnitVectorNormalisationFigure';
import VectorAdditionFigure from './VectorAdditionFigure';
import ScalarMultiplicationFigure from './ScalarMultiplicationFigure';
import DotProductSignFigure from './DotProductSignFigure';
import CosineScaleInvarianceFigure from './CosineScaleInvarianceFigure';
import BasisGridCollapseFigure from './BasisGridCollapseFigure';
import LinearCombinationDialsFigure from './LinearCombinationDialsFigure';
import BasisChangeCoordinatesFigure from './BasisChangeCoordinatesFigure';
import ColumnInterpretationFigure from './ColumnInterpretationFigure';
import MatrixVectorMultiplyFigure from './MatrixVectorMultiplyFigure';
import FourTransformsGalleryFigure from './FourTransformsGalleryFigure';
import CompositionStepsFigure from './CompositionStepsFigure';
import CompositionOrderFigure from './CompositionOrderFigure';
import LinearCollapseFigure from './LinearCollapseFigure';
import EigenvectorComparisonFigure from './EigenvectorComparisonFigure';
import PCADataCloudFigure from './PCADataCloudFigure';
import EigenvalueEffectsFigure from './EigenvalueEffectsFigure';
import NormalSigmaComparisonFigure from './NormalSigmaComparisonFigure';
import ExponentialRainfallFigure from './ExponentialRainfallFigure';
import NormalVsExponentialFigure from './NormalVsExponentialFigure';

export const figureRegistry: Record<string, ComponentType<FigureComponentProps>> = {
  'dataset-table-walkthrough':      DatasetTableWalkthroughFigure,
  'table-to-scatter':               TableToScatterFigure,
  'continuous-number-line':         ContinuousNumberLineFigure,
  'categorical-vs-continuous':      CategoricalVsContinuousFigure,
  'encoding-bug-visual':            EncodingBugVisualFigure,
  'log-transform':                  LogTransformFigure,
  'property-era-binning':           PropertyEraBinningFigure,
  'interaction-term':               InteractionTermFigure,
  'euclidean-distance':             EuclideanDistanceFigure,
  'manhattan-distance':             ManhattanDistanceFigure,
  'cosine-similarity':              CosineSimilarityFigure,
  'feature-redundancy-scatter':     FeatureRedundancyFigure,
  'feature-selection-taxonomy':     FeatureSelectionTaxonomyFigure,
  'secant-to-tangent':              SecantToTangentFigure,
  'critical-points-comparison':     CriticalPointsFigure,
  'loss-curve-derivative':          LossCurveDerivativeFigure,
  'chain-rule-nudge':               ChainRuleNudgeFigure,
  'backprop-flow':                  BackpropFlowFigure,
  'vanishing-gradient-depth':       VanishingGradientFigure,
  'gradient-contour-map':           GradientContourMapFigure,
  'gradient-descent-step-2d':       GradientDescentStep2DFigure,
  'partial-derivative-slice':       PartialDerivativeSliceFigure,
  'vector-as-arrow':                VectorAsArrowFigure,
  'magnitude-triangle':             MagnitudeTriangleFigure,
  'scalar-vector-embedding':        ScalarVectorEmbeddingFigure,
  'unit-vector-normalisation':      UnitVectorNormalisationFigure,
  'vector-addition-tip-to-tail':    VectorAdditionFigure,
  'scalar-multiplication':          ScalarMultiplicationFigure,
  'dot-product-sign':               DotProductSignFigure,
  'cosine-scale-invariance':        CosineScaleInvarianceFigure,
  'basis-grid-collapse':            BasisGridCollapseFigure,
  'linear-combination-dials':       LinearCombinationDialsFigure,
  'basis-change-coordinates':       BasisChangeCoordinatesFigure,
  'column-interpretation-transform': ColumnInterpretationFigure,
  'matrix-vector-multiply':          MatrixVectorMultiplyFigure,
  'four-transforms-gallery':         FourTransformsGalleryFigure,
  'composition-steps':               CompositionStepsFigure,
  'composition-order-matters':       CompositionOrderFigure,
  'linear-collapse':                 LinearCollapseFigure,
  'eigenvector-vs-non-eigenvector':  EigenvectorComparisonFigure,
  'pca-data-cloud':                  PCADataCloudFigure,
  'eigenvalue-effects':              EigenvalueEffectsFigure,
  'normal-sigma-comparison':         NormalSigmaComparisonFigure,
  'exponential-rainfall':            ExponentialRainfallFigure,
  'normal-vs-exponential':           NormalVsExponentialFigure,
};
