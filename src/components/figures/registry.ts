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
import MeanMedianDivergenceFigure from './MeanMedianDivergenceFigure';
import BoxPlotConstructionFigure from './BoxPlotConstructionFigure';
import DataQualityTypesFigure from './DataQualityTypesFigure';
import RegressionOutlierCorruptionFigure from './RegressionOutlierCorruptionFigure';
import FeatureVectorTableFigure from './FeatureVectorTableFigure';
import FeatureSpaceGenreClustersFigure from './FeatureSpaceGenreClustersFigure';
import FeatureChoiceContrastFigure from './FeatureChoiceContrastFigure';
import IntegerEncodingNumberLineFigure from './IntegerEncodingNumberLineFigure';
import OneHotEncodingTableFigure from './OneHotEncodingTableFigure';
import FeatureRangeComparisonFigure from './FeatureRangeComparisonFigure';
import RawVsScaledScatterFigure from './RawVsScaledScatterFigure';
import ScalerLeakagePipelineFigure from './ScalerLeakagePipelineFigure';
import CurseVolumeCollapseFigure from './CurseVolumeCollapseFigure';
import CurseShellFractionFigure from './CurseShellFractionFigure';
import CurseDistanceRatioFigure from './CurseDistanceRatioFigure';
import CurseSparsityGridFigure from './CurseSparsityGridFigure';
import CorrelationEllipseFigure from './CorrelationEllipseFigure';
import CorrelationMatrixFigure from './CorrelationMatrixFigure';
import RedundancyDiagramFigure from './RedundancyDiagramFigure';
import PCAVarianceDirectionFigure from './PCAVarianceDirectionFigure';
import PCAScreePlotFigure from './PCAScreePlotFigure';
import PCAProjectionFigure from './PCAProjectionFigure';
import PCAvsMethodsFigure from './PCAvsMethodsFigure';
import TSNEPerplexityFigure from './TSNEPerplexityFigure';
import LDAvsUMAPFigure from './LDAvsUMAPFigure';
import SplitPipelineFigure from './SplitPipelineFigure';
import LeakageDiagramFigure from './LeakageDiagramFigure';
import LearningCurveFigure from './LearningCurveFigure';
import KFoldDiagramFigure from './KFoldDiagramFigure';
import StratifiedFoldFigure from './StratifiedFoldFigure';
import CVComparisonFigure from './CVComparisonFigure';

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
  'mean-median-divergence':          MeanMedianDivergenceFigure,
  'box-plot-construction':           BoxPlotConstructionFigure,
  'data-quality-types':              DataQualityTypesFigure,
  'regression-outlier-corruption':   RegressionOutlierCorruptionFigure,
  'feature-vector-table':            FeatureVectorTableFigure,
  'feature-space-genre-clusters':    FeatureSpaceGenreClustersFigure,
  'feature-choice-contrast':         FeatureChoiceContrastFigure,
  'integer-encoding-number-line':    IntegerEncodingNumberLineFigure,
  'one-hot-encoding-table':          OneHotEncodingTableFigure,
  'feature-range-comparison':        FeatureRangeComparisonFigure,
  'raw-vs-scaled-scatter':           RawVsScaledScatterFigure,
  'scaler-leakage-pipeline':         ScalerLeakagePipelineFigure,
  'curse-volume-collapse':           CurseVolumeCollapseFigure,
  'curse-shell-fraction':            CurseShellFractionFigure,
  'curse-distance-ratio':            CurseDistanceRatioFigure,
  'curse-sparsity-grid':             CurseSparsityGridFigure,
  'correlation-ellipse':             CorrelationEllipseFigure,
  'correlation-matrix':              CorrelationMatrixFigure,
  'redundancy-diagram':              RedundancyDiagramFigure,
  'pca-variance-direction':          PCAVarianceDirectionFigure,
  'pca-scree-plot':                  PCAScreePlotFigure,
  'pca-projection':                  PCAProjectionFigure,
  'pca-vs-methods':                  PCAvsMethodsFigure,
  'tsne-perplexity':                 TSNEPerplexityFigure,
  'lda-vs-umap':                     LDAvsUMAPFigure,
  'split-pipeline':                  SplitPipelineFigure,
  'leakage-diagram':                 LeakageDiagramFigure,
  'learning-curve':                  LearningCurveFigure,
  'kfold-diagram':                   KFoldDiagramFigure,
  'stratified-fold':                 StratifiedFoldFigure,
  'cv-comparison':                   CVComparisonFigure,
};
