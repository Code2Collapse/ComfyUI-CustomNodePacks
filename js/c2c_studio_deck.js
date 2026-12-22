/** L9.526 lazy stub — loads js/lib/c2c_studio_deck.mjs on first C2C / MEC node. */
import { registerLazyNodeExtension } from "./lazy/_lazy_node.mjs";
const EXPLICIT = new Set(['AlphaDespillEdgeProC2C', 'AudioReverserMEC', 'C2C_ClusterStatus', 'C2C_FreqEnergyCFG', 'ColorMatchC2C', 'ConditionalSwitchMEC', 'ControlAOVC2C', 'FaceCropProC2C', 'FaceStitchProC2C', 'FlowDiTProTunerC2C', 'FluidShotEncoderMEC', 'FrequencyCombineMEC', 'IdentityLockMEC', 'ImageBatchSliceMEC', 'ImageStatsProbeMEC', 'KeepDetailC2C', 'LatentMaskOpsC2C', 'LocateAnythingGroundingMEC', 'MECFaceFixer', 'MaskCombineMEC', 'MaskCompositeAdvanced', 'MaskFailureExplainerMEC', 'MaskMath', 'MaskPreviewOverlay', 'OlmHistogramScopeC2C', 'OlmImageAdjustC2C', 'OlmLUTProC2C', 'OpticalDefocusProC2C', 'OpticalFlowMEC', 'OpticalLensDistortC2C', 'PARDesqueezeMEC', 'PARResqueezeMEC', 'ProPainterMEC', 'PromptLibraryC2C', 'SAMModelLoaderMEC', 'SectionalSplitMaskMEC', 'SegmentC2C', 'SemanticSegmentMEC', 'TextTemplateMEC', 'TilePlanMEC', 'VAEMergeMEC', 'VFXAnatomyAlignGuideC2C', 'VFXBeautySkinPrepC2C', 'VFXCleanPlateProC2C', 'VFXElementCompositeProC2C', 'VFXElementReplacePrepC2C', 'VFXLookDevFinishC2C', 'VFXMergeProC2C', 'VideoStabilizerMEC']);
function isC2CNode(nodeData) {
    const nm = nodeData?.name;
    if (!nm) return false;
    if (EXPLICIT.has(nm)) return true;
    if (nm.startsWith("Obsidian") || nm.startsWith("C3D_")) return false;
    const mod = nodeData?.python_module || "";
    if (mod.includes("ObsidianImage") || mod.includes("3d-Crazy-Exp")) return false;
    if (nm.endsWith("C2C") || nm.endsWith("MEC")) return true;
    if (mod.includes("CustomNodePacks") || mod.includes("MiniMax-H3-Suite")) return true;
    const cat = nodeData?.category || "";
    return /^(C2C|MEC|🐺|Olm|VFX)/i.test(cat);
}
registerLazyNodeExtension({ name: "C2C.StudioDeck", match: isC2CNode, load: () => import("./lazy/c2c_studio_deck.mjs") });
