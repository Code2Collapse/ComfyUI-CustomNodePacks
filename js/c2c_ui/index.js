/**
 * c2c_ui/index.js — C2C shared UI framework barrel export.
 *
 * License: Apache-2.0
 */

export { ensureStyles } from "./theme.js";
export { wolfMark } from "../lazy/c2c_ui_wolf.mjs";
export {
    pillBar,
    actionRow,
    button,
    section,
    sliderRow,
    selectRow,
    colorRow,
    toggleRow,
    toolGrid,
    zoomBar,
    emptyState,
    stage,
    statusLine,
} from "./components.js";
export {
    isVueNodes,
    adaptiveCanvasOnly,
    onRendererChange,
    onZoomChange,
    installResizeFloor,
    measureRootContent,
    canvasBackingScale,
    installZoomRepaint,
    keepShownHeight,
} from "./nodes2.js";
export { lineChart, niceTicks, nearestIndex, seriesToCSV } from "./chart.js";
export { mountPanel } from "./node_panel.js";
export {
    openEditor,
    registerWindowEditor,
    openWindowEditorFor,
    addOpenEditorButton,
    attachWindowControls,
    createWindowViewState,
    createTrackHealthStrip,
} from "./editor.js";
export { timeline } from "./timeline.js";
export { attachCrop } from "./crop.js";
export { attachABView } from "./ab_view.js";
export { statusPill, depStatusList } from "./status.js";
export { tintCanvas, rgbOf, objectList } from "./overlay.js";
export { attachPromptKeys } from "../lazy/c2c_ui_prompt.mjs";
export { explainError, EXCEPTION_TEXT } from "./errors_core.js";
export { SnapshotHistory } from "./history_core.js";
export { attachPlayer, playerButton, holdPlayerWidth } from "./video_player.js";
export { createComparePlayer } from "../lazy/c2c_ui_compare_player.mjs";
export { splitPositiveNegative, tagList, dedupeTags, adjustWeight, roughTokens } from "./prompt_core.js";
export { maskFromRGBA, countOf, containment, hitTest, coverage } from "./overlay_core.js";
export { worstState, pipFixCommand, missingModelHint, PIP_HEAD } from "./status_core.js";
export { AB_MODES, WIPE_SHAPES, wipeClip, wipePosAt, onBSide, zoomAt, wipeKey } from "./compare_core.js";
export {
    xOfFrame, frameAtX, markerFrames, markerRuns, nextMarker, navKey, rulerTicks, parseFrameInput, timecode,
    dragRect, fitAspect, cropPixels, presetRatio, nudgeRect, CROP_PRESETS,
} from "./media_core.js";
export { collapsible, modeToggle, loadingState, errorState, toast, undoStep, pointerDrag, hotkeyOverlay } from "../lazy/c2c_ui_kit.mjs";
export {
    FrameCache, DEFAULT_FRAME_BUDGET_BYTES, frameBytes, cacheCapacity, cacheWindow, indexRuns,
} from "./frame_cache.js";
// L9.426 Phase 0.2: widget card engine (ported in part from ComfyUI-AusBoss, MIT - LICENSE-AUSBOSS.txt)
export { mountWidgetCard, hideWidget, showWidget, ensureCardStyles, markChanged, CARD_WIDGET } from "./widget_card.js";
export { makeScrubInput, keepKeyInField } from "./scrub_input.js";
export { openHelpCard, closeHelpCard, drawHelpBadge, nodeScreenRect, placeBeside } from "./help_card.js";
export {
    evalMath, commitEdit, quantize, scrubSteps, scrubbedValue, steppedValue, formatValue, fillFraction, unitFor,
    visibleRows, groupCount, cardHeight, rowTops, socketWidgetY, socketMap, autoRows, normaliseRows, rowKind,
    segmentFits, controlWidth,
    buildHelp, helpText, tidyParagraphs, inputMeta, badgeCenter, hitsBadge, showBadge, prettyLabel, shortHint,
} from "./widget_card_core.js";
