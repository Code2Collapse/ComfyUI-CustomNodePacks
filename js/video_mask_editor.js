/** L9.526 lazy stub — loads js/lib/video_mask_editor.mjs on first VideoMaskEditorMEC node. */
import { registerLazyNodeExtension } from "./lazy/_lazy_node.mjs";
registerLazyNodeExtension({
    name: "MEC.VideoMaskEditor",
    settings: [
        { id: "c2c.vme.previewMaxPx", name: "Video Mask Editor: frame size (long side, 0 = the clip's own)", type: "number",
          defaultValue: 4096, attrs: { min: 0, max: 16384, step: 64 },
          tooltip: "Frames larger than this are shown scaled down. The mask is always painted at the clip's own resolution." },
        { id: "c2c.vme.sampledFrames", name: "Video Mask Editor: sampled video frame count", type: "number", defaultValue: 32,
          attrs: { min: 2, max: 2000, step: 1 },
          tooltip: "When no exact frame plan is available, sample this many evenly spaced frames from the video preview element." },
        { id: "c2c.vme.cacheFrames", name: "Video Mask Editor: decoded frame cache size", type: "number", defaultValue: 48,
          attrs: { min: 4, max: 2000, step: 1 }, tooltip: "Decoded frames kept in memory while the editor is open." },
        { id: "c2c.vme.playFps", name: "Video Mask Editor: playback frame rate", type: "number", defaultValue: 12,
          attrs: { min: 1, max: 60, step: 1 }, tooltip: "Frames per second when the editor plays the clip." },
    ],
    match: (d) => d?.name === "VideoMaskEditorMEC",
    load: () => import("./lazy/video_mask_editor.mjs"),
});
