/**
 * c2c_editor/viewport_core.mjs - ONE pan/zoom model for the C2C Canvas Editor (L9.462 slice 1, audit spec 3.3).
 * Pure (no DOM): Node-tested. Pan and zoom live in CSS pixels of the stage; devicePixelRatio only enters when a
 * canvas backing store is sized or its transform is built, so hit-tests never depend on the DPR.
 *
 * License: Apache-2.0
 */

export class Viewport {
    constructor({ zoom = 1, panX = 0, panY = 0, minZoom = 0.02, maxZoom = 64 } = {}) {
        Object.assign(this, { zoom, panX, panY, minZoom, maxZoom });
    }
    /** stage CSS px -> image px */
    screenToImage(sx, sy) { return { x: (sx - this.panX) / this.zoom, y: (sy - this.panY) / this.zoom }; }
    /** image px -> stage CSS px */
    imageToScreen(x, y) { return { x: x * this.zoom + this.panX, y: y * this.zoom + this.panY }; }
    /** zoom by `factor`, keeping the image point under (sx, sy) fixed */
    zoomAt(factor, sx, sy) {
        const z = Math.min(this.maxZoom, Math.max(this.minZoom, this.zoom * factor));
        const p = this.screenToImage(sx, sy);
        this.zoom = z; this.panX = sx - p.x * z; this.panY = sy - p.y * z;
    }
    panBy(dx, dy) { this.panX += dx; this.panY += dy; }
    /** whole image visible and centred, with `margin` CSS px around it */
    fit(imgW, imgH, viewW, viewH, margin = 24) {
        if (!(imgW > 0 && imgH > 0 && viewW > 0 && viewH > 0)) return;
        const z = Math.min((viewW - 2 * margin) / imgW, (viewH - 2 * margin) / imgH);
        this.zoom = Math.min(this.maxZoom, Math.max(this.minZoom, z));
        this.panX = (viewW - imgW * this.zoom) / 2; this.panY = (viewH - imgH * this.zoom) / 2;
    }
    /** 100 %: one image pixel per CSS pixel, centred */
    actual(imgW, imgH, viewW, viewH) {
        this.zoom = 1; this.panX = (viewW - imgW) / 2; this.panY = (viewH - imgH) / 2;
    }
    /** setTransform() arguments for a canvas whose backing store is CSS size * dpr */
    canvasTransform(dpr = 1) { const k = dpr * this.zoom; return [k, 0, 0, k, dpr * this.panX, dpr * this.panY]; }
}

/** integer backing-store size for a canvas shown at cssW x cssH */
export function backingSize(cssW, cssH, dpr = 1) {
    const d = dpr > 0 && Number.isFinite(dpr) ? dpr : 1;
    return { w: Math.max(1, Math.round(cssW * d)), h: Math.max(1, Math.round(cssH * d)), dpr: d };
}

/** pointer event -> stage CSS px (rect = stage.getBoundingClientRect()) */
export function clientToStage(e, rect) { return { sx: e.clientX - rect.left, sy: e.clientY - rect.top }; }
