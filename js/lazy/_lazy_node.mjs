/**
 * L9.526: Lazy loader for node-only editor extensions in js/lib/*.mjs.
 * Keeps ComfyUI /extensions boot fast: heavy editor modules are fetched/parsed only when a
 * matching node is instantiated (or its menu action is invoked), then run synchronously thereafter.
 */
import { app } from "../../../scripts/app.js";

const PRE_WRAPPED = [
    "onNodeCreated", "onConfigure", "onAdded", "onRemoved", "onExecuted",
    "onConnectionsChange", "onSerialize", "onResize", "onKeyDown",
    "getExtraMenuOptions", "isWidgetVisible", "onDrawForeground", "onDrawBackground",
];
const QUEUED_EVENTS = new Set(["onConfigure", "onAdded", "onExecuted", "onConnectionsChange", "onResize"]);

export function registerLazyNodeExtension({ name, settings, match, load, menuStub }) {
    let ext = null;
    let loadPromise = null;
    let setupRan = false;
    const hookProtoByType = new WeakMap();
    const pendingByType = new WeakMap();
    const nodeDataByType = new WeakMap();

    function ensureExt() {
        if (ext) return Promise.resolve(ext);
        if (!loadPromise) {
            loadPromise = Promise.resolve().then(load).then(async (mod) => {
                const def = mod?.extensionDef || mod?.default || mod;
                if (def && !setupRan && typeof def.setup === "function") {
                    setupRan = true;
                    try { await def.setup(app); } catch (e) { console.error(`[C2C.lazy:${name}] setup`, e); }
                }
                ext = def || {};
                return ext;
            }).catch((err) => {
                loadPromise = null;
                console.error(`[C2C.lazy:${name}] import failed`, err);
                throw err;
            });
        }
        return loadPromise;
    }

    function ensureTypeHooks(nodeType) {
        const ready = hookProtoByType.get(nodeType);
        if (ready) return Promise.resolve(ready);
        let p = pendingByType.get(nodeType);
        if (p) return p;
        const nodeData = nodeDataByType.get(nodeType);
        p = ensureExt().then(async (def) => {
            const hookProto = Object.create(null);
            if (typeof def?.beforeRegisterNodeDef === "function") {
                const fakeNodeType = Object.create(nodeType);
                Object.defineProperty(fakeNodeType, "prototype", {
                    value: hookProto,
                    writable: true,
                    configurable: true,
                });
                await def.beforeRegisterNodeDef(fakeNodeType, nodeData, app);
            }
            const realProto = nodeType.prototype;
            for (const key of Object.keys(hookProto)) {
                if (PRE_WRAPPED.includes(key)) continue;
                const fn = hookProto[key];
                if (typeof fn !== "function") { realProto[key] = fn; continue; }
                const orig = realProto[key];
                realProto[key] = function (...args) {
                    const r = orig?.apply(this, args);
                    const r2 = fn.apply(this, args);
                    return r2 !== undefined ? r2 : r;
                };
            }
            hookProtoByType.set(nodeType, hookProto);
            pendingByType.delete(nodeType);
            return hookProto;
        });
        pendingByType.set(nodeType, p);
        return p;
    }

    const extObj = {
        name,
        beforeRegisterNodeDef(nodeType, nodeData) {
            if (!match || !match(nodeData)) return;
            nodeDataByType.set(nodeType, nodeData);
            const proto = nodeType.prototype;
            const stateKey = `__c2cLazy_${name}`;

            const getState = (node) => {
                let st = node[stateKey];
                if (!st) { st = { hydrated: false, removed: false, queue: [] }; node[stateKey] = st; }
                return st;
            };

            const hydrateSync = (node, hookProto, createdArgs) => {
                const st = getState(node);
                if (st.hydrated || st.removed) return;
                st.hydrated = true;
                try { hookProto.onNodeCreated?.apply(node, createdArgs || []); }
                catch (e) { console.error(`[C2C.lazy:${name}] onNodeCreated`, e); }
                try { ext?.nodeCreated?.(node, app); }
                catch (e) { console.error(`[C2C.lazy:${name}] nodeCreated`, e); }
                for (const item of st.queue.splice(0)) {
                    try { hookProto[item.method]?.apply(node, item.args); }
                    catch (e) { console.error(`[C2C.lazy:${name}] replay ${item.method}`, e); }
                }
                node.setDirtyCanvas?.(true, true);
            };

            const origCreated = proto.onNodeCreated;
            proto.onNodeCreated = function (...args) {
                const r = origCreated?.apply(this, args);
                const ready = hookProtoByType.get(nodeType);
                if (ready) {
                    hydrateSync(this, ready, args);
                } else {
                    const node = this;
                    getState(node);
                    ensureTypeHooks(nodeType).then((hp) => hydrateSync(node, hp, args)).catch(() => {});
                }
                return r;
            };

            const origRemoved = proto.onRemoved;
            proto.onRemoved = function (...args) {
                const st = this[stateKey];
                if (st) st.removed = true;
                const r = origRemoved?.apply(this, args);
                const ready = hookProtoByType.get(nodeType);
                if (ready && st?.hydrated) {
                    try { ready.onRemoved?.apply(this, args); } catch (e) { console.error(e); }
                }
                return r;
            };

            for (const method of QUEUED_EVENTS) {
                const orig = proto[method];
                proto[method] = function (...args) {
                    const r = orig?.apply(this, args);
                    const st = getState(this);
                    const ready = hookProtoByType.get(nodeType);
                    if (ready && st.hydrated) {
                        try { ready[method]?.apply(this, args); } catch (e) { console.error(e); }
                    } else if (!st.removed) {
                        st.queue.push({ method, args });
                    }
                    return r;
                };
            }

            const origVis = proto.isWidgetVisible;
            proto.isWidgetVisible = function (w) {
                const base = origVis ? origVis.call(this, w) : true;
                if (!base) return false;
                const ready = hookProtoByType.get(nodeType);
                if (ready?.isWidgetVisible && this[stateKey]?.hydrated) {
                    return ready.isWidgetVisible.call(this, w);
                }
                return true;
            };

            const origKey = proto.onKeyDown;
            proto.onKeyDown = function (...args) {
                const r = origKey?.apply(this, args);
                if (r) return r;
                const ready = hookProtoByType.get(nodeType);
                if (ready?.onKeyDown && this[stateKey]?.hydrated) {
                    return ready.onKeyDown.apply(this, args);
                }
                return r;
            };

            const origMenu = proto.getExtraMenuOptions;
            proto.getExtraMenuOptions = function (canvas, options) {
                const r = origMenu?.apply(this, arguments);
                const ready = hookProtoByType.get(nodeType);
                if (ready?.getExtraMenuOptions && this[stateKey]?.hydrated) {
                    return ready.getExtraMenuOptions.apply(this, arguments);
                }
                if (menuStub && Array.isArray(options)) {
                    try { menuStub(this, options, ensureExt); } catch (e) { console.error(e); }
                }
                return r;
            };

            for (const method of ["onSerialize", "onDrawForeground", "onDrawBackground"]) {
                const orig = proto[method];
                proto[method] = function (...args) {
                    const r = orig?.apply(this, args);
                    const ready = hookProtoByType.get(nodeType);
                    if (ready?.[method] && this[stateKey]?.hydrated) {
                        try { ready[method].apply(this, args); } catch (e) { console.error(e); }
                    }
                    return r;
                };
            }
        },
    };
    if (Array.isArray(settings) && settings.length) extObj.settings = settings;
    app.registerExtension(extObj);
    return { ensureExt };
}
