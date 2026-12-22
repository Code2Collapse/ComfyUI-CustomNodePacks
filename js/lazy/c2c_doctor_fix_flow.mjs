/**
 * _c2c_doctor_fix_flow.js — L9.83 S2: never-silent Doctor fix flow, shared by both Doctor panels.
 *
 *   preview (before/after per op) -> dry run on a copy of the serialized graph (re-analysed by the
 *   server: "fixes N, introduces M") -> explicit Apply / Cancel -> ONE native undo step.
 *
 * Undo (verified against frontend 1.59.6): ChangeTracker only counts `litegraph:canvas`
 * before-change/after-change events (LGraphCanvas.emitBeforeChange/emitAfterChange); LGraph.beforeChange()
 * alone does not reach it. The apply therefore brackets asOneUndoAsync (C2C diff stack + per-node rollback)
 * with emitBeforeChange/emitAfterChange, exactly like the frontend's own multi-step edits, so the tracker
 * captures one state at the end: Ctrl+Z reverts the whole fix, Ctrl+Y re-applies it.
 * Single fixes only ("Fix all" waits on owner question L9.482 Q2).
 */
import { app } from "../../../scripts/app.js";
import { findNodeAnywhere } from "../_subgraph_walk.js";
import { asOneUndoAsync } from "./c2c_undo.mjs";
import { esc, C } from "./c2c_window.mjs";
import { planFix, describeOps, applyFixToJSON, diffFindings, isSupportedFix, isVaultNode } from "./c2c_doctor_fix.mjs";

const BOX_CLASS = "c2c-fix-flow";

function rootGraph() { return app.rootGraph ?? app.graph; }

/**
 * L9.83 S3: request body for /c2c/doctor/analyze. `client.virtual_types` = node types this frontend
 * registered as virtual (LiteGraph isVirtualNode: Reroute, Note, other packs' Set/Get nodes ...), which
 * never exist on the server, so the missing_node_type rule does not report them.
 */
export function doctorRequestBody(wf) {
    const virtual_types = [];
    try {
        const reg = globalThis.LiteGraph?.registered_node_types || {};
        for (const [t, cls] of Object.entries(reg)) {
            if (cls?.prototype?.isVirtualNode || cls?.isVirtualNode) virtual_types.push(t);
        }
    } catch (_) { /* registry unavailable: the server keeps its own short list */ }
    return JSON.stringify({ workflow: wf, client: { virtual_types } });
}

/** Keep the preview box visible in a scrolled findings list (row at the bottom). */
function revealBox(box) {
    try { box.scrollIntoView?.({ block: "nearest", inline: "nearest" }); } catch (_) { /* detached */ }
}

async function analyzeJSON(wf) {
    const r = await fetch("/c2c/doctor/analyze", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: doctorRequestBody(wf),
    });
    const j = await r.json();
    if (!j || j.success === false || !j.data) throw new Error(j?.error || `analyze HTTP ${r.status}`);
    return j.data.findings || [];
}

/** Live node + Vault guard on the whole wrapper chain. */
function resolveLive(fix) {
    const res = findNodeAnywhere(fix.node_id);
    if (!res?.node) return { node: null };
    for (const w of res.wrapperChain || []) {
        const def = w.subgraph;
        if (isVaultNode(w) || (def && (def.extra?.c2c_vault !== undefined || def.properties?.c2c_vault !== undefined))) {
            return { node: res.node, vault: true };
        }
    }
    return { node: res.node, vault: isVaultNode(res.node), res };
}

function samePlan(a, b) {
    return JSON.stringify(a) === JSON.stringify(b);
}

/**
 * Open the fix flow inside `host` (a finding row/card). Returns a promise that resolves to
 * "applied" | "cancelled" | "refused". `onApplied` runs after a successful apply (re-analyse).
 */
export function openFixFlow(fix, host, { onApplied } = {}) {
    host.querySelector(`.${BOX_CLASS}`)?.remove();
    const box = document.createElement("div");
    box.className = BOX_CLASS;
    box.style.cssText = `margin-top:6px;padding:6px 8px;border:1px solid ${C.border};border-radius:4px;background:${C.bg};font-size:11px;color:${C.fg}`;
    host.appendChild(box);

    return new Promise((resolve) => {
        const done = (state) => { resolve(state); };
        const refuse = (reason) => {
            box.innerHTML = `<div style="color:${C.yellow}">Fix not applicable: ${esc(reason)}</div>
              <div style="margin-top:4px"><button class="c2c-fix-close" style="${btnCss()}">Close</button></div>`;
            revealBox(box);
            box.querySelector(".c2c-fix-close").onclick = () => { box.remove(); done("refused"); };
        };

        if (!isSupportedFix(fix)) return refuse(`kind "${fix?.kind}" is a hint only`);
        const live = resolveLive(fix);
        if (live.vault) return refuse("C2C Vault: protected, not touched");
        const plan = planFix(fix, live.node);
        if (!plan.ok) return refuse(plan.reason);

        const rows = describeOps(plan.ops).map((r) =>
            `<tr><td style="padding:1px 6px 1px 0;color:${C.sub}">${esc(r.where)}</td><td style="padding:1px 6px">${esc(r.field)}</td>` +
            `<td style="padding:1px 6px;color:${C.red}">${esc(r.before)}</td><td style="padding:1px 2px">→</td>` +
            `<td style="padding:1px 6px;color:${C.green}">${esc(r.after)}</td></tr>`).join("");
        box.innerHTML =
            `<div style="font-weight:600;margin-bottom:3px">Preview: ${esc(fix.label || fix.kind)}</div>
             <table style="border-collapse:collapse;font-size:11px"><thead><tr style="color:${C.sub}">
               <th style="text-align:left;font-weight:400">node</th><th style="text-align:left;font-weight:400">field</th>
               <th style="text-align:left;font-weight:400">before</th><th></th><th style="text-align:left;font-weight:400">after</th></tr></thead>
               <tbody>${rows}</tbody></table>
             <div class="c2c-fix-dry" style="margin-top:4px;color:${C.sub}">Dry run on a copy of the graph…</div>
             <div style="margin-top:5px;display:flex;gap:6px">
               <button class="c2c-fix-apply" disabled style="${btnCss(true)}">Apply (one undo step)</button>
               <button class="c2c-fix-cancel" style="${btnCss()}">Cancel</button>
             </div>`;
        revealBox(box);
        const dryEl = box.querySelector(".c2c-fix-dry");
        const applyBtn = box.querySelector(".c2c-fix-apply");
        const cancelBtn = box.querySelector(".c2c-fix-cancel");
        let closed = false;
        cancelBtn.onclick = () => { closed = true; box.remove(); done("cancelled"); };

        (async () => {
            try {
                const current = rootGraph().serialize();
                const dry = applyFixToJSON(current, plan.ops);
                if (!dry.ok) { dryEl.style.color = C.yellow; dryEl.textContent = "Dry run refused: " + dry.reason; return; }
                const [before, after] = await Promise.all([analyzeJSON(current), analyzeJSON(dry.workflow)]);
                if (closed) return;
                const d = diffFindings(before, after);
                const shared = dry.instances > 1
                    ? ` · inside a subgraph definition used by ${dry.instances} instances: all of them change` : "";
                dryEl.style.color = d.introduced.length ? C.yellow : C.green;
                dryEl.innerHTML = `Dry run: fixes ${d.fixed.length}, introduces ${d.introduced.length}${esc(shared)}` +
                    (d.introduced.length ? `<div style="color:${C.sub}">new: ${d.introduced.map((f) => esc(f.title || f.id)).join(", ")}</div>` : "");
                applyBtn.disabled = false;
                revealBox(box);
            } catch (e) {
                if (closed) return;
                dryEl.style.color = C.red;
                dryEl.textContent = "Dry run failed: " + (e?.message || e) + " (nothing was changed)";
            }
        })();

        applyBtn.onclick = async () => {
            applyBtn.disabled = true; cancelBtn.disabled = true;
            const ok = await applyPlanned(fix, plan.ops);
            if (ok === true) {
                box.innerHTML = `<div style="color:${C.green}">Applied as one undo step (Ctrl+Z reverts, Ctrl+Y redoes).</div>`;
                done("applied");
                try { onApplied?.(); } catch (e) { console.error("[c2c-doctor] onApplied", e); }
            } else {
                box.innerHTML = `<div style="color:${C.red}">Fix "${esc(fix.label || fix.kind)}" not applied: ${esc(ok)}</div>`;
                done("refused");
            }
        };
    });
}

/** Apply previously previewed ops to the live graph as one native undo step. Returns true or a reason. */
export async function applyPlanned(fix, ops) {
    const live = resolveLive(fix);
    if (live.vault) return "C2C Vault: protected, not touched";
    const replan = planFix(fix, live.node);
    if (!replan.ok) return replan.reason;
    if (!samePlan(replan.ops, ops)) return "the node changed since the preview; open the preview again";
    const node = live.node;
    const canvas = app.canvas;
    canvas?.emitBeforeChange?.();
    try {
        await asOneUndoAsync(`doctor: ${fix.label || fix.kind}`, () => {
            for (const o of ops) {
                if (o.op === "mode") {
                    if (typeof node.changeMode === "function") node.changeMode(o.after); else node.mode = o.after;
                } else {
                    const w = node.widgets.find((x) => x.name === o.name);
                    w.value = o.after;
                    try { w.callback?.(o.after, canvas, node); } catch (e) { console.error("[c2c-doctor] widget callback", e); }
                }
            }
            node.setDirtyCanvas?.(true, true);
        });
    } catch (e) {
        return "error during apply (rolled back): " + (e?.message || e);
    } finally {
        canvas?.emitAfterChange?.();
    }
    return true;
}

function btnCss(primary = false) {
    return `background:${primary ? C.blue : C.bg2};color:${C.fg};border:1px solid ${C.border};border-radius:3px;padding:2px 8px;font-size:10px;cursor:pointer`;
}
