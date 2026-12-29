// rib_dashboard.js — C2C Farm render-farm Master Dashboard (Tractor-style).
// ---------------------------------------------------------------------------
// Sidebar tab with four views over the /c2c/farm/* REST routes:
//   LIVE    — running jobs: progress bar + live preview thumbnail (backend ws)
//   QUEUE   — jobs held locally waiting for capacity, with Bump Priority
//   HISTORY — sortable table over the SQLite audit log
//   ADMIN   — every user's jobs with cancel/pause (server enforces roles;
//             non-admins get a 403 and a plain-English toast)
// Polls only while the tab is visible (2s live / 5s history). Plain DOM, no
// deps; renders whatever the server returns — role logic stays server-side.

import { app } from "/scripts/app.js";
import { findNodeAnywhere } from "./_subgraph_walk.js";
import { api } from "/scripts/api.js";
import { C } from "./_c2c_theme.js";

const TAB_ID = "c2c-farm-dashboard";
let _root = null;
let _view = "live";
let _timer = null;
let _actor = { name: "", role: "unset" };
let _histSort = { key: "submitted_at", dir: -1 };

const CSS = `
.c2c-farm-wrap { display:flex; flex-direction:column; height:100%; font: 12px ui-monospace,monospace; color: var(--c2c-fg); }
.c2c-farm-tabs { display:flex; gap:2px; padding:4px; border-bottom:1px solid color-mix(in srgb, var(--c2c-border) 70%, transparent); }
.c2c-farm-tabs button { flex:1; padding:5px 2px; background:color-mix(in srgb, var(--c2c-surface0) 60%, transparent); border:0; border-radius:4px; color:inherit; cursor:pointer; font:inherit; }
.c2c-farm-tabs button.on { background:color-mix(in srgb, var(--c2c-blue) 35%, var(--c2c-surface0)); color:var(--c2c-fg); }
.c2c-farm-body { flex:1; overflow:auto; padding:6px; }
.c2c-farm-user { padding:4px 8px; font-size:11px; opacity:0.8; border-bottom:1px solid color-mix(in srgb, var(--c2c-border) 50%, transparent); }
.c2c-farm-user .role { color:var(--c2c-okBright); } .c2c-farm-user .role.unset { color:var(--c2c-peach); }
.c2c-farm-card { border:1px solid color-mix(in srgb, var(--c2c-border) 70%, transparent); border-radius:6px; padding:6px; margin-bottom:6px; background:color-mix(in srgb, var(--c2c-scrimDark) 25%, transparent); }
.c2c-farm-card .top { display:flex; justify-content:space-between; align-items:center; gap:4px; }
.c2c-farm-card .meta { opacity:0.75; font-size:11px; margin:3px 0; }
.c2c-farm-bar { height:8px; background:color-mix(in srgb, var(--c2c-surface0) 60%, transparent); border-radius:4px; overflow:hidden; margin:4px 0; }
.c2c-farm-bar > div { height:100%; background:var(--c2c-blue); transition:width .4s; }
.c2c-farm-prev { max-width:100%; border-radius:4px; margin-top:4px; display:block; }
.c2c-farm-btn { background:color-mix(in srgb, var(--c2c-surface0) 60%, transparent); border:0; border-radius:4px; color:inherit; padding:3px 8px; cursor:pointer; font:inherit; }
.c2c-farm-btn:hover { background:color-mix(in srgb, var(--c2c-surface1) 70%, transparent); }
.c2c-farm-btn.danger:hover { background:var(--c2c-dangerBg); }
.c2c-farm-table { width:100%; border-collapse:collapse; font-size:11px; }
.c2c-farm-table th { text-align:left; padding:3px 5px; cursor:pointer; border-bottom:1px solid color-mix(in srgb, var(--c2c-border) 80%, transparent); position:sticky; top:0; background:var(--c2c-bg2); user-select:none; }
.c2c-farm-table td { padding:3px 5px; border-bottom:1px solid color-mix(in srgb, var(--c2c-border) 40%, transparent); white-space:nowrap; }
.c2c-farm-status-complete { color:var(--c2c-okBright); } .c2c-farm-status-failed { color:var(--c2c-danger); }
.c2c-farm-status-running { color:var(--c2c-blue); } .c2c-farm-status-queued, .c2c-farm-status-paused { color:var(--c2c-warn); }
.c2c-farm-status-cancelled { color:var(--c2c-dim); }
.c2c-farm-sla-breach { display:inline-block; margin-left:6px; padding:1px 5px; border-radius:4px;
  font:700 11px/1.2 ui-monospace,monospace; background:rgba(255,42,85,.2); border:1px solid var(--cu-danger); color:var(--cu-ink); }
.c2c-farm-empty { opacity:0.6; padding:14px; text-align:center; }
`;

function esc(s) {
    return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

async function jget(path) {
    const r = await api.fetchApi(path);
    if (!r.ok) throw new Error(`${path} -> HTTP ${r.status}`);
    return r.json();
}

async function jpost(path, body) {
    const r = await api.fetchApi(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok || data.ok === false) {
        toast(data.error || `${path} failed (HTTP ${r.status})`, "error");
        return false;
    }
    return true;
}

function toast(msg, severity = "info") {
    try {
        app.extensionManager?.toast?.add?.({ severity, summary: "C2C Farm", detail: msg, life: 4000 });
    } catch (_) { console.log("[C2C Farm]", msg); }
}

function fmtTime(t) {
    return t ? new Date(t * 1000).toLocaleString() : "-";
}

function fmtDur(s) {
    if (s == null) return "-";
    s = Math.round(s);
    return s >= 3600 ? `${(s / 3600).toFixed(1)}h` : s >= 60 ? `${(s / 60).toFixed(1)}m` : `${s}s`;
}

function hasSlaBreach(j) {
    return Boolean(j?.sla_breached || j?.sla_breach || j?.telemetry?.sla_breached || /\bsla\b.*(breach|timeout|exceed)/i.test(String(j?.error || "")));
}

// ── job card (live + admin views) ───────────────────────────────────
function jobCard(j, { withPreview } = {}) {
    const card = document.createElement("div");
    card.className = "c2c-farm-card";
    const pct = j.progress != null ? Math.round(j.progress * 100) : null;
    const slaTag = hasSlaBreach(j) ? `<span class="c2c-farm-sla-breach">SLA BREACH</span>` : "";
    card.innerHTML = `
      <div class="top">
        <b>${esc(j.job_id)}</b>
        <span><span class="c2c-farm-status-${esc(j.status)}">${esc(j.status)}</span>${slaTag}</span>
      </div>
      <div class="meta">${esc(j.user)} · ${esc(j.project_name || "no project")} ·
        ${esc(j.backend_name)} · ${esc(j.compute_profile)} · prio ${j.priority}</div>
      ${j.status === "running" || j.status === "dispatching"
        ? `<div class="c2c-farm-bar"><div style="width:${pct ?? 4}%"></div></div>
           <div class="meta">${pct != null ? pct + "%" : "progress unknown (install websocket-client for live %)"}</div>`
        : ""}
      ${j.error ? `<div class="meta" style="color:var(--c2c-dangerSoft)">${esc(j.error)}</div>` : ""}`;
    const row = document.createElement("div");
    const canControl = _actor.role === "admin" || _actor.name === j.user;
    if (canControl && !["complete", "failed", "cancelled"].includes(j.status)) {
        const cancel = document.createElement("button");
        cancel.className = "c2c-farm-btn danger";
        cancel.textContent = "Cancel";
        cancel.onclick = () => jpost("/c2c/farm/cancel", { job_id: j.job_id }).then(refresh);
        row.appendChild(cancel);
        if (j.status === "queued") {
            const pause = document.createElement("button");
            pause.className = "c2c-farm-btn";
            pause.textContent = "Pause";
            pause.style.marginLeft = "4px";
            pause.onclick = () => jpost("/c2c/farm/pause", { job_id: j.job_id }).then(refresh);
            row.appendChild(pause);
        }
        if (j.status === "paused") {
            const res = document.createElement("button");
            res.className = "c2c-farm-btn";
            res.textContent = "Resume";
            res.style.marginLeft = "4px";
            res.onclick = () => jpost("/c2c/farm/resume", { job_id: j.job_id }).then(refresh);
            row.appendChild(res);
        }
    }
    card.appendChild(row);
    if (withPreview && (j.status === "running" || j.status === "dispatching")) {
        const img = document.createElement("img");
        img.className = "c2c-farm-prev";
        img.alt = "";
        jget(`/c2c/farm/preview/${encodeURIComponent(j.job_id)}`)
            .then((d) => { if (d.preview) img.src = d.preview; else img.remove(); })
            .catch(() => img.remove());
        card.appendChild(img);
    }
    return card;
}

// ── views ────────────────────────────────────────────────────────────
async function renderLive(body) {
    const snap = await jget("/c2c/farm/jobs");
    _actor = snap.actor || _actor;
    updateUserline();
    body.replaceChildren();
    const live = [...snap.active, ...snap.recent.slice(0, 8)];
    if (!live.length) {
        body.innerHTML = `<div class="c2c-farm-empty">No running jobs. Spool one with the
            <b>C2C Farm Submit</b> node.</div>`;
        return;
    }
    for (const j of live) body.appendChild(jobCard(j, { withPreview: true }));
}

async function renderQueue(body) {
    const snap = await jget("/c2c/farm/jobs");
    _actor = snap.actor || _actor;
    updateUserline();
    body.replaceChildren();
    if (!snap.pending.length) {
        body.innerHTML = `<div class="c2c-farm-empty">Local spool queue is empty — nothing is
            waiting for backend capacity.</div>`;
        return;
    }
    for (const j of snap.pending) {
        const card = jobCard(j);
        const bump = document.createElement("button");
        bump.className = "c2c-farm-btn";
        bump.textContent = "▲ Bump priority";
        bump.style.marginTop = "4px";
        bump.onclick = () => jpost("/c2c/farm/bump", { job_id: j.job_id, priority: j.priority + 1 }).then(refresh);
        card.appendChild(bump);
        body.appendChild(card);
    }
}

async function renderHistory(body) {
    const { rows } = await jget("/c2c/farm/history?limit=300");
    body.replaceChildren();
    if (!rows.length) {
        body.innerHTML = `<div class="c2c-farm-empty">Audit log is empty.</div>`;
        return;
    }
    const cols = [["job_id", "Job"], ["user", "User"], ["project_name", "Project"],
                  ["backend_name", "Backend"], ["priority", "Prio"], ["status", "Status"],
                  ["submitted_at", "Submitted"], ["duration_seconds", "Duration"]];
    rows.sort((a, b) => {
        const k = _histSort.key, va = a[k] ?? "", vb = b[k] ?? "";
        return (va > vb ? 1 : va < vb ? -1 : 0) * _histSort.dir;
    });
    const table = document.createElement("table");
    table.className = "c2c-farm-table";
    const thead = table.createTHead().insertRow();
    for (const [key, label] of cols) {
        const th = document.createElement("th");
        th.textContent = label + (_histSort.key === key ? (_histSort.dir > 0 ? " ▲" : " ▼") : "");
        th.onclick = () => {
            _histSort = { key, dir: _histSort.key === key ? -_histSort.dir : -1 };
            renderHistory(body);
        };
        thead.appendChild(th);
    }
    const tb = table.createTBody();
    for (const r of rows) {
        const tr = tb.insertRow();
        const slaTag = hasSlaBreach(r) ? `<span class="c2c-farm-sla-breach">SLA</span>` : "";
        tr.innerHTML = `
          <td>${esc(r.job_id)}</td><td>${esc(r.user)}</td><td>${esc(r.project_name)}</td>
          <td>${esc(r.backend_name)}</td><td>${r.priority}</td>
          <td class="c2c-farm-status-${esc(r.status)}">${esc(r.status)}${slaTag}</td>
          <td>${fmtTime(r.submitted_at)}</td><td>${fmtDur(r.duration_seconds)}</td>`;
    }
    body.appendChild(table);
}

async function renderAdmin(body) {
    const snap = await jget("/c2c/farm/jobs");
    _actor = snap.actor || _actor;
    updateUserline();
    body.replaceChildren();
    if (_actor.role !== "admin") {
        body.innerHTML = `<div class="c2c-farm-empty">Admin view — your role is
            '${esc(_actor.role)}'. Ask an admin to promote you in
            renderfarm/config/users.json.</div>`;
        return;
    }
    const all = [...snap.active, ...snap.pending, ...snap.recent];
    if (!all.length) {
        body.innerHTML = `<div class="c2c-farm-empty">No jobs anywhere on the farm.</div>`;
        return;
    }
    for (const j of all) body.appendChild(jobCard(j));
    // cluster capacity footer
    try {
        const { backends } = await jget("/c2c/farm/cluster");
        const foot = document.createElement("div");
        foot.className = "c2c-farm-card";
        foot.innerHTML = "<b>Cluster</b>" + backends.map((b) => `
            <div class="meta">${esc(b.backend)} — ${b.disabled ? "disabled"
                : b.reachable ? `up · running ${b.running} · pending ${b.pending}`
                : `unreachable${b.error ? " · " + esc(b.error) : ""}`}</div>`).join("");
        body.appendChild(foot);
    } catch (_) { /* capacity is best-effort */ }
}

const VIEWS = { live: renderLive, queue: renderQueue, history: renderHistory, admin: renderAdmin };

// ── shell ────────────────────────────────────────────────────────────
function updateUserline() {
    const el = _root?.querySelector(".c2c-farm-user");
    if (el) el.innerHTML = `user: <b>${esc(_actor.name || "?")}</b> ·
        role: <span class="role ${esc(_actor.role)}">${esc(_actor.role)}</span>` +
        (_actor.error ? ` — <span style="color:var(--c2c-peach)">${esc(_actor.error)}</span>` : "");
}

async function refresh() {
    const body = _root?.querySelector(".c2c-farm-body");
    if (!body || !_root.isConnected) return;
    try {
        await VIEWS[_view](body);
    } catch (exc) {
        body.innerHTML = `<div class="c2c-farm-empty">Dashboard error: ${esc(exc.message)}<br>
            Is the C2C Farm backend package loaded? Check the ComfyUI log for
            'render_farm'.</div>`;
    }
}

function startPolling() {
    stopPolling();
    const tick = () => {
        // The sidebar hands render(el) a DETACHED element and mounts it after
        // render returns — a not-yet/no-longer connected root must SKIP the
        // poll but keep the timer alive, otherwise the dashboard dies on its
        // very first tick and never paints.
        if (_root && _root.isConnected && !document.hidden) refresh();
        _timer = setTimeout(tick, _view === "history" ? 5000 : 2000);
    };
    tick();
}

function stopPolling() {
    if (_timer) { clearTimeout(_timer); _timer = null; }
}

function renderTab(el) {
    _root = document.createElement("div");
    _root.className = "c2c-farm-wrap";
    if (!document.getElementById("c2c-farm-dash-css")) {
        const style = document.createElement("style");
        style.id = "c2c-farm-dash-css";
        style.textContent = CSS;
        document.head.appendChild(style);
    }
    const tabs = document.createElement("div");
    tabs.className = "c2c-farm-tabs";
    for (const [id, label] of [["live", "Live"], ["queue", "Queue"], ["history", "History"], ["admin", "Admin"]]) {
        const b = document.createElement("button");
        b.textContent = label;
        b.dataset.view = id;
        b.className = id === _view ? "on" : "";
        b.onclick = () => {
            _view = id;
            tabs.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x.dataset.view === id));
            refresh();
        };
        tabs.appendChild(b);
    }
    const userline = document.createElement("div");
    userline.className = "c2c-farm-user";
    const body = document.createElement("div");
    body.className = "c2c-farm-body";
    _root.append(tabs, userline, body);
    el.replaceChildren(_root);
    startPolling();
}

if (!(app.extensions || []).some((e) => e?.name === "C2C.FarmDashboard")) app.registerExtension({
    name: "C2C.FarmDashboard",
    async setup() {
        if (app.extensionManager?.registerSidebarTab) {
            app.extensionManager.registerSidebarTab({
                id: TAB_ID,
                icon: "pi pi-server",
                title: "C2C Farm",
                tooltip: "C2C Farm render farm — jobs, queue, history, cluster",
                type: "custom",
                render: (el) => renderTab(el),
            });
        }
        // Submit-node progress bar (rides the same event style as other packs).
        api.addEventListener("c2c.farm.progress", (ev) => {
            const d = ev.detail || {};
            const node = findNodeAnywhere(d.node)?.node;   // composite ids inside subgraphs (L2.47)
            if (!node) return;
            node.__c2cFarmProg = { pct: +d.pct || 0, label: d.label || "", t: performance.now() };
            app.canvas?.setDirty?.(true, false);
        });
    },
    // NOTE: beforeRegisterNodeDef fires BEFORE setup() in the extension
    // lifecycle — the draw hook must not depend on setup-time state.
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "C2C_Submit") return;
        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onCreated ? onCreated.apply(this, arguments) : undefined;
            const whW = (this.widgets || []).find((w) => w?.name === "failure_webhook_id");
            if (whW && !(this.widgets || []).some((w) => w?.name === "Pick failure webhook…")) {
                const btn = this.addWidget("button", "Pick failure webhook…", null, async (_v, _c, node, _pos, ev) => {
                    try {
                        const data = await jget("/c2c/webhook/outbound/list");
                        const list = Array.isArray(data) ? data : (data?.webhooks || data?.endpoints || []);
                        const items = [
                            { content: "(none — clear)", callback: () => { whW.value = ""; whW.callback?.(""); node.setDirtyCanvas?.(true, true); } },
                            ...list.map((ep) => ({
                                content: `${ep.id || ep.name || "?"}${ep.url ? ` — ${String(ep.url).slice(0, 36)}` : ""}`,
                                callback: () => {
                                    const id = String(ep.id || ep.name || "");
                                    whW.value = id;
                                    whW.callback?.(id);
                                    node.setDirtyCanvas?.(true, true);
                                },
                            })),
                        ];
                        if (list.length === 0) items.push({ content: "(no outbound webhooks configured)", disabled: true });
                        if (window.LiteGraph?.ContextMenu) {
                            new window.LiteGraph.ContextMenu(items, { event: ev || window.event });
                        }
                    } catch (err) {
                        toast(`Webhook list failed: ${err.message}`, "error");
                    }
                });
                if (btn) btn.serialize = false;
            }
            return r;
        };
        const onDraw = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function (ctx) {
            const r = onDraw ? onDraw.apply(this, arguments) : undefined;
            const p = this.__c2cFarmProg;
            if (!p) return r;
            if (p.pct >= 1 && performance.now() - p.t > 2500) { this.__c2cFarmProg = null; return r; }
            const w = this.size[0] - 20;
            ctx.save();
            ctx.fillStyle = "rgba(0,0,0,0.45)";
            ctx.fillRect(10, 4, w, 12);
            ctx.fillStyle = p.pct >= 1 ? C.okBright : C.blue;
            ctx.fillRect(11, 5, Math.max(2, (w - 2) * Math.min(1, p.pct)), 10);
            ctx.fillStyle = C.fg;
            ctx.font = "11px ui-monospace,monospace";
            ctx.textAlign = "left"; ctx.textBaseline = "middle";
            let txt = p.label;
            if (ctx.measureText(txt).width > w - 8) txt = txt.slice(0, 42) + "…";
            ctx.fillText(txt, 14, 10);
            ctx.restore();
            return r;
        };
    },
});
