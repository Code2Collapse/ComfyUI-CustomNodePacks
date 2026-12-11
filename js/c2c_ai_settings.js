/**
 * c2c_ai_settings.js — Settings & first-run wizard for the C2C AI spine.
 *
 * Adds:
 *   1. A sidebar tab "C2C AI" with three sub-views:
 *        - Backends     (add/remove/test, choose model, enable toggle)
 *        - Routing      (per-feature policy matrix)
 *        - Privacy/$$   (daily cap, redaction preview, keys manager)
 *   2. A first-run wizard modal that runs once if ai_config.json is empty.
 *      Detects local servers, offers to import keys from
 *      `All API Keys Of Comfy.txt`, shows the keychain explanation
 *      (verbatim) before doing so, then asks whether to delete the source
 *      .txt file.
 */
import { app } from "../../scripts/app.js";
import { buildPanel } from "./_c2c_window.js";
import { c2cAlert } from "./_c2c_dialog.js";
import { mountOmniTool } from "./_c2c_omni_tool.js";
import { getRuntime } from "./_c2c_runtime.js";

const TAB_ID = "c2c.ai";
const RIGHT_DOCK_ID = "c2c.ai.right-dock";
const SETTING_FIRSTRUN = "c2c.ai.firstRunCompleted";

// All colors source from CSS custom properties emitted by _c2c_theme.js
// (--c2c-bg, --c2c-mauve, etc.) — modal, sidebar, wizard all repaint when
// setVariant() flips mocha/latte/oled. No hardcoded palette.

const VERBATIM_KEYCHAIN_NOTICE =
`Importing your API keys

C2C can read your API keys from a text file. We can save these keys into your operating system's secure credential store (Windows Credential Manager / macOS Keychain / Linux Secret Service) so they're encrypted at rest and only readable by your user account.

What happens next:
  1. We read the file once.
  2. Each key (ANTHROPIC_API_KEY, OPENAI_API_KEY, QWEN_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY, COHERE_API_KEY, AZURE_OPENAI_API_KEY, HF_TOKEN) is stored as a separate entry in the credential store under the service name "c2c-comfy".
  3. The original .txt file is NOT automatically deleted — you'll be asked next.`;

// --- low-level API helpers ---------------------------------------------------
async function api(method, url, body) {
    const opts = { method, headers: { "Content-Type": "application/json" }};
    if (body !== undefined) opts.body = JSON.stringify(body);
    const r = await fetch(url, opts);
    const j = await r.json().catch(() => ({}));
    if (!j.success) throw new Error(j.message || `${method} ${url} failed`);
    return j.data;
}
const apiGet  = (u)    => api("GET",  u);
const apiPost = (u, b) => api("POST", u, b);

// HTML-attribute-safe escape (used when interpolating user/server values
// into ``data-*`` attributes inside template-literal HTML — prevents the
// model id "claude-3-5-sonnet" or a quoted display name from breaking out
// of the attribute and injecting markup).
function escAttr(s) {
    return String(s ?? "")
        .replace(/&/g, "&amp;")
        .replace(/"/g, "&quot;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");
}

// =============================================================== modal helpers
function modal({ title, body, buttons }) {
    return new Promise((resolve) => {
        const back = document.createElement("div");
        back.style.cssText =
            `position:fixed;inset:0;z-index:var(--c2c-z-modal);background:color-mix(in srgb, var(--c2c-shadowBase) 55%, transparent);
             display:flex;align-items:center;justify-content:center;`;
        const card = document.createElement("div");
        card.style.cssText =
            `background:var(--c2c-bg);color:var(--c2c-fg);border:1px solid var(--c2c-border);
             border-radius:8px;padding:18px;min-width:480px;max-width:720px;
             max-height:80vh;overflow:auto;
             font-family:ui-sans-serif,system-ui,sans-serif;font-size:13px;
             box-shadow:0 12px 40px color-mix(in srgb, var(--c2c-shadowBase) 60%, transparent);`;
        card.innerHTML =
            `<h2 style="margin:0 0 10px;color:var(--c2c-mauve);font-size:15px;
                        text-transform:uppercase;letter-spacing:0.5px;">${title}</h2>`;
        const bodyDiv = document.createElement("div");
        if (typeof body === "string") bodyDiv.innerHTML = body;
        else bodyDiv.appendChild(body);
        card.appendChild(bodyDiv);

        const btnRow = document.createElement("div");
        btnRow.style.cssText = "display:flex;gap:8px;justify-content:flex-end;margin-top:14px;";
        (buttons || []).forEach(b => {
            const btn = document.createElement("button");
            btn.textContent = b.label;
            btn.style.cssText =
                `background:${b.primary ? "var(--c2c-mauve)" : "var(--c2c-bg2)"};
                 color:${b.primary ? "var(--c2c-bg)" : "var(--c2c-fg)"};
                 border:1px solid ${b.primary ? "var(--c2c-mauve)" : "var(--c2c-border)"};
                 border-radius:4px;padding:6px 14px;cursor:pointer;font-size:12px;`;
            btn.onclick = () => { back.remove(); resolve(b.value); };
            btnRow.appendChild(btn);
        });
        card.appendChild(btnRow);
        back.appendChild(card);
        document.body.appendChild(back);
    });
}

// L6.04 (D7 Tier Cloud): the user's own hosted OpenAI-compatible endpoint. The key goes to the OS credential store
// (CUSTOM_OPENAI_API_KEY) through the local-only key route; the config only names it.
async function addEndpointDialog() {
    const form = document.createElement("div");
    form.style.cssText = "display:grid;grid-template-columns:auto 1fr;gap:8px 10px;align-items:center;";
    const field = (label, id, type, placeholder) => {
        const l = document.createElement("label");
        l.textContent = label;
        l.htmlFor = id;
        const i = document.createElement("input");
        i.id = id; i.type = type; i.placeholder = placeholder; i.autocomplete = "off";
        i.style.cssText = "background:var(--c2c-bg2);color:var(--c2c-fg);border:1px solid var(--c2c-border);" +
                          "border-radius:4px;padding:5px 7px;font-size:12px;min-width:0;";
        form.append(l, i);
        return i;
    };
    const url = field("Base URL", "c2c-ep-url", "url", "https://my-server.example.com/v1");
    const model = field("Model id", "c2c-ep-model", "text", "as the server names it");
    const key = field("API key", "c2c-ep-key", "password", "optional - stored in your OS credential store");
    const name = field("Name", "c2c-ep-name", "text", "shown in the backend list");
    const note = document.createElement("p");
    note.style.cssText = "grid-column:1/3;color:var(--c2c-sub);font-size:11px;margin:4px 0 0;";
    note.textContent = "Requests to a server on another machine count as online: text is redacted first, and " +
                       "automatic error explanations ask before sending.";
    form.appendChild(note);
    const ok = await modal({ title: "Add an OpenAI-compatible endpoint", body: form,
                             buttons: [{ label: "Cancel", value: false }, { label: "Add", value: true, primary: true }] });
    if (!ok) return false;
    const base = url.value.trim().replace(/\/+$/, "");
    if (!/^https?:\/\/[^\s]+$/i.test(base)) { await c2cAlert("The base URL must start with http:// or https://"); return false; }
    if (key.value.trim()) await apiPost("/c2c/ai/keys/set", { name: "CUSTOM_OPENAI_API_KEY", value: key.value.trim() });
    const cfg = await apiGet("/c2c/ai/config");
    cfg.backends = (cfg.backends || []).filter(b => b.id !== "cloud.custom");
    cfg.backends.push({ kind: "openai_compatible", id: "cloud.custom", base_url: base,
                        model: model.value.trim() || "auto", display_name: name.value.trim() || base,
                        enabled: true });
    await apiPost("/c2c/ai/config", cfg);
    return true;
}

function preBlock(text) {
    const pre = document.createElement("pre");
    pre.textContent = text;
    pre.style.cssText =
        `background:var(--c2c-bg2);border:1px solid var(--c2c-border);border-radius:4px;
         padding:10px;font-size:11px;white-space:pre-wrap;color:var(--c2c-sub);
         max-height:280px;overflow:auto;line-height:1.45;font-family:ui-monospace,monospace;`;
    return pre;
}

// ================================================================== Wizard
async function runFirstRunWizard() {
    // Step 1 — Welcome
    const start = await modal({
        title: "Welcome to C2C AI (v2.0-dev)",
        body:
`<p>C2C v2.0 adds AI-powered helpers across many features. Every AI call goes
through one router — pick <b>Cloud</b>, <b>Local</b>, or let it auto-choose
per feature. You can change this any time in <i>Settings → C2C ▸ AI Backends</i>.</p>
<p style="background:var(--c2c-bg2);border-left:3px solid var(--c2c-mauve);
         padding:8px 10px;margin:6px 0;border-radius:3px;">
<b>Good news:</b> the built-in <b>error explainer</b> (82 hand-curated patterns + live
tensor-shape introspection) is already active and needs <i>zero</i> setup. Adding
a backend below just upgrades it from rule-based to plain-English AI replies.</p>
<p style="color:var(--c2c-sub)">This wizard will:
 1. Detect any local AI servers (Ollama, LM Studio, llama.cpp).
 2. Offer to import any API keys you have in a text file.
 3. Save a starting configuration. Nothing is sent anywhere until you actually use an AI feature.</p>`,
        buttons: [
            { label: "Skip — I'll set up later", value: "skip" },
            { label: "Continue", value: "go", primary: true },
        ],
    });
    if (start !== "go") {
        await apiPost("/c2c/ai/config", { version:1, backends:[], first_run_completed:true });
        app.ui?.settings?.setSettingValue(SETTING_FIRSTRUN, true);
        return;
    }

    // Step 2 — Detect local
    let detect;
    try {
        detect = await apiGet("/c2c/ai/local/detect");
    } catch (e) {
        detect = { servers: [] };
    }
    const localList = detect.servers || [];
    const localBody = document.createElement("div");
    if (localList.length === 0) {
        // W5a: no external server needed — the pack ships a built-in llama.cpp
        // Tier-2. Offer the one-click Qwen3.5-4B download right here.
        localBody.innerHTML =
            `<p>No local AI servers detected on the usual ports
             (Ollama:11434, LM Studio:1234, llama.cpp:8080, vLLM:8000).</p>
             <p><b>Built-in local AI (no server needed):</b> download
             <b>Qwen3.5-4B</b> (Opus-reasoning distill, Apache-2.0, ~2.5&nbsp;GB,
             runs on CPU — zero VRAM) and error explanations, node help and
             workflow suggestions work fully offline.</p>`;
        const dlRow = document.createElement("div");
        dlRow.style.cssText = "margin:8px 0;display:flex;gap:8px;align-items:center;";
        const dlBtn = document.createElement("button");
        dlBtn.textContent = "⬇ Download local AI model (2.5 GB)";
        dlBtn.style.cssText = "padding:6px 12px;border-radius:6px;cursor:pointer;";
        const dlStat = document.createElement("span");
        dlStat.style.cssText = "color:var(--c2c-sub);font-size:11px;";
        dlRow.appendChild(dlBtn); dlRow.appendChild(dlStat);
        localBody.appendChild(dlRow);
        let pollTimer = null;
        dlBtn.onclick = async () => {
            dlBtn.disabled = true;
            try {
                const r = await apiPost("/c2c/ai/local_model/download", {});
                if (r.status === "already_present") {
                    dlStat.textContent = "✓ already installed: " + (r.path || "");
                    return;
                }
                dlStat.textContent = "starting…";
                pollTimer?.cancel();
                pollTimer = getRuntime().every("ai.local.dl", 1500, async () => {
                    try {
                        const s = await apiGet("/c2c/ai/local_model/status");
                        const d = s.download || {};
                        if (d.error) {
                            dlStat.textContent = "✗ " + d.error;
                            pollTimer?.cancel(); dlBtn.disabled = false;
                        } else if (s.model_present && !d.downloading) {
                            dlStat.textContent = "✓ installed — local AI is ready";
                            pollTimer?.cancel();
                        } else if (d.downloading) {
                            const pct = Math.round((d.progress || 0) * 100);
                            const gb = ((d.bytes_done || 0) / 1e9).toFixed(2);
                            dlStat.textContent = `downloading… ${pct}% (${gb} GB)`;
                        }
                    } catch (_) {}
                }, { ambient: false });
            } catch (e) {
                dlStat.textContent = "✗ " + (e && e.message || "request failed");
                dlBtn.disabled = false;
            }
        };
    } else {
        localBody.innerHTML =
            `<p>Local AI servers detected:</p>
             <ul>${localList.map(s =>
                `<li><b>${s.name}</b> @ ${s.base_url}
                 ${s.models?.length ? `<div style="color:var(--c2c-sub);font-size:11px">
                 models: ${s.models.slice(0,3).join(", ")}${s.models.length>3 ? "…" : ""}</div>` : ""}</li>`).join("")}</ul>`;
    }
    const continueLocal = await modal({
        title: "Step 1 of 3 — Local servers",
        body: localBody,
        buttons: [{ label: "Continue", value: true, primary: true }],
    });
    void continueLocal;

    // Step 3 — Import keys from txt
    const pathInput = document.createElement("input");
    Object.assign(pathInput, { type: "text", placeholder: "Full path of the text file, for example C:\\keys.txt" });
    pathInput.setAttribute("aria-label", "Full path of the text file with your API keys");
    pathInput.style.cssText = "width:100%;box-sizing:border-box;padding:6px 8px;border-radius:5px;font:inherit;" +
        "background:var(--c2c-bg);color:var(--c2c-fg);border:1px solid var(--c2c-border)";
    const importChoice = await modal({
        title: "Step 2 of 3 — API Keys",
        body: (() => {
            const div = document.createElement("div");
            div.innerHTML =
                `<p>Cloud providers need API keys. If you keep yours in a text file, C2C can read it and
                 store them in your OS credential store (encrypted at rest).</p>`;
            div.appendChild(pathInput);
            div.appendChild(preBlock(VERBATIM_KEYCHAIN_NOTICE));
            return div;
        })(),
        buttons: [
            { label: "Skip", value: "skip" },
            { label: "Enter keys manually later", value: "skip" },
            { label: "Import from txt", value: "import", primary: true },
        ],
    });

    let imported = [];
    const txtPath = pathInput.value.trim().replace(/^"|"$/g, "");
    if (importChoice === "import" && txtPath) {
        try {
            const res = await apiPost("/c2c/ai/keys/import_txt", { path: txtPath });
            imported = res.imported || [];
        } catch (exc) {
            await modal({
                title: "Import failed",
                body: `<p style="color:var(--c2c-red)">${String(exc.message || exc)}</p>
                       <p style="color:var(--c2c-sub)">You can paste keys manually under
                       <i>Settings → C2C ▸ AI Backends → Keys</i>.</p>`,
                buttons: [{ label: "Continue", value: true, primary: true }],
            });
        }
        if (imported.length > 0) {
            const del = await modal({
                title: "Imported successfully",
                body: `<p>Stored in keychain:</p><ul>${imported.map(k => `<li><code>${k}</code></li>`).join("")}</ul>
                       <p>Delete the original text file now? (recommended — the keys are now safer in the credential store)</p>`,
                buttons: [
                    { label: "Keep .txt file", value: "keep" },
                    { label: "Delete .txt file", value: "delete", primary: true },
                ],
            });
            if (del === "delete") {
                // We don't have a backend route for file delete (out of scope for v1).
                // Surface a clear instruction instead so the user can rm it themselves.
                await modal({
                    title: "Delete the file",
                    body: `<p>To finish, please delete the file manually:</p>
                           <p><code>${escAttr(txtPath)}</code></p>
                           <p style="color:var(--c2c-sub)">C2C deliberately won't auto-delete user files.</p>`,
                    buttons: [{ label: "Done", value: true, primary: true }],
                });
            }
        }
    }

    // Step 4 — Build initial config
    const haveKeys = await apiGet("/c2c/ai/keys/list").catch(() => ({ keys: [] }));
    const startCfg = { version:1, backends:[], first_run_completed:true };
    if (haveKeys.keys?.includes("ANTHROPIC_API_KEY")) {
        startCfg.backends.push({ kind:"anthropic", id:"cloud.anthropic",
            model:"claude-sonnet-5-5", enabled:true });
    }
    if (haveKeys.keys?.includes("OPENAI_API_KEY")) {
        startCfg.backends.push({ kind:"openai", id:"cloud.openai",
            model:"gpt-4o-mini", enabled:true });
    }
    if (haveKeys.keys?.includes("QWEN_API_KEY")) {
        startCfg.backends.push({ kind:"qwen", id:"cloud.qwen",
            model:"qwen-max-latest", enabled:false });
    }
    if (haveKeys.keys?.includes("OPENROUTER_API_KEY")) {
        startCfg.backends.push({ kind:"openrouter", id:"cloud.openrouter",
            model:"anthropic/claude-3.5-sonnet", enabled:false });
    }
    if (haveKeys.keys?.includes("GEMINI_API_KEY")) {
        startCfg.backends.push({ kind:"gemini", id:"cloud.gemini",
            model:"gemini-3.6-flash", enabled:true });
    }
    if (haveKeys.keys?.includes("COHERE_API_KEY")) {
        startCfg.backends.push({ kind:"cohere", id:"cloud.cohere",
            model:"command-r-08-2024", enabled:false });
    }
    // Azure OpenAI is NOT auto-enabled at first-run even when the key is
    // present because it additionally requires endpoint + deployment name
    // that we can't auto-detect. The user adds it manually in the editor.
    (detect.servers || []).slice(0, 2).forEach(srv => {
        startCfg.backends.push({
            kind:"local", id:srv.id, display_name:srv.name,
            base_url:srv.base_url,
            model: srv.models?.[0] || "auto",
            max_context: 32768, enabled:true,
        });
    });

    await apiPost("/c2c/ai/config", startCfg);
    await modal({
        title: "Step 3 of 3 — Ready",
        body: `<p>Initial config saved:</p>
               <ul>${startCfg.backends.map(b => `<li>${b.kind} — <code>${b.id}</code>${b.enabled ? "" : " (disabled)"}</li>`).join("") || "<li>(none yet — the built-in explainer still works)</li>"}</ul>
               <p style="color:var(--c2c-sub)">Tweak any time under <i>Settings → C2C ▸ AI Backends</i>.</p>
               <p style="border-top:1px solid var(--c2c-border);padding-top:6px;margin-top:6px;
                         color:var(--c2c-sub);font-size:11px;">
               Tip: open <i>Doctor → Explain</i> at any time to see a plain-English
               health report (works even with no backends configured).</p>`,
        buttons: [{ label: "Finish", value: true, primary: true }],
    });
    app.ui?.settings?.setSettingValue(SETTING_FIRSTRUN, true);
    window.__C2C_AI_HUD__?.refresh?.();
}

// ============================================================== sidebar tab
function buildSettingsView(root) {
    root.innerHTML = "";
    root.style.cssText =
        `padding:12px;color:var(--c2c-fg);background:var(--c2c-bg);
         font-family:ui-sans-serif,system-ui,sans-serif;font-size:12px;height:100%;
         overflow:auto;`;

    const header = document.createElement("div");
    header.innerHTML =
        `<h3 style="margin:0 0 4px;color:var(--c2c-mauve);text-transform:uppercase;
                    letter-spacing:0.6px;font-size:13px;">C2C AI Backends</h3>
         <div style="color:var(--c2c-sub);font-size:11px;margin-bottom:10px;">
            One spine. Cloud and Local share the same router.
         </div>`;
    root.appendChild(header);

    const sections = document.createElement("div");
    root.appendChild(sections);

    async function refresh() {
        sections.innerHTML = "<div style='color:var(--c2c-sub)'>loading…</div>";
        let st, cfg;
        try {
            [st, cfg] = await Promise.all([apiGet("/c2c/ai/status"), apiGet("/c2c/ai/config")]);
        } catch (exc) {
            sections.innerHTML =
                `<div style="color:var(--c2c-red)">Could not load status: ${exc.message}</div>`;
            return;
        }

        sections.innerHTML = "";

        // ----- Backends section
        const sec1 = document.createElement("section");
        sec1.innerHTML = `<h4 style="color:var(--c2c-blue);margin:8px 0 6px;font-size:12px;">Backends</h4>`;
        const tbl = document.createElement("table");
        tbl.style.cssText = "width:100%;border-collapse:collapse;font-size:11px;";
        tbl.innerHTML =
            `<thead><tr>
               <th style="text-align:left;padding:4px;border-bottom:1px solid var(--c2c-border)">id</th>
               <th style="text-align:left;padding:4px;border-bottom:1px solid var(--c2c-border)">model</th>
               <th style="padding:4px;border-bottom:1px solid var(--c2c-border)">health</th>
               <th style="padding:4px;border-bottom:1px solid var(--c2c-border)">enabled</th>
               <th style="padding:4px;border-bottom:1px solid var(--c2c-border)"></th>
             </tr></thead>`;
        const tbody = document.createElement("tbody");
        (st.backends || []).forEach(b => {
            const tr = document.createElement("tr");
            tr.innerHTML =
                `<td style="padding:4px;border-bottom:1px solid var(--c2c-border)">
                   <span style="color:${b.tier==="cloud"?"var(--c2c-blue)":"var(--c2c-green)"}">${b.tier==="cloud"?"☁":"💻"}</span>
                   ${b.id}<div style="color:var(--c2c-sub);font-size:10px">${b.display_name}</div></td>
                 <td style="padding:4px;border-bottom:1px solid var(--c2c-border)" class="c2c-model-cell" data-id="${b.id}" data-current="${escAttr(b.model || "")}">
                   <span style="color:var(--c2c-sub)">${b.model}</span></td>
                 <td style="padding:4px;border-bottom:1px solid var(--c2c-border);text-align:center;
                     color:${b.health?.ok ? "var(--c2c-green)" : "var(--c2c-red)"}">
                   ${b.health?.ok ? "ok" : "down"}
                   <div style="color:var(--c2c-sub);font-size:10px">${b.health?.last_rtt_ms ?? "?"}ms</div></td>
                 <td style="padding:4px;border-bottom:1px solid var(--c2c-border);text-align:center">
                   <input type="checkbox" data-id="${b.id}" class="c2c-en" ${b.enabled?"checked":""}></td>
                 <td style="padding:4px;border-bottom:1px solid var(--c2c-border)">
                   <button data-id="${b.id}" class="c2c-test" style="background:var(--c2c-bg2);color:var(--c2c-fg);
                     border:1px solid var(--c2c-border);border-radius:3px;padding:2px 8px;cursor:pointer;font-size:10px">test</button>
                   <button data-id="${b.id}" data-move="-1" class="c2c-move" title="Try this backend earlier"
                     style="background:none;border:none;color:var(--c2c-sub);cursor:pointer;font-size:11px;padding:0 2px">▲</button><button
                     data-id="${b.id}" data-move="1" class="c2c-move" title="Try this backend later"
                     style="background:none;border:none;color:var(--c2c-sub);cursor:pointer;font-size:11px;padding:0 2px">▼</button></td>`;
            tbody.appendChild(tr);
        });
        tbl.appendChild(tbody);
        // L6.06: per-tier health at a glance + the order backends are tried in (within a tier)
        const tiers = {};
        for (const b of st.backends || []) {
            const t = tiers[b.tier] || (tiers[b.tier] = { ok: 0, n: 0 });
            if (b.enabled) { t.n += 1; if (b.health?.ok) t.ok += 1; }
        }
        const tierLine = document.createElement("div");
        tierLine.className = "c2c-tier-health";
        tierLine.style.cssText = "margin-top:6px;display:flex;gap:6px;flex-wrap:wrap;font-size:10.5px;";
        for (const [tier, label] of [["local", "On this computer"], ["cloud", "Online"], ["deterministic", "Offline rules"]]) {
            const t = tiers[tier];
            if (!t) continue;
            const chip = document.createElement("span");
            const good = t.n > 0 && t.ok === t.n, none = t.ok === 0;
            chip.style.cssText = `padding:2px 8px;border-radius:10px;border:1px solid var(--c2c-border);` +
                `color:${good ? "var(--c2c-green)" : none ? "var(--c2c-red)" : "var(--c2c-yellow)"};`;
            chip.textContent = `${label}: ${t.ok}/${t.n} healthy`;
            tierLine.appendChild(chip);
        }
        sec1.appendChild(tierLine);
        tbody.querySelectorAll("button.c2c-move").forEach(btn => {
            btn.addEventListener("click", async () => {
                const ids = (st.backends || []).map(b => b.id);
                const cfgNow = await apiGet("/c2c/ai/config");
                const order = (cfgNow.fallback_order || []).filter(x => ids.includes(x));
                for (const x of ids) if (!order.includes(x)) order.push(x);
                const i = order.indexOf(btn.dataset.id), j = i + Number(btn.dataset.move);
                if (i < 0 || j < 0 || j >= order.length) return;
                [order[i], order[j]] = [order[j], order[i]];
                cfgNow.fallback_order = order;
                await apiPost("/c2c/ai/config", cfgNow);
                refresh();
            });
        });
        sec1.appendChild(tbl);

        const btnRow = document.createElement("div");
        btnRow.style.cssText = "margin-top:8px;display:flex;gap:6px;flex-wrap:wrap;";
        ["Refresh probes", "Re-run wizard", "Add endpoint…"].forEach(label => {
            const b = document.createElement("button");
            b.textContent = label;
            b.style.cssText =
                `background:var(--c2c-bg2);color:var(--c2c-fg);border:1px solid var(--c2c-border);
                 border-radius:4px;padding:4px 10px;cursor:pointer;font-size:11px;`;
            b.onclick = async () => {
                if (label === "Refresh probes") { await apiPost("/c2c/ai/probe"); refresh(); }
                else if (label === "Add endpoint…") {
                    try { if (await addEndpointDialog()) refresh(); }
                    catch (exc) { c2cAlert(`Could not add the endpoint: ${exc.message || exc}`); }
                }
                else { await runFirstRunWizard(); refresh(); }
            };
            btnRow.appendChild(b);
        });
        // Show "Pop out right" only when this view is NOT already hosted in
        // the right dock (otherwise the button is redundant and the click
        // would simply close the dock via the toggle).
        if (!root.closest?.(`#${RIGHT_DOCK_ID}`)) {
            const popBtn = document.createElement("button");
            popBtn.textContent = "Pop out → right dock";
            popBtn.title = "Open the AI panel as a floating window on the right (Ctrl+Alt+A)";
            popBtn.style.cssText =
                `background:var(--c2c-bg2);color:var(--c2c-fg);border:1px solid var(--c2c-border);
                 border-radius:4px;padding:4px 10px;cursor:pointer;font-size:11px;margin-left:auto;`;
            popBtn.onclick = () => {
                try { openRightDock(); }
                catch (exc) { console.error("[c2c.ai] openRightDock failed:", exc); }
            };
            btnRow.appendChild(popBtn);
        }
        sec1.appendChild(btnRow);
        sections.appendChild(sec1);

        tbody.querySelectorAll("input.c2c-en").forEach(cb => {
            cb.addEventListener("change", async (e) => {
                const id = e.target.dataset.id;
                const newCfg = await apiGet("/c2c/ai/config");
                const entry = (newCfg.backends || []).find(x => x.id === id);
                if (entry) { entry.enabled = e.target.checked; await apiPost("/c2c/ai/config", newCfg); refresh(); }
            });
        });
        tbody.querySelectorAll("button.c2c-test").forEach(b => {
            b.addEventListener("click", async () => {
                b.textContent = "…";
                try {
                    const r = await apiPost("/c2c/ai/backends/test", { id: b.dataset.id });
                    b.textContent = r.ok ? "ok" : "fail";
                    setTimeout(() => { b.textContent = "test"; refresh(); }, 1500);
                } catch (exc) {
                    b.textContent = "err"; setTimeout(() => b.textContent = "test", 1500);
                }
            });
        });

        // --- model-picker hydration (P0.7-2b) -----------------------------
        // For each backend row, fetch the candidate-model list lazily (one
        // request per backend, in parallel) and replace the static label
        // with a <select>. On change, GET /c2c/ai/config, patch entry.model
        // for the matching backend, POST it back, then refresh.
        tbody.querySelectorAll("td.c2c-model-cell").forEach(async (cell) => {
            const id = cell.dataset.id;
            const current = cell.dataset.current || "";
            let res;
            try {
                res = await apiGet(`/c2c/ai/backends/${encodeURIComponent(id)}/models`);
            } catch (_exc) {
                return; // leave static label in place; backend may be unreachable
            }
            const models = Array.isArray(res?.models) ? res.models : [];
            // L6.03: always a picker - with "Other model id…" so a model the list does not show (new, private,
            // fine-tuned, or a server that does not list its models) can be typed in
            const sel = document.createElement("select");
            sel.dataset.id = id;
            sel.className = "c2c-model-select";
            sel.style.cssText =
                `background:var(--c2c-bg2);color:var(--c2c-fg);border:1px solid var(--c2c-border);
                 border-radius:3px;padding:2px 4px;font-size:11px;max-width:220px;`;
            // ensure current model is always present so the active selection
            // never disappears even if the backend dropped it from /models.
            const seen = new Set();
            const ordered = [];
            if (current) { seen.add(current); ordered.push(current); }
            for (const m of models) { if (!seen.has(m)) { seen.add(m); ordered.push(m); } }
            for (const m of ordered) {
                const opt = document.createElement("option");
                opt.value = m; opt.textContent = m;
                if (m === current) opt.selected = true;
                sel.appendChild(opt);
            }
            const other = document.createElement("option");
            other.value = "__c2c_other__";
            other.textContent = "Other model id…";
            sel.appendChild(other);
            sel.addEventListener("change", async (e) => {
                let next = e.target.value;
                if (next === "__c2c_other__") {
                    const typed = window.prompt("Model id exactly as the provider names it (e.g. claude-sonnet-5-5):",
                                                current);
                    next = (typed || "").trim();
                    if (!next || next === current) { e.target.value = current; return; }
                }
                if (!next || next === current) return;
                e.target.disabled = true;
                try {
                    const cfgNow = await apiGet("/c2c/ai/config");
                    const entry = (cfgNow.backends || []).find(x => x.id === id);
                    if (!entry) throw new Error(`backend ${id} missing from config`);
                    entry.model = next;
                    await apiPost("/c2c/ai/config", cfgNow);
                    refresh();
                } catch (exc) {
                    e.target.disabled = false;
                    e.target.value = current;
                    console.error("[c2c.ai] model swap failed:", exc);
                    c2cAlert(`Could not switch model: ${exc.message || exc}`);
                }
            });
            cell.innerHTML = "";
            cell.appendChild(sel);
        });

        // ----- Routing section
        const sec2 = document.createElement("section");
        sec2.innerHTML = `<h4 style="color:var(--c2c-blue);margin:14px 0 6px;font-size:12px;">Per-feature routing</h4>`;
        // L6.06: one preferred tier for every feature; a per-feature choice below still wins, and features that
        // must stay local (or rule-only) keep that whatever is picked here
        const gRow = document.createElement("div");
        gRow.style.cssText = "display:flex;align-items:center;gap:8px;margin-bottom:6px;font-size:11px;flex-wrap:wrap;";
        const gLabel = document.createElement("label");
        gLabel.htmlFor = "c2c-global-policy";
        gLabel.textContent = "Preferred for all features:";
        const gSel = document.createElement("select");
        gSel.id = "c2c-global-policy";
        gSel.style.cssText = "background:var(--c2c-bg2);color:var(--c2c-fg);border:1px solid var(--c2c-border);" +
                             "border-radius:3px;font-size:11px;padding:2px 4px;";
        for (const [v, t] of [["", "each feature's default"], ["prefer_local", "this computer first"],
                              ["local_only", "this computer only (nothing goes online)"], ["auto", "cheapest"],
                              ["prefer_cloud", "online first"], ["cloud_only", "online only"]]) {
            const o = document.createElement("option");
            o.value = v; o.textContent = t; o.selected = (st.global_policy || "") === v;
            gSel.appendChild(o);
        }
        gSel.addEventListener("change", async () => {
            await apiPost("/c2c/ai/policy", { global: gSel.value || null });
            refresh();
        });
        gRow.append(gLabel, gSel);
        sec2.appendChild(gRow);
        const policyTbl = document.createElement("table");
        policyTbl.style.cssText = "width:100%;border-collapse:collapse;font-size:11px;";
        (st.policies || []).forEach(p => {
            const tr = document.createElement("tr");
            const sel = `<select data-feature="${p.feature}" class="c2c-policy" style="background:var(--c2c-bg2);color:var(--c2c-fg);border:1px solid var(--c2c-border);border-radius:3px;font-size:11px;padding:2px 4px;">
              ${["", "auto","prefer_local","prefer_cloud","cloud_only","local_only"].map(v =>
                `<option value="${v}" ${(p.override||"")===v ? "selected" : ""}>${v||"(use default)"}</option>`).join("")}
            </select>`;
            tr.innerHTML =
                `<td style="padding:4px;border-bottom:1px solid var(--c2c-border)">${p.feature}</td>
                 <td style="padding:4px;border-bottom:1px solid var(--c2c-border);color:var(--c2c-sub);font-size:10px">default: ${p.default}</td>
                 <td style="padding:4px;border-bottom:1px solid var(--c2c-border)">${sel}</td>
                 <td style="padding:4px;border-bottom:1px solid var(--c2c-border);color:var(--c2c-mauve)">→ ${p.effective}</td>`;
            policyTbl.appendChild(tr);
        });
        sec2.appendChild(policyTbl);
        sections.appendChild(sec2);
        policyTbl.querySelectorAll("select.c2c-policy").forEach(sel => {
            sel.addEventListener("change", async () => {
                await apiPost("/c2c/ai/policy", {
                    feature: sel.dataset.feature,
                    policy: sel.value || null,
                });
                refresh();
            });
        });

        // ----- Cost section
        const sec3 = document.createElement("section");
        const cost = st.cost || {};
        sec3.innerHTML =
            `<h4 style="color:var(--c2c-blue);margin:14px 0 6px;font-size:12px;">Daily budget</h4>
             <div>$${(cost.today_cost_usd ?? 0).toFixed(4)} / cap $${(cost.cap_usd ?? 0).toFixed(2)}
                  (${cost.today_calls ?? 0} calls today)</div>
             <div style="margin-top:8px">
               <label style="color:var(--c2c-sub);font-size:11px">Daily cap (USD):</label>
               <input id="c2c-cap" type="number" step="0.05" min="0" value="${cost.cap_usd ?? 1.0}"
                      style="background:var(--c2c-bg2);color:var(--c2c-fg);border:1px solid var(--c2c-border);
                             border-radius:3px;padding:2px 6px;width:80px;font-size:11px;margin-left:6px"/>
               <button id="c2c-cap-save" style="background:var(--c2c-bg2);color:var(--c2c-fg);border:1px solid var(--c2c-border);
                       border-radius:3px;padding:2px 10px;cursor:pointer;font-size:11px;margin-left:6px">save</button>
             </div>`;
        sections.appendChild(sec3);
        sec3.querySelector("#c2c-cap-save").onclick = async () => {
            const usd = parseFloat(sec3.querySelector("#c2c-cap").value);
            if (!isFinite(usd) || usd < 0) return;
            await apiPost("/c2c/ai/cost/cap", { usd });
            refresh();
        };

        // ----- Local GGUF (text_encoders/) section — B1
        // Pulls the live list of GGUF files from ComfyUI's `text_encoders`
        // folder via /c2c/ai/text_encoders/list and lets the user add one
        // as a `text_encoder_local` backend without editing ai_config.json
        // by hand.
        const sec4 = document.createElement("section");
        sec4.innerHTML =
            `<h4 style="color:var(--c2c-blue);margin:14px 0 6px;font-size:12px;">
                Local GGUF (text_encoders/)
             </h4>
             <div id="c2c-te-status" style="color:var(--c2c-sub);font-size:11px;
                  margin-bottom:6px;">scanning…</div>
             <div id="c2c-te-controls" style="display:flex;gap:6px;flex-wrap:wrap;
                  align-items:center;"></div>
             <div id="c2c-te-roots" style="color:var(--c2c-sub);font-size:10px;
                  margin-top:6px;"></div>`;
        sections.appendChild(sec4);

        (async () => {
            let te;
            try {
                te = await apiGet("/c2c/ai/text_encoders/list");
            } catch (exc) {
                sec4.querySelector("#c2c-te-status").innerHTML =
                    `<span style="color:var(--c2c-red)">scan failed: ${exc.message}</span>`;
                return;
            }
            const statusEl = sec4.querySelector("#c2c-te-status");
            const ctrlEl   = sec4.querySelector("#c2c-te-controls");
            const rootsEl  = sec4.querySelector("#c2c-te-roots");
            const items = te.items || [];
            const haveLib = !!te.llamacpp_available;
            const counts = te.counts || {};
            const chatItems = items.filter(it => it.chat_capable || it.core_chat);

            // Status line: lib availability + breakdown.
            statusEl.innerHTML =
                `${haveLib
                    ? `<span style="color:var(--c2c-green)">✓ llama-cpp-python installed</span>`
                    : `<span style="color:var(--c2c-red)">✗ llama-cpp-python not installed</span> ` +
                      `<code style="color:var(--c2c-sub)">pip install llama-cpp-python</code>`}
                 · <span>${items.length} file${items.length===1?"":"s"} total</span>
                 · <span style="color:var(--c2c-green)">${counts.chat_capable ?? 0} GGUF</span>
                 · <span style="color:var(--c2c-sub)">${counts.encoder ?? 0} encoder</span>
                 ${(counts.other ?? 0) > 0
                    ? `· <span style="color:var(--c2c-sub)">${counts.other} other</span>`
                    : ""}`;

            // Roots line.
            rootsEl.innerHTML = `Scanned folders: ${
                (te.roots || []).map(r => `<code>${r}</code>`).join(" · ") || "(none)"
            }`;

            // The "model_file" the active local.llamacpp backend points at,
            // if any — pre-select it in the combo.
            const existing = (cfg.backends || []).find(
                e => e.kind === "text_encoder_local",
            );

            if (items.length === 0) {
                ctrlEl.innerHTML =
                    `<span style="color:var(--c2c-sub);font-size:11px">
                        Drop a *.gguf model into the folder above and click Rescan.
                     </span>`;
            } else {
                const sel = document.createElement("select");
                sel.style.cssText =
                    `background:var(--c2c-bg2);color:var(--c2c-fg);
                     border:1px solid var(--c2c-border);border-radius:3px;
                     font-size:11px;padding:2px 4px;max-width:340px;`;
                items.forEach(it => {
                    const o = document.createElement("option");
                    o.value = it.name;
                    const mb = it.size_bytes
                        ? ` (${(it.size_bytes / (1024 * 1024)).toFixed(0)} MB)`
                        : "";
                    const badge =
                        it.kind === "gguf"     ? "[GGUF]"    :
                        it.kind === "encoder"  ? (it.core_chat ? "[encoder · ComfyUI can chat]" : "[encoder]")
                                               : "[other]";
                    o.textContent = `${badge} ${it.name}${mb}`;
                    if (!it.chat_capable && !it.core_chat) {
                        o.disabled = true;
                        // L6.02: the header scan says what this encoder is and whether ComfyUI's own text
                        // generation can chat with it (chatting through it arrives with the next slice)
                        o.title = it.core_why
                            ? `${it.family ? it.family + " · " : ""}${it.params_b ? it.params_b + " B params · " : ""}` +
                              `${it.vision ? "vision · " : ""}${it.core_why}`
                            : it.kind === "encoder"
                                ? "Diffusion text-encoder (T5/CLIP). Used by image " +
                                  "pipelines — not loadable as an in-process chat LLM."
                                : "Not a recognised model file.";
                    }
                    if (existing && existing.model_file === it.name) {
                        o.selected = true;
                    }
                    sel.appendChild(o);
                });
                // Ensure the initial selection lands on a chat-capable option
                // if nothing was pre-selected and any exist.
                if (!existing && chatItems.length) {
                    sel.value = chatItems[0].name;
                }
                ctrlEl.appendChild(sel);

                const apply = document.createElement("button");
                apply.textContent = existing ? "Update" : "Add as backend";
                apply.style.cssText =
                    `background:var(--c2c-bg2);color:var(--c2c-fg);
                     border:1px solid var(--c2c-border);border-radius:3px;
                     padding:2px 10px;cursor:pointer;font-size:11px;`;
                const disabledReason = chatItems.length === 0
                    ? "No model here can chat: a GGUF file (llama.cpp) or a text encoder ComfyUI can chat with is needed"
                    : "";
                apply.disabled = !!disabledReason;
                apply.title = disabledReason;
                const flash = (msg) => {
                    apply.textContent = msg;
                    setTimeout(() => { apply.textContent = existing ? "Update" : "Add as backend"; }, 1800);
                };
                apply.onclick = async () => {
                    // Guard: only allow chat-capable models through.
                    const picked = items.find(it => it.name === sel.value);
                    if (!picked || (!picked.chat_capable && !picked.core_chat)) {
                        flash("Cannot chat with this file");
                        return;
                    }
                    const newCfg = await apiGet("/c2c/ai/config");
                    newCfg.backends = newCfg.backends || [];
                    if (picked.core_chat) {
                        // L6.02 S2: ComfyUI's own text generation on a .safetensors encoder (no llama.cpp needed)
                        let ce = newCfg.backends.find(e => e.kind === "core_text_encoder");
                        if (ce) {
                            ce.model_file = picked.name;
                            ce.enabled = true;
                        } else {
                            newCfg.backends.push({ kind: "core_text_encoder", id: "local.core_te",
                                                   display_name: "ComfyUI text encoder", model_file: picked.name,
                                                   keep_loaded_min: 5, enabled: true });
                        }
                        await apiPost("/c2c/ai/config", newCfg);
                        refresh();
                        return;
                    }
                    if (!haveLib) {
                        flash("Install llama-cpp-python first");
                        return;
                    }
                    let entry = newCfg.backends.find(
                        e => e.kind === "text_encoder_local",
                    );
                    if (entry) {
                        entry.model_file = sel.value;
                        entry.enabled = true;
                    } else {
                        newCfg.backends.push({
                            kind: "text_encoder_local",
                            id: "local.llamacpp",
                            display_name: "Local GGUF (llama.cpp)",
                            model_file: sel.value,
                            n_ctx: 8192,
                            n_gpu_layers: -1,
                            enabled: true,
                        });
                    }
                    await apiPost("/c2c/ai/config", newCfg);
                    refresh();
                };
                ctrlEl.appendChild(apply);
            }

            // L6.02 S4: Hugging Face model folders under models/LLM (transformers, local files only)
            const hf = te.hf_folders || [];
            if (hf.length) {
                const row = document.createElement("div");
                row.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-top:6px;";
                const hsel = document.createElement("select");
                hsel.style.cssText =
                    `background:var(--c2c-bg2);color:var(--c2c-fg);border:1px solid var(--c2c-border);
                     border-radius:3px;font-size:11px;padding:2px 4px;max-width:340px;`;
                const current = (cfg.backends || []).find(e => e.kind === "hf_local");
                hf.forEach(f => {
                    const o = document.createElement("option");
                    o.value = f.name;
                    o.textContent = `[folder${f.can_chat ? " · can chat" : ""}] ${f.name}` +
                        (f.params_b ? ` (~${f.params_b} B)` : "") + (f.size_gb ? ` ${f.size_gb} GB` : "");
                    o.disabled = !f.can_chat;
                    o.title = f.why || "";
                    if (current && current.model_dir === f.name) o.selected = true;
                    hsel.appendChild(o);
                });
                const firstOk = hf.find(f => f.can_chat);
                if (!current && firstOk) hsel.value = firstOk.name;
                const hbtn = document.createElement("button");
                hbtn.textContent = current ? "Update folder" : "Add folder as backend";
                hbtn.style.cssText =
                    `background:var(--c2c-bg2);color:var(--c2c-fg);border:1px solid var(--c2c-border);
                     border-radius:3px;padding:2px 10px;cursor:pointer;font-size:11px;`;
                hbtn.disabled = !firstOk;
                hbtn.title = firstOk ? "Runs on the CPU with transformers; nothing is downloaded"
                                     : "No folder here holds a chat model";
                hbtn.onclick = async () => {
                    const picked = hf.find(f => f.name === hsel.value);
                    if (!picked || !picked.can_chat) return;
                    const newCfg = await apiGet("/c2c/ai/config");
                    newCfg.backends = newCfg.backends || [];
                    let e = newCfg.backends.find(x => x.kind === "hf_local");
                    if (e) { e.model_dir = picked.name; e.enabled = true; }
                    else newCfg.backends.push({ kind: "hf_local", id: "local.hf", display_name: "Local model folder",
                                                model_dir: picked.name, device: "cpu", keep_loaded_min: 5,
                                                enabled: true });
                    await apiPost("/c2c/ai/config", newCfg);
                    refresh();
                };
                const lab = document.createElement("span");
                lab.style.cssText = "color:var(--c2c-sub);font-size:11px;";
                lab.textContent = "Model folders (models/LLM):";
                row.append(lab, hsel, hbtn);
                sec4.appendChild(row);
            }

            // L6.09: catalog model folders (pinned, hash-checked) downloaded on an explicit click into models/LLM
            try {
                const cat = await apiGet("/c2c/ai/hf_catalog");
                const todo = (cat.models || []).filter(m => !m.installed);
                if (todo.length) {
                    const drow = document.createElement("div");
                    drow.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-top:6px;";
                    const dlab = document.createElement("span");
                    dlab.style.cssText = "color:var(--c2c-sub);font-size:11px;";
                    dlab.textContent = "Download a model folder:";
                    const dsel = document.createElement("select");
                    dsel.style.cssText =
                        `background:var(--c2c-bg2);color:var(--c2c-fg);border:1px solid var(--c2c-border);
                         border-radius:3px;font-size:11px;padding:2px 4px;max-width:300px;`;
                    const gb = (m) => ((m.size || (m.files || []).reduce((a, f) => a + (f.size || 0), 0)) / 1e9).toFixed(2);
                    todo.forEach(m => {
                        const o = document.createElement("option");
                        o.value = m.id;
                        o.textContent = `${m.name} (${gb(m)} GB)`;
                        o.title = `${m.repo} @ ${String(m.revision || "").slice(0, 12)} - ${m.license || ""}`;
                        dsel.appendChild(o);
                    });
                    const btnCss = `background:var(--c2c-bg2);color:var(--c2c-fg);border:1px solid var(--c2c-border);
                                    border-radius:3px;padding:2px 10px;cursor:pointer;font-size:11px;`;
                    const dbtn = document.createElement("button");
                    dbtn.textContent = "⇩ Download";
                    dbtn.style.cssText = btnCss;
                    dbtn.title = "Downloads the pinned files into models/LLM and checks every one; nothing else runs";
                    const sbtn = document.createElement("button");
                    sbtn.textContent = "Stop";
                    sbtn.style.cssText = btnCss;
                    sbtn.style.display = "none";
                    const dstat = document.createElement("span");
                    dstat.style.cssText = "color:var(--c2c-sub);font-size:11px;";
                    let hfPoll = null;
                    const done = (text) => { hfPoll?.cancel(); hfPoll = null; dstat.textContent = text;
                                             dbtn.disabled = false; sbtn.style.display = "none"; };
                    const poll = (id) => {
                        hfPoll?.cancel();
                        hfPoll = getRuntime().every("ai.hf.dl", 1200, async () => {
                            try {
                                const s = await apiGet(`/c2c/ai/hf_catalog/progress?id=${encodeURIComponent(id)}`);
                                if (s.status === "done" || s.status === "exists") {
                                    done("✓ installed - choose it above"); refresh();
                                }
                                else if (s.status === "error") done("✗ " + (s.error || "download failed"));
                                else if (s.status === "paused" || s.status === "cancelled") {
                                    done("stopped - Download again to resume");
                                }
                                else {
                                    const pct = s.bytes_total ? Math.round(100 * s.bytes_done / s.bytes_total) : 0;
                                    dstat.textContent = `downloading ${s.files_done}/${s.files_total} files, ${pct}%`;
                                }
                            } catch (_) { /* next tick */ }
                        }, { ambient: false });
                    };
                    dbtn.onclick = async () => {
                        dbtn.disabled = true;
                        sbtn.style.display = "";
                        dstat.textContent = "starting…";
                        try { await apiPost("/c2c/ai/hf_catalog/download", { id: dsel.value }); poll(dsel.value); }
                        catch (e) { done("✗ " + (e && e.message || "request failed")); }
                    };
                    sbtn.onclick = async () => {
                        try { await apiPost("/c2c/ai/hf_catalog/stop", { id: dsel.value }); } catch (_) { /* shown */ }
                    };
                    drow.append(dlab, dsel, dbtn, sbtn, dstat);
                    sec4.appendChild(drow);
                }
            } catch (_) { /* catalog route unavailable: no download row */ }

            const rescan = document.createElement("button");
            rescan.textContent = "Rescan";
            rescan.style.cssText =
                `background:var(--c2c-bg2);color:var(--c2c-fg);
                 border:1px solid var(--c2c-border);border-radius:3px;
                 padding:2px 10px;cursor:pointer;font-size:11px;`;
            rescan.onclick = () => refresh();
            ctrlEl.appendChild(rescan);
        })();
    }
    refresh();
}

// ============================================================ right-side dock
// ComfyUI's extensionManager.registerSidebarTab() docks every tab on the
// LEFT only (there is no `side` or `position` option). To deliver the
// "AI panel on the right" form factor that the P0.7 brief requires, we
// build a floating panel via the shared _c2c_window.buildPanel() and
// position it at the right viewport edge on first open. The same
// buildSettingsView() renders into the floating body so the dock + the
// left sidebar tab always show identical content.
function openRightDock() {
    const existing = document.getElementById(RIGHT_DOCK_ID);
    if (existing) {
        // toggle: second activation closes the dock
        existing.remove();
        return null;
    }
    const width = 420;
    const height = Math.max(360, Math.min(window.innerHeight - 80, 900));
    const panel = buildPanel({
        id: RIGHT_DOCK_ID,
        title: "C2C AI",
        shortcut: "Ctrl+Alt+A",
        width,
        height,
        storageKey: "ai-right-dock",
    });
    // On first open (no persisted position yet), park against right edge.
    // buildPanel's cascade() leaves explicit left/top; only override when
    // the storageKey has no saved geometry.
    try {
        const persisted = localStorage.getItem("c2c.win.ai-right-dock");
        if (!persisted) {
            panel.el.style.left = `${Math.max(0, window.innerWidth - width - 16)}px`;
            panel.el.style.top  = `60px`;
        }
    } catch (_exc) { /* ignore quota / privacy errors */ }
    panel.body.style.padding = "0";
    panel.body.style.overflow = "auto";
    buildSettingsView(panel.body);
    if (panel.setSubtitle) panel.setSubtitle("right dock");
    return panel;
}

// Global Ctrl+Alt+A keyboard toggle. Registered once at module load —
// guard with a flag so re-imports don't stack listeners.
if (!window.__C2C_AI_DOCK_HOTKEY__) {
    window.__C2C_AI_DOCK_HOTKEY__ = true;
    window.addEventListener("keydown", (ev) => {
        // Ignore when typing into a text field — the shortcut must not
        // steal characters from a prompt textarea.
        const t = ev.target;
        const tag = (t && t.tagName) || "";
        const editable =
            tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" ||
            (t && t.isContentEditable);
        if (editable) return;
        if (ev.ctrlKey && ev.altKey && !ev.shiftKey && !ev.metaKey &&
            (ev.key === "a" || ev.key === "A")) {
            ev.preventDefault();
            try { openRightDock(); }
            catch (exc) { console.error("[c2c.ai] openRightDock failed:", exc); }
        }
    }, true);
}

// ============================================================ registration
app.registerExtension({
    name: "c2c.ai.settings",
    settings: [
        { id: SETTING_FIRSTRUN, name: "C2C ▸ AI ▸ First-run completed",
          type: "hidden", defaultValue: false },
    ],
    // L9.15: the wizard is one command away (ComfyUI's command list / the C2C palette) instead of popping up
    commands: [{
        id: "C2C.AI.SetupWizard",
        label: "C2C AI: set up providers",
        icon: "pi pi-sparkles",
        function: () => runFirstRunWizard().catch(console.error),
    }],
    async setup() {
        // Moved OUT of the sidebar into OmniPill's "AI Assist" section.
        try {
            mountOmniTool({
                id: "ai-settings",
                title: "C2C AI Backends",
                label: "AI Setup",
                icon: "⚙️",
                section: "ai",
                order: 10,
                width: 560,
                height: 640,
                build: (body) => buildSettingsView(body),
            });
        } catch (exc) {
            console.warn("[c2c.ai.settings] OmniPill registration failed:", exc);
        }

        // First-run wizard — only if backends are empty AND user hasn't dismissed
        try {
            const cfg = await apiGet("/c2c/ai/config");
            const completed = app.ui?.settings?.getSettingValue(SETTING_FIRSTRUN, false);
            if (!completed && !cfg.first_run_completed) {
                // L9.15 (owner): the wizard used to open as a full-screen modal 1.5 s after EVERY fresh load until
                // dismissed, covering the canvas and the node under the cursor. Now: one non-blocking toast per
                // browser profile; the wizard runs from the command "C2C AI: set up providers" (or AI settings ->
                // Re-run wizard).
                let shown = false;
                try { shown = localStorage.getItem("c2c.ai.setupHintShown") === "1"; } catch { /* private mode */ }
                if (!shown) {
                    try { localStorage.setItem("c2c.ai.setupHintShown", "1"); } catch { /* best effort */ }
                    setTimeout(() => {
                        try {
                            app.extensionManager?.toast?.add?.({
                                severity: "info",
                                summary: "C2C AI is not set up",
                                detail: "To use the AI features, add a provider or a local model: run the command "
                                    + "\"C2C AI: set up providers\" (Ctrl+K in the C2C palette, or ComfyUI's "
                                    + "command list).",
                                life: 9000,
                            });
                        } catch { /* no toast service: stay quiet */ }
                    }, 1500);
                }
            }
        } catch (exc) {
            console.warn("[c2c.ai.settings] firstrun check failed:", exc);
        }
    },
});

// expose for other JS that wants to re-trigger the wizard or pop the dock
window.__C2C_AI_SETTINGS__ = { runFirstRunWizard, openRightDock };
