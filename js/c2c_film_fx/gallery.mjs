/** c2c_film_fx/gallery.mjs - "choose a finish effect": one picture per effect, play it, use it, or put it in the random set. */
import { makeEffect } from "./player.mjs";

const CSS = `
.c2cfx-back{position:fixed;inset:0;z-index:100000;display:flex;align-items:center;justify-content:center;background:rgba(3,5,14,.66)}
.c2cfx{width:min(1080px,94vw);max-height:88vh;display:flex;flex-direction:column;background:var(--c2c-bg,#0b1020);color:var(--c2c-fg,#e6ecff);border:1px solid var(--c2c-border,#2a3560);border-radius:10px;font:13px/1.4 system-ui,sans-serif;box-shadow:0 24px 80px rgba(0,0,0,.6)}
.c2cfx header{display:flex;gap:12px;align-items:center;padding:14px 18px;border-bottom:1px solid var(--c2c-border,#2a3560)}
.c2cfx h2{font-size:16px;font-weight:600;margin:0;flex:1}.c2cfx h3{font-size:13px;font-weight:600;margin:18px 0 8px}.c2cfx h3 small{font-weight:400;opacity:.75}
.c2cfx main{overflow:auto;padding:0 18px 18px}.c2cfx-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(188px,1fr));gap:12px}
.c2cfx-card{border:1px solid var(--c2c-border,#2a3560);border-radius:8px;overflow:hidden;background:rgba(255,255,255,.03)}
.c2cfx-card[data-on="1"]{outline:2px solid var(--c2c-accent,#6ea8ff);outline-offset:-1px}
.c2cfx-pic{display:block;width:100%;aspect-ratio:16/10;background:#05070f;border:0;padding:0;cursor:pointer}.c2cfx-pic canvas{width:100%;height:100%;display:block}
.c2cfx-row{display:flex;align-items:center;gap:6px;padding:7px 9px}.c2cfx-row b{flex:1;font-weight:500;line-height:1.25;min-height:2.5em;display:flex;align-items:center}
.c2cfx button.b{font:inherit;color:inherit;background:rgba(255,255,255,.07);border:1px solid var(--c2c-border,#2a3560);border-radius:6px;padding:3px 9px;cursor:pointer}
.c2cfx button.b:hover{background:rgba(255,255,255,.14)}.c2cfx button:focus-visible,.c2cfx input:focus-visible{outline:2px solid var(--c2c-accent,#6ea8ff);outline-offset:1px}
.c2cfx label{display:flex;align-items:center;gap:6px;padding:0 9px 8px;opacity:.85;cursor:pointer}.c2cfx p{margin:0;opacity:.85}`;
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };

/** api: { groups: [[title, note, [[id, label]...]]], current(), choose(id), set(), setSet(ids), preview(id) -> reason|"" , title, intensity } */
export function openGallery(api) {
    document.querySelector(".c2cfx-back")?.remove();
    const back = el("div", "c2cfx-back"), box = el("div", "c2cfx"), head = el("header"), main = el("main"), prev = document.activeElement;
    box.setAttribute("role", "dialog"); box.setAttribute("aria-modal", "true"); box.setAttribute("aria-label", "Finish effects");
    const style = el("style", "", CSS), say = el("p", "", "Click a picture to play it."), x = el("button", "b", "Close");
    say.setAttribute("role", "status");
    // Live-Action Movie Clip Upload + GPU Keying Mode + Audio bar
    const upBtn = el("button", "b", "Upload Movie Clip (.mp4/.webm/.gif)");
    upBtn.style.cssText = "background:rgba(139,92,246,0.22);border-color:rgba(168,85,247,0.65);color:#f3e8ff;";
    const upInput = document.createElement("input");
    upInput.type = "file"; upInput.accept = ".mp4,.webm,.mov,.m4v,.gif,.webp"; upInput.multiple = true; upInput.style.display = "none";
    upBtn.onclick = () => upInput.click();
    upInput.onchange = async () => {
        if (!upInput.files?.length) return;
        say.textContent = "Uploading live-action clip(s)...";
        const fd = new FormData();
        for (const f of upInput.files) fd.append("file", f, f.name);
        try {
            const res = await fetch("/c2c/completion_fx/upload", { method: "POST", body: fd });
            const j = await res.json().catch(() => ({}));
            if (res.ok && j.ok && j.saved?.length) {
                api.choose(j.saved[0].id);
                if (api.refresh) { close(); api.refresh(); }
            } else {
                const msg = j.message || j.error;
                say.textContent = msg ? `Upload failed: ${msg}` : `Upload failed (HTTP ${res.status}).`;
            }
        } catch (e) { say.textContent = "Upload error: " + e.message; }
    };
    const keySel = document.createElement("select");
    keySel.style.cssText = "font:inherit;color:inherit;background:#120d1f;border:1px solid var(--c2c-border,#2a3560);border-radius:6px;padding:3px 7px;";
    for (const [val, txt] of [["auto", "Key: Auto"], ["chroma_green", "Key: Green Screen"], ["chroma_blue", "Key: Blue Screen"], ["screen_black", "Key: Black Screen"], ["alpha_webm", "Key: Alpha WebM"], ["cinema_letterbox", "Key: Cinema 2.39:1"]]) {
        const o = document.createElement("option"); o.value = val; o.textContent = txt; keySel.append(o);
    }
    if (api.keyMode) keySel.value = api.keyMode();
    keySel.onchange = () => { api.setKeyMode?.(keySel.value); say.textContent = "GPU keyer set to " + keySel.options[keySel.selectedIndex].text; };

    const audLab = el("label", "", ""); audLab.style.padding = "0";
    const audCb = el("input"); audCb.type = "checkbox"; audCb.checked = api.clipAudio ? api.clipAudio() : true;
    audCb.onchange = () => api.setClipAudio?.(audCb.checked);
    audLab.append(audCb, "Audio");

    head.append(el("h2", "", "Finish effects"), upBtn, upInput, keySel, audLab, say, x); box.append(head, main); back.append(style, box);
    let open = true;
    const close = () => { if (!open) return; open = false; removeEventListener("keydown", key, true); back.remove(); prev?.focus?.(); };
    // Esc first ends a playing effect (the player listens too), then closes the gallery
    const key = (e) => { if (e.key !== "Escape") return; e.stopPropagation(); if (!api.playing()) close(); };
    x.onclick = close; back.addEventListener("pointerdown", (e) => { if (e.target === back && !api.playing()) close(); }); addEventListener("keydown", key, true);
    const cards = [], chosen = new Set(api.set()), jobs = [];
    const mark = () => { const cur = api.current(); for (const c of cards) { c.el.dataset.on = c.id === cur ? "1" : "0"; c.use.textContent = c.id === cur ? "In use" : "Use"; } };
    for (const [title, note, list] of api.groups) {
        const h = el("h3", "", title + " "); h.append(el("small", "", note)); const grid = el("div", "c2cfx-grid"); main.append(h, grid);
        for (const [id, label] of list) {
            const card = el("div", "c2cfx-card"), pic = el("button", "c2cfx-pic"), cv = el("canvas"), row = el("div", "c2cfx-row"), use = el("button", "b", "Use"), lab = el("label"), cb = el("input");
            pic.setAttribute("aria-label", `Play ${label}`); cv.width = 376; cv.height = 235; pic.append(cv); cb.type = "checkbox"; cb.checked = chosen.has(id); lab.append(cb, "In the random set");
            pic.onclick = () => { const why = api.preview(id); say.textContent = why || `Playing: ${label}`; };
            use.onclick = () => { api.choose(id); mark(); say.textContent = id === "random" ? "A random effect plays after each run." : `${label} plays after each run.`; };
            cb.onchange = () => { if (cb.checked) chosen.add(id); else chosen.delete(id); api.setSet([...chosen]); };
            const name = el("b", "", label); name.title = label; row.append(name, use); card.append(pic, row);
            if (id !== "random" && id !== "wires-only" && !id.startsWith("clip:") && id !== "clip-random") { card.append(lab); jobs.push([id, cv]); } else { const c = cv.getContext("2d"); c.fillStyle = id.startsWith("clip:") || id === "clip-random" ? "#c084fc" : "#dfe8ff"; c.font = "600 18px system-ui"; c.textAlign = "center"; c.fillText(id === "random" ? "?" : id === "wires-only" ? "wires" : id === "clip-random" ? "🎬 RANDOM CLIP" : "🎬 LIVE CLIP", 188, 124); }
            grid.append(card); cards.push({ id, el: card, use });
        }
    }
    mark(); document.body.append(back); x.focus();
    (async () => {                                        // pictures come one at a time, so the dialog stays quick
        for (const [id, cv] of jobs) {
            await new Promise((r) => setTimeout(r, 30));
            while (open && api.playing()) await new Promise((r) => setTimeout(r, 200));
            if (!open) return;
            try {
                const tmp = document.createElement("canvas"), fx = await makeEffect(tmp, id, { w: 1280, h: 800, scale: 0.3, title: api.title, intensity: "normal" });
                fx.draw(fx.total * (fx.classic ? 0.5 : 0.84)); cv.getContext("2d").drawImage(tmp, 0, 0, cv.width, cv.height); fx.dispose();
            } catch (_) { /* the card still works without a picture */ }
        }
    })();
    return close;
}
