/**
 * c2c_model_browser.js — Model Browser (P2.1, lazy stub L9.526)
 * Registers OmniBar tools slot, Ctrl+Alt+M shortcut, and window.C2CModelBrowser
 * synchronously at boot; the browser UI lives in js/lazy/c2c_model_browser.mjs.
 */
import { app } from "../../scripts/app.js";
import { lazyModule } from "./_c2c_lazy.js";

let _mod = null;
const _load = () => lazyModule("./lazy/c2c_model_browser.mjs").then((m) => (_mod = m));
const _open = () => _load().then((m) => m.open()).catch(() => {});
const _close = () => { if (_mod) _mod.close(); };
const _toggle = () => (_mod ? _mod.toggle() : _open());

/* ─── keyboard ─── */

document.addEventListener("keydown", (e) => {
  // Ctrl+Alt+M (was Ctrl+Shift+M — moved so it no longer collides with any
  // core/custom Ctrl+M binding). Alt+mouseselect-style collisions are also
  // avoided because Alt alone never opens this.
  if (e.ctrlKey && e.altKey && e.key === "M") {
    e.preventDefault();
    _toggle();
  }
});

/* ─── OmniBar slot ─── */

function _buildSlot() {
  const btn = document.createElement("button");
  btn.id        = "c2c-model-browser-btn";
  btn.className = "c2c-omnibar-slot-pill";
  btn.textContent = "📦 Models";
  btn.title     = "Model Browser (Ctrl+Alt+M)";
  btn.style.cssText = `
    font-size: 11px;
    padding: 2px 7px;
    cursor: pointer;
    background: var(--c2c-pill-bg, rgba(255,255,255,.07));
    color: var(--c2c-fg, var(--c2c-gray200));
    border: 1px solid var(--c2c-border, rgba(255,255,255,.12));
    border-radius: 10px;
  `;
  btn.addEventListener("click", () => _toggle());
  return btn;
}

/* ─── extension ─── */

app.registerExtension({
  name: "C2C.ModelBrowser",

  async setup() {
    const tryRegister = () => {
      if (!window.C2COmniBar) return setTimeout(tryRegister, 200);
      window.C2COmniBar.register({
        section : "tools",
        id      : "c2c-model-browser",
        order   : 20,
        element : _buildSlot(),
      });
    };
    tryRegister();

    window.C2CModelBrowser = { open: _open, close: _close };
  }
});
