# c2c_ui public API: `mountPanel`, `openEditor`, `explainError`

Reference for three public functions of the shared C2C UI framework (`js/c2c_ui/`). The overview and design rules are
in [c2c-ui-framework.md](c2c-ui-framework.md). This page records what the code on `main` actually does (L9.155).

Import them from the barrel:

```js
import { mountPanel, openEditor, explainError, EXCEPTION_TEXT } from "./c2c_ui/index.js";
```

There is no function called `explain`. The error explainer is `explainError`, in `errors_core.js`.

---

## `mountPanel(node, name, root, opts)` (`js/c2c_ui/node_panel.js`)

Mounts a C2C DOM panel inside a ComfyUI node. C2C nodes use only this function to add a DOM widget.

| Parameter | Type | Meaning |
|---|---|---|
| `node` | LGraphNode | The node. It must have `addDOMWidget` (ComfyUI frontend). |
| `name` | string | Widget name passed to `addDOMWidget`. |
| `root` | HTMLElement | Panel root. It gets the `c2c-ui` class. |
| `opts.minHeight` | number, **required** | Height the panel element should get, in px. No default: if you leave it out, the sizes become `NaN`. |
| `opts.margin` | number, default `4` | DOM-widget margin, passed to `addDOMWidget`. |
| `opts.fill` | boolean | When true, sets `root.style.flex = "1"` and `root.style.minHeight = "0"`. |

What it does:

1. Calls `ensureStyles()`, which adds the shared `<style>` once per document.
2. Calls `node.addDOMWidget(name, "div", root, { serialize: false, margin, getMinHeight })`. The panel is never saved
   into `widgets_values`.
3. Reserves `minHeight + 2 * margin`. `getMinHeight()` and `widget.computeSize(w)` both return that height, and
   `computeSize` returns `[w, reserved]`.
4. `adaptiveCanvasOnly(widget)`: `widget.options.canvasOnly` is a live getter. It is `true` in the legacy canvas
   renderer and `false` in Nodes 2.0 (`window.LiteGraph.vueNodesMode`).
5. `installResizeFloor(root, measureRootContent)`: a Nodes 2.0 resize floor while the node is dragged, using window
   pointer listeners in the capture phase.
6. A `ResizeObserver` on `root` calls `widget.onPanelResize(entries)` if you set that callback. It starts as `null`.
7. Wraps `node.onRemoved`. Your original handler still runs, and its return value is passed back. The wrapper
   disconnects the observer and removes the resize-floor listeners.

**Returns** the widget object from `addDOMWidget`, with `computeSize` and `onPanelResize` added.

Caveats:

- **Margin.** The default margin is 4, not ComfyUI's 10. The JSDoc says that ComfyUI sizes the element to
  `computedHeight - 4 - (margin ? 2*margin - 4 : 0)`. With margin 4, the element therefore gets exactly `minHeight`.
  If you pass a different margin, check the visible height again.
- **Renderer.** Do not cache `canvasOnly`, because it is a getter. A switch of renderer is picked up the next time it
  is read. The resize floor acts only in Nodes 2.0.
- **Subgraphs.** "Convert to Subgraph" clones nodes. In Nodes 2.0, the clone can show the old DOM element (see the
  `_vue_dom_rebind.js` pattern in CNP). Every clone runs its own `mountPanel`, so cleanup happens once per node through
  `onRemoved`. Because `serialize: false`, any panel state you want to keep must live in node properties or real
  widgets, not in the panel.
- `mountPanel` can be called again on the same node with another `name`, but each call adds a separate widget.

## `openEditor(opts)` (`js/c2c_ui/editor.js`)

Opens a full-screen, modal C2C editor. The editor is appended to `document.body`. It is a page overlay, not a node
widget, so it behaves the same in both renderers and inside subgraphs.

| Option | Type | Meaning |
|---|---|---|
| `title` | string | Header title and `aria-label` (falls back to `"Editor"`). |
| `left`, `centre`, `right` | HTMLElement | Placed into the three body columns (`c2c-ui-editor__left/__centre/__right`). |
| `onSave` | `() => void\|boolean\|Promise<...>` | Runs when Save is clicked. The editor closes unless the result is `false`. If it throws or rejects, the editor stays open and the footer shows "Could not save: ...". |
| `onClose` | `() => void` | Runs once, whenever the editor closes. Errors it throws are ignored. |
| `onUndo`, `onRedo` | `() => void` | Enable the header buttons and the Ctrl/Cmd+Z, Ctrl+Y and Ctrl+Shift+Z keys. |
| `help` | `() => void` | Enables the Help button. |
| `hints` | string or string[] | Footer hint text. Several hints are joined with `"  ·  "`. |

**Returns** `{ el, close(), setDirty(d), setStatus(text, kind) }`:

- `el` is the overlay element (`role="dialog"`, `aria-modal="true"`).
- `close()` closes the editor at once and never asks about unsaved changes. Calling it again does nothing.
- `setDirty(d)`: while the editor is dirty, Esc and Close show "Discard unsaved changes?" (Discard or Keep editing)
  instead of closing. A second Esc hides that bar.
- `setStatus(text, kind)` replaces the footer hint text and sets `data-kind` (for example `"danger"`).

Behaviour:

- Keys are read in the capture phase on `document` while the editor is open. Undo and redo use `e.code`, so Shift and
  Caps Lock do not change them (L9.164).
- When focus is in an input, textarea, select or contentEditable element, undo and redo are left to that field.
- keydown, keyup, keypress, wheel, pointer and contextmenu events stop at the overlay during the bubble phase, so they
  never reach the graph canvas.
- Tab focus is trapped inside the overlay. When the editor closes, focus returns to the element that had it before.
  The overlay takes focus on the next animation frame.

## `explainError(raw)` and `EXCEPTION_TEXT` (`js/c2c_ui/errors_core.js`)

These have no DOM and are pure.

- `explainError(raw: string) -> string` returns a plain-English explanation:
  - For anything that is not a string, or is empty, it returns "Something went wrong while running this workflow."
  - Otherwise it tries an ordered table of regular expressions. Validation errors are checked first, then runtime
    errors. The first match wins.
  - If no rule matches, it returns `"Error: " + <the last line that is not indented>`, or the first 140 characters.
- `EXCEPTION_TEXT` is a frozen map from exception type to one sentence. The integrity badge uses it.

Adopters on `main` (grep, L9.155): `js/c2c_ai_error_translator.js` imports `explainError`; `js/c2c_int_badge.js` imports `EXCEPTION_TEXT`.

## Tests

`tests/test_c2c_ui_api.mjs` (local only, never committed) loads the whole `c2c_ui/index.js` barrel under Node 24 with
a minimal DOM shim, then checks the contracts on this page. Run it with
`node --test tests/test_c2c_ui_api.mjs`.
