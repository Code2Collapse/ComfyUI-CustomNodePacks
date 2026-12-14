# C2C Align: smart guides and align shortcuts

## Switch it on or off, and the options

Three places change the same settings:

- **C2C button in the top bar > Align.** The pill shows the state: `Off`, `Keys` (shortcuts only, the default),
  `Guides`, `Snap`, or `Menu` (only the right-click menu). Click it for the options card.
- **Right-click the canvas > C2C Align.** Turn the feature, the guide lines or the snapping on or off, or open Options.
  It is there with nothing selected too.
- **Settings > C2C > Align & guides.**

Guide lines are **off by default**: snapping moves nodes, so it is your choice. Turn them on with Alt+Shift+G, the card or
the menu. A short message says what is on now.

| Option | Default | What it does |
|---|---|---|
| Align: on | on | The whole feature. Off: no guides, no snapping, the shortcuts do nothing, and only "C2C Align (off)" stays in the canvas menu |
| Smart guide lines | off | Show a line when the dragged node or group lines up with another one |
| Snap to the guides | With the guide lines | `With the guide lines`, `Always` (also with the lines off), or `Never` (lines only: faint when near, full when exact) |
| Equal-spacing guides | on | Also show and snap to equal gaps between neighbours |
| Snap distance | 8 px | How close an edge or centre must be, in screen pixels |
| Snap to grid when no guide is near | off | Needs snapping on. Uses ComfyUI's own grid size. A guide wins over the grid |
| Hold to pause | Shift | `Shift`, `Shift or Ctrl`, `Shift or Alt`. Press Ctrl or Alt after the drag has started: at the start they mean select and duplicate. Shift always pauses, because ComfyUI uses it for its own grid snap |
| Guide colour | Theme accent | Seven colours from the C2C theme. They follow the theme |
| Guide thickness | 1.5 px | Line width on screen |
| Align shortcuts | on | Off: the keys do nothing; the menu and the command palette still work |
| Include groups | on | Off: groups are not lined up and are not snap targets. A drag that carries a group is left alone |
| Minimum gap | 30 | Smallest space that Smart align and Distribute leave |

**Together with ComfyUI's own smart guides.** Newer frontends (seen in 1.61.13) have guides of their own, on by default:
Settings > Lite Graph > Smart Guides. Two snaps would pull one node to two places, so while those are on C2C draws no
lines and does not snap during a drag; the card says so. Press **Use the C2C guides instead** in the card to turn the
ComfyUI ones off. Your C2C choices are kept, and they work again as soon as the other guides are off. The align shortcuts
and menus always work. Older frontends are unchanged.

The card shows only the options that do something in the current state. With the guide lines and snapping both off there
are no pointer listeners and no canvas drawing. Settings saved before 2026-12-10 keep their meaning.
The options are data in `js/c2c_align_config.js`; the card is `js/c2c_align_card.js`.

User request (2026-09-28): while dragging, show proper alignment; select nodes,
press a shortcut, and they auto-align vertically or horizontally, groups
included.

## What exists already

| Source | Has | Missing |
|---|---|---|
| ComfyUI core (frontend 1.3x) | Right-click "Align Selected To" top/bottom/left/right, "Distribute Nodes", snap-to-grid (Shift while dragging, or always) | No keyboard commands, no centre alignment, **nodes only (groups ignored)**, no guides while dragging |
| [LVO-Node-Aligner](https://github.com/LVOcode/ComfyUI-LVO-Node-Aligner) | Toolbar align/row/column with exact gap, snap while moving/resizing (8 screen px, Shift bypasses) | "Group-frame snapping is not supported"; GPL-3 |
| [ComfyUI-NodeAlign](https://github.com/1038lab/ComfyUI-NodeAlign) | Toolbar, Shift+W/A/S/D align, distribute, equal size | No groups, no drag guides; GPL-3 |
| [ComfyUI-Align](https://github.com/Moooonet/ComfyUI-Align) | Panel on backtick, hold mode, distribute+align combos, stretch | All rights reserved: not usable |
| [ComfyUI-LJNodes](https://github.com/coolzilj/ComfyUI-LJNodes) | Alt+W/S/A/D align, Alt+H/V distribute | No groups, no guides |
| [comfyui-node-organizer](https://github.com/PBandDev/comfyui-node-organizer) | Whole-graph DAG auto layout, group-aware, Shift+O | Layout engine, not alignment; AGPL-3 |
| Blender Node Wrangler | **One shortcut (Shift+=) aligns the selection, picking the axis automatically, with even spacing** | - |
| Figma smart guides | While dragging: snap edges/centres to peers and to equal spacing; per axis the closest candidate wins | - |

CustomNodePacks is Apache-2.0, so none of the GPL/AGPL/proprietary code above is
copied. This is our own implementation of well-known behaviour.

## Design

**Units.** Every align/snap works on *movable units*: selected nodes and
selected groups. A selected node inside a selected group is not a unit (it
moves with its group). Bounds are `boundingRect` ([x, y, w, h], title bar
included; collapsed nodes use their collapsed width). Groups move with
`group.move(dx, dy)` so their children come along; nodes via `node.pos`, which
writes through to the layout store, so both renderers follow.

**Smart align (Alt+A)** - the "auto" one. Spread of unit centres decides the
axis: wider than tall = a row, else a column. Row: tops aligned to the first
(leftmost) unit, units kept in left-to-right order, equal gaps. Column: left
edges aligned to the topmost unit, top-to-bottom order, equal gaps. The gap is
the average of the current gaps, but never below the "minimum gap" setting (so
overlapping nodes separate). Running it twice changes nothing.

**Explicit commands.** Align left / right / top / bottom (to the selection's
outer edge), centre on a vertical line / on a horizontal line, distribute
horizontally / vertically (outermost units stay, equal gaps; if they do not
fit, stack with the minimum gap), equal width / equal height (largest wins;
groups resize too). All are ComfyUI commands, so every key is rebindable in
Settings > Keybinding. Also in the right-click menu and the selection toolbox.

| Command | Default key |
|---|---|
| Smart align (auto row / column) | Alt+A |
| Align left / right / top / bottom | Alt+Shift+Left / Right / Up / Down |
| Centre on vertical line / horizontal line | Alt+Shift+X / Alt+Shift+Y |
| Distribute horizontally / vertically | Alt+Shift+H / Alt+Shift+V |
| Toggle smart guides | Alt+Shift+G |
| Equal width / height | none (menu + keybinding panel) |
| Align on / off, toggle snapping, options | none (command palette + keybinding panel) |

Checked against core defaults (Alt+C, Alt+M, Alt+=, Alt+-, Ctrl+B/M/G...),
Pixaroma (Alt+H, Alt+W) and ours (Alt+B, Ctrl+Shift+F/K/D, Ctrl+Alt+M).

**Smart guides while dragging.** Candidates: every node and group not being
dragged whose bounds are near the viewport. Per axis the closest of these wins,
within 8 screen px (setting): edge-to-edge and centre-to-centre alignment with
a peer, or equal spacing (the dragged unit sits so its gaps to its two
neighbours in the same row/column are equal, or match the gap between two
existing neighbours). Guide lines are drawn in the canvas foreground. Snapping
is a correction applied after LiteGraph moves the selection (`processMouseMove`
wrapper): the offset currently applied is remembered, so the raw pointer
position is always recovered and a snap releases smoothly. Shift stays core's
snap-to-grid (guides step aside). Ctrl or Alt can pause the guides too (option "Hold to pause"), once the drag is running: a
drag that starts with Ctrl does not move nodes in ComfyUI, and one that starts with Alt duplicates.

**Undo.** Each command is one undo step (`graph.beforeChange()` /
`afterChange()`); a drag stays one step, as today.

**Nodes 2.0.** Commands work in both renderers (they only set positions).
Drag guides use a window-level `pointermove` listener (captured pointer events
still bubble). Classic drags: `app.canvas.state.draggingItems`. Vue node drags:
`app.extensionManager.layoutStore.isDraggingVueNodes` (Vue ref; read `.value`),
with a `.lg-node` header + 3 px movement fallback. A press on the node body can also be a slider, a text box or a resize
corner, so there the guides start only after the node itself has moved at the same size. Dragging by the title or by the
body then snaps the same way.

**Draw hook.** The lines are drawn from `canvas.onDrawForeground`, which core and the noodle effects use too. Each one
calls the hook it found. Nobody puts itself back on top while it is still being called, or the hooks below are lost.
