# C2C settings guide

Every setting shown under **Settings > C2C**, in the groups and order of the live settings tree (`js/_c2c_settings_tree.js`, `TREE`). The panel name is the tree's display name (or the setting's own name where the tree keeps it). Setting ids are persistence keys: they never change, so saved values survive re-grouping.

Each entry cites the file and line that registers the setting. Paths starting with `js/` or `nodes/` are in this repository; paths starting with another repository name (for example `ComfyUI-OmniScale/web/...`) are registered by that sibling pack and only appear when it is installed. Settings declared in `nodes/_c2c_settings.py` are read by the backend: an environment variable named there overrides (locks) the saved value. Defaults are the declared `defaultValue` / `default`; where the source computes it, the note says how it was resolved.

This guide is generated from the source; the check that every id in the tree appears here (and no other id) is recorded in `docs/evidence/L10.02/` of the workspace.

## Perf Guard and batching kill switches

Perf Guard (ORDERS phase 4d) is not a single setting; its user-facing controls are:

- `c2c.perf.mode` (Performance mode: Auto / Full / Lite) - Lite turns off visual extras and always-on overlays.
- `c2c.memGuard.enabled`, `c2c.memGuard.warnPct` - trims browser caches when the tab's memory climbs.
- `c2c.browser.headroomGb` - GPU memory kept free for the browser.
- `c2c.gpu.spillNotice` - tells you when GPU memory spills into system RAM.

Batching: `c2c.autobatch.mode` (Off / Internal / Universal) is the panel switch. Server-wide kill switches are environment variables, not settings: `C2C_AUTOBATCH=0` disables all automatic chunking (`nodes/_autobatch.py`), `C2C_AUTOBATCH_ADAPTERS=0` disables only the Universal adapters (`nodes/_autobatch_adapters.py`). A per-node-type override sits in the node's right-click menu (Image batching for this node type).

## Contents

- [Appearance](#appearance)
- [Celebrations](#celebrations)
- [Align & guides](#align--guides)
- [Canvas & wires](#canvas--wires)
- [Editing & shortcuts](#editing--shortcuts)
- [Workflows & files](#workflows--files)
- [Performance & memory](#performance--memory)
- [Run monitoring](#run-monitoring)
- [Errors & help](#errors--help)
- [AI](#ai)
- [Previews & video](#previews--video)
- [Colour management](#colour-management)
- [Models & downloads](#models--downloads)
- [Vault](#vault)
- [OmniScale](#omniscale)
- [LTX-Enhanced](#ltx-enhanced)
- [NukeMax](#nukemax)
- [MiniMax H3](#minimax-h3)
- [Wan experiments](#wan-experiments)

## Appearance

### `c2c.theme.variant` - Theme

- Default: `crimson` · Type: combo · Source: `js/_c2c_theme.js:902`
- What it does: Palette used across every C2C panel, HUD and widget.
- When to change: Pick another option when the default does not match how you work.

### `c2c.theme.reducedMotion` - Reduce motion

- Default: `false` · Type: boolean · Source: `js/_c2c_theme.js:918`
- What it does: Suppress non-essential animations regardless of OS setting.
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.brand.nodeColors` - Night node style

- Default: `true` · Type: boolean · Source: `js/_c2c_brand.js:647`
- What it does: Code2Collapse nodes get their own look: night title bar with the wolf mark, a stripe in each pack's colour, an outline and night widgets. A colour you set yourself always wins. Turning it off takes effect after a reload.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.brand.accentChrome` - Night node style: accent chrome (left bar + selected glow)

- Default: `false` · Type: boolean · Source: `js/_c2c_brand.js:656`
- What it does: Adds a 2px bar in each pack's colour at the left of the node header and a soft static glow around the selected node. Off: flat header and a 1px rim only.
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.brand.reducedTexture` - Night node style: reduced texture (no scanline / star specks)

- Default: `false` · Type: boolean · Source: `js/_c2c_brand.js:665`
- What it does: Removes the faint scanline and star specks from C2C node headers.
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.i18n.locale` - Language

- Default: `auto` · Type: combo · Source: `js/_c2c_i18n.js:208`
- What it does: Language used for C2C panels and labels. 'auto' follows the browser.
- When to change: Pick another option when the default does not match how you work.

### `mec.noodle.style` - Wires: style

- Default: `"nightcall-clean"` (NEW_DEFAULT_STYLE in js/c2c_noodle_engine.js) · Type: combo · Source: `js/c2c_noodle_styles.js:606`
- What it does: Custom rendering for node links. `nightcall-clean` (default) is a crisp upgrade of the built-in wire; `nightcall-pack` colours each wire by its source pack; `default` keeps ComfyUI's own. Wires are static at rest and only move while running, hovered or just selected. Also in the canvas right-click menu (🍝 Noodle Style).
- When to change: Pick another option when the default does not match how you work.

### `mec.noodle.shape` - Wires: pipe shape

- Default: `auto` · Type: combo · Source: `js/c2c_noodle_styles.js:619`
- What it does: The PATH the wires take — independent of the visual style, any skin rides any shape. auto = dead straight when nodes are aligned, gentle curve when offset (Nuke-like). angular = 90° elbows, diag45 = Houdini diagonals, arc = circular bow, s-curve = deep ease.
- When to change: Pick another option when the default does not match how you work.

### `c2c.floatingPorts.enabled` - Wires: floating ports (Nuke-style, wires end at the node edge)

- Default: `false` · Type: boolean · Source: `js/c2c_floating_ports.js:182`
- What it does: Nuke-style 360° pipes: the wire's drawn end slides around the node edge to face the connected node and ends at a small dot there; the real slot does not move. Off = classic left/right wires that end at the slot.
- When to change: Turn on if you prefer Nuke-style wires that end at the node edge.

### `c2c.nodeIdentity.hideTitles` - Node titles: hide

- Default: `false` · Type: boolean · Source: `nodes/_c2c_settings.py:333`
- What it does: Hides the title text of every node (both renderers); the title bar, collapse button, badges and status icons stay, and node sizes do not change. A node's own override (right-click -> Node Identity) wins. Shortcut: Alt+Shift+T. The admin can turn the feature off.
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.nodeIdentity.hoverReveal` - Node titles: show name and type on hover

- Default: `true` · Type: boolean · Source: `nodes/_c2c_settings.py:338`
- What it does: While titles are hidden, pointing at a node shows its name and its node type.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.sections.enabled` - Control sections inside nodes

- Default: `true` · Type: boolean · Source: `js/_c2c_sections.js:177`
- What it does: Big C2C nodes keep their advanced controls in sections you open from a 'More' bar. Off = every control the node's current mode uses is shown at once.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.ui.widgetCards` - Widget cards on C2C nodes (scrub numbers, double-click to type, More fold)

- Default: `true` · Type: boolean · Source: `js/c2c_widget_cards.js:224`
- What it does: Compact settings cards on C2C nodes: drag a number to scrub it (Shift = fine), double-click any value to type it (sums like 1024*1.5 work), More folds secondary settings. Off = the classic ComfyUI widget rows. Saved workflows are the same either way.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.ui.helpBadge` - Help badge (?) on C2C node titles

- Default: `true` · Type: boolean · Source: `js/c2c_widget_cards.js:235`
- What it does: A small ? in the title bar of every C2C node opens a help card built from the node's own description and tooltips. The node menu always has 'About this node'.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.ui.layout` - Quick-action buttons: layout

- Default: `mini-row` · Type: combo · Source: `js/c2c_ui_layout.js:417`
- What it does: Where to show the eight C2C quick-action buttons. 'mini-row' pins a color-coded toolbar under the top menu, 'sidebar' uses the C2C sidebar tab only, 'floating' restores the legacy right-rail buttons.
- When to change: Pick another option when the default does not match how you work.

### `c2c.overlays.miniRow` - Quick-action buttons: compact launcher row

- Default: `true` · Type: boolean · Source: `js/c2c_overlay_visibility.js:185`
- What it does: Compact horizontal launcher row.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

## Celebrations

### `c2c.overlays.completionFx` - Finish effect: show

- Default: `true` · Type: boolean · Source: `js/c2c_overlay_visibility.js:165`
- What it does: 🎉 themed celebration when a queue finishes (confetti, saber-clash, tron, matrix…).
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.completion_fx.style` - Finish effect: full screen (film scenes and classics)

- Default: `wires-only` · Type: combo · Source: `js/c2c_completion_fx.js`
- What it does: One full-screen scene after a run that succeeds: 34 film scenes, 32 classics, or `random`. It plays instead of the effect on the wires. See [finish effects](../finish-effects.md).
- When to change: Pick a scene when you want a big finish; a click or Esc skips it.

### `mec.noodle.completion_fx` - Finish effect: on the wires (the one completion effect)

- Default: `"signal-sweep"` (DEFAULT_FX in js/c2c_noodle_engine.js) · Type: combo · Source: `js/c2c_noodle_styles.js:631`
- What it does: The ONE finish effect, drawn on the wires that ran: signal-sweep (light wave), web-swing (comic acrobat swinging node to node), plasma-clash, warp-jump, comic-burst, cyber-cascade, ember-flare, arcade-chomp; random picks one. Off in the Lite performance tier and under reduced motion.
- When to change: Pick another option when the default does not match how you work.

### `mec.noodle.intensity` - Finish effect + wires: intensity

- Default: `normal` · Type: combo · Source: `js/c2c_noodle_styles.js:643`
- What it does: Glow strength and particle budget of the noodle looks and completion FX: subtle (0.6x glow, half the particles), normal, cinematic (1.35x glow, 1.5x particles).
- When to change: Pick another option when the default does not match how you work.

### `mec.noodle.reduced_motion` - Finish effect + wires: motion

- Default: `system` · Type: combo · Source: `js/c2c_noodle_styles.js:653`
- What it does: system = follow the operating system's reduce-motion setting; on = never animate wires or play completion FX; off = animate even when the system asks for reduced motion.
- When to change: Pick another option when the default does not match how you work.

### `c2c.completion_fx.chime` - Chime: play

- Default: `false` · Type: boolean · Source: `js/c2c_completion_fx.js:109`
- What it does: (No tooltip in source; registered as "C2C finish chime: play when a run succeeds".)
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.completion_fx.chime_style` - Chime: tone

- Default: `arpeggio` · Type: combo · Source: `js/c2c_completion_fx.js:111`
- What it does: (No tooltip in source; registered as "C2C finish chime: tone".)
- When to change: Pick another option when the default does not match how you work.

### `c2c.celebrations.enabled` - Milestones: celebrate milestones

- Default: `true` · Type: boolean · Source: `js/c2c_celebrations.js:311`
- What it does: (No tooltip in source; registered as "C2C › Celebrations › Enabled".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.celebrations.confetti` - Milestones: confetti

- Default: `true` · Type: boolean · Source: `js/c2c_celebrations.js:312`
- What it does: (No tooltip in source; registered as "C2C › Celebrations › Confetti".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.celebrations.sound` - Milestones: sound

- Default: `false` · Type: boolean · Source: `js/c2c_celebrations.js:313`
- What it does: (No tooltip in source; registered as "C2C › Celebrations › Sound chime".)
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.celebrations.easterEggs` - Milestones: easter eggs

- Default: `true` · Type: boolean · Source: `js/c2c_celebrations.js:314`
- What it does: (No tooltip in source; registered as "C2C › Celebrations › Easter eggs".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

## Align & guides

### `c2c.align.enabled` - Align: on

- Default: `true` · Type: boolean · Source: `js/c2c_align.js:815`
- What it does: The whole feature: guide lines, snapping, align shortcuts and menu entries.
- When to change: Turn it off if you never use it; off leaves no drag listeners and no canvas drawing.

### `c2c.align.guides` - Smart guide lines while dragging (Alt+Shift+G)

- Default: `false` · Type: boolean · Source: `js/c2c_align.js:817`
- What it does: Shows a line when the dragged node or group lines up with another one.
- When to change: Turn it on to line nodes up while you drag.

### `c2c.align.snap` - Snap to the guides

- Default: `guides` · Type: combo · Source: `js/c2c_align.js:819`
- What it does: `guides` snaps while the lines are shown, `always` also with the lines off, `never` only shows the lines.
- When to change: Choose `never` if nodes must stay exactly where you drop them.

### `c2c.align.equalSpacing` - Equal-spacing guides

- Default: `true` · Type: boolean · Source: `js/c2c_align.js:821`
- What it does: Also shows and snaps to equal gaps between neighbours.
- When to change: Turn it off if you only want edges and centres.

### `c2c.align.snapPx` - Snap distance (screen px)

- Default: `8` · Type: number · Source: `js/c2c_align.js:823`
- What it does: How close an edge or centre must be before a line shows and the node snaps.
- When to change: Raise it for a stronger pull, lower it for a lighter one.

### `c2c.align.gridSnap` - Snap to the canvas grid when no guide is near

- Default: `false` · Type: boolean · Source: `js/c2c_align.js:825`
- What it does: Uses ComfyUI's own grid size. Needs snapping on; a guide wins over the grid.
- When to change: Turn it on if you keep nodes on the grid.

### `c2c.align.bypassKey` - Key that pauses guides during a drag

- Default: `shift` · Type: combo · Source: `js/c2c_align.js:827`
- What it does: `shift`, `ctrl` (Shift or Ctrl) or `alt` (Shift or Alt). Press Ctrl or Alt after the drag has started.
- When to change: Change it if you want to pause without ComfyUI's Shift grid snap.

### `c2c.align.color` - Guide colour

- Default: `mauve` · Type: combo · Source: `js/c2c_align.js:830`
- What it does: A colour of the C2C theme; it follows the theme.
- When to change: Change it if the lines are hard to see on your canvas.

### `c2c.align.thickness` - Guide thickness (screen px)

- Default: `1.5` · Type: number · Source: `js/c2c_align.js:831`
- What it does: Line width of the guides.
- When to change: Raise it on a high-resolution screen.

### `c2c.align.shortcuts` - Align shortcuts (Alt+A, Alt+Shift+arrows ...)

- Default: `true` · Type: boolean · Source: `js/c2c_align.js:832`
- What it does: The align keys. Off: the menu and the command palette still work.
- When to change: Turn it off if the keys get in your way.

### `c2c.align.groups` - Include groups

- Default: `true` · Type: boolean · Source: `js/c2c_align.js:834`
- What it does: Groups can be lined up and are snap targets. Off: a drag that carries a group is left alone.
- When to change: Turn it off to align nodes only.

### `c2c.align.minGap` - Smart align / distribute: minimum gap (graph units)

- Default: `30` · Type: number · Source: `js/c2c_align.js:836`
- What it does: Smallest space that Smart align and Distribute leave between nodes.
- When to change: Raise it for more space between nodes.

## Canvas & wires

### `mec.autolayout.enabled` - Auto-layout: Tidy in the canvas menu

- Default: `true` · Type: boolean · Source: `js/c2c_autolayout.js:235`
- What it does: (No tooltip in source; registered as "Auto-layout: show Tidy in the canvas right-click menu (never runs on its own)".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `mec.autolayout.col_gap` - Auto-layout: horizontal gap (px)

- Default: `60` · Type: number · Source: `js/c2c_autolayout.js:241`
- What it does: (No tooltip in source; registered as "Auto-layout: horizontal gap (px)".)
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `mec.autolayout.row_gap` - Auto-layout: vertical gap (px)

- Default: `40` · Type: number · Source: `js/c2c_autolayout.js:247`
- What it does: (No tooltip in source; registered as "Auto-layout: vertical gap (px)".)
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.linkSnap.matchingSlot` - Wire drop snaps to the matching slot

- Default: `true` · Type: boolean · Source: `js/c2c_link_snap.js:89`
- What it does: Release a wire anywhere on a node (also over a widget) and it connects to the first slot of the matching type, with the snap preview while you hover. ComfyUI 1.52 otherwise targets the widget under the pointer and does nothing when the type does not fit. Off = ComfyUI's own behaviour.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `mec.compatibility_hints.enabled` - Highlight matching slots while dragging a wire

- Default: `true` · Type: boolean · Source: `js/c2c_compatibility_hints.js:130`
- What it does: Pulse green rings around input slots that accept the link being dragged.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.connectedHighlight.enabled` - Trace connections on hover / select

- Default: `true` · Type: boolean · Source: `js/c2c_connected_highlight.js:175`
- What it does: Hover (or select) a node and the wires running to/from it light up, each in its own colour with a matching ring on both slots — so you can see exactly which slot connects to which, even under a custom noodle.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.autoConnector.enabled` - Auto-connect: wire up newly added nodes

- Default: `false` · Type: boolean · Source: `js/c2c_auto_connector.js:102`
- What it does: When you add a node on its own, wire it to the nearest node on its left: every free input whose type has exactly one matching output there. Exact types only; nothing is wired when two nodes are about equally near or when ComfyUI already wired the new node. One Ctrl+Z removes the wires. Opt-in.
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.autoconnect.enabled` - Auto-connect: learn from my connections

- Default: `true` · Type: boolean · Source: `js/c2c_autoconnect.js:442`
- What it does: Records which nodes you connect so the predictor behind 'Double-click a slot -> Suggest and connect a node' improves. The double-click itself is chosen in C2C > Productivity > Slot double-click.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.slotDoubleClick` - Double-click a slot

- Default: `"Suggest and connect a node (experimental)"` (DBL_DEFAULT = DBL_SUGGEST in js/_c2c_slot_dblclick.js) · Type: combo · Source: `js/c2c_slot_getset.js:162`
- What it does: What a double-click on a node's slot does. Nothing: ComfyUI's own behaviour. Get/Set variable: an output gets a SetNode named after the slot, an input a GetNode wired to the most recent matching Set (needs KJNodes). Suggest and connect a node (experimental): inserts the node the predictor expects next.
- When to change: Pick another option when the default does not match how you work.

### `mec.wire_labels.enabled` - Wire labels (double-click a wire to name it)

- Default: `true` · Type: boolean · Source: `js/c2c_wire_labels.js:245`
- What it does: (No tooltip in source; registered as "Wire Labels: double-click connection to name it".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.graph.repairMistypedLinks` - Repair mistyped wires

- Default: `true` · Type: boolean · Source: `js/c2c_link_integrity.js:98`
- What it does: When a workflow loads (or a wire is made) and a wire into a Code2Collapse node carries a type its socket cannot take (an IMAGE on a list widget, ...), move it to the node's first free socket that takes it, or remove it. A toast says what moved.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.linkedValues.enabled` - Linked values: on

- Default: `true` · Type: boolean · Source: `js/c2c_linked_values.js:307`
- What it does: (No tooltip in source; registered as "C2C ▸ Linked Values: enabled".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.linkedValues.propagate_master_only` - Linked values: only the master value spreads

- Default: `false` · Type: boolean · Source: `js/c2c_linked_values.js:312`
- What it does: (No tooltip in source; registered as "C2C ▸ Linked Values: master-only propagation".)
- When to change: Off by default; turn it on when you want this behaviour.

### `C2C.BypassManager.ApplyToNew` - Bypass manager: new nodes follow their type

- Default: `false` · Type: boolean · Source: `js/c2c_bypass_manager.js:109`
- What it does: A node you add takes the mode of its type when every other node of that type is bypassed (or muted). Loading a workflow never changes saved modes.
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.focusMode.enabled` - Focus mode

- Default: `false` · Type: boolean · Source: `js/c2c_focus_mode.js:186`
- What it does: (No tooltip in source; registered as "C2C › Focus mode".)
- When to change: Off by default; turn it on when you want this behaviour.

### `mec.isolate.enabled` - Isolate subgraph: menu entry

- Default: `true` · Type: boolean · Source: `js/c2c_isolate_subgraph.js:108`
- What it does: (No tooltip in source; registered as "Isolate Subgraph: right-click node → Isolate".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `mec.isolate.dim` - Isolate subgraph: dim the rest (0-1)

- Default: `0.18` · Type: number · Source: `js/c2c_isolate_subgraph.js:114`
- What it does: (No tooltip in source; registered as "Isolate Subgraph: dimmed alpha (0..1)".)
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.subgraph.auto_promote_widgets` - Subgraphs: show inner widgets on the subgraph node

- Default: `true` · Type: boolean · Source: `js/c2c_compose_node.js:457`
- What it does: When using C2C Pack, also expose every internal widget as an input on the new subgraph node.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.subgraph.hide_widget_sockets` - Subgraphs: hide socket dots on widget rows

- Default: `false` · Type: boolean · Source: `js/c2c_compose_node.js:471`
- What it does: For a cleaner look, mark inline-widget inputs to render without a left-edge socket dot. Real (non-widget) sockets are always shown.
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.subgraph.smart_title` - Subgraphs: smart title

- Default: `true` · Type: boolean · Source: `js/c2c_compose_node.js:464`
- What it does: Use the inner node names as the packed subgraph's title instead of 'New Subgraph'.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.coreFix.subgraphAutogrowLinks` - Subgraphs: Convert to Subgraph keeps links on their inputs

- Default: `true` · Type: boolean · Source: `js/c2c_subgraph_autogrow_fix.js:116`
- What it does: ComfyUI moves the links of nodes with growing input lists (for example MiniMax H3 Reference to Video) onto the wrong inputs when they are converted into a subgraph. This puts each link back where it was. Off = ComfyUI's own behaviour.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.coreFix.clearStaleWidgetValues` - Clear workflow forgets old widget values

- Default: `true` · Type: boolean · Source: `js/c2c_clear_stale_widgets.js:63`
- What it does: ComfyUI keeps the widget values of cleared nodes, and a node added after 'Clear workflow' can take an old node's value (for example its sampler). This clears them, as ComfyUI already does for saved workflows. Off = ComfyUI's own behaviour.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

## Editing & shortcuts

### `c2c.commandPalette.enabled` - Command palette (Ctrl+K)

- Default: `true` · Type: boolean · Source: `js/c2c_command_palette.js:519`
- What it does: Open a universal fuzzy launcher that searches across workflow nodes, add-node types, settings, and extension commands.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.workflowFind.enabled` - Find in this workflow (Ctrl+F)

- Default: `true` · Type: boolean · Source: `js/c2c_workflow_find.js:589`
- What it does: When enabled, Ctrl+F opens a fuzzy finder over the nodes already on the canvas. Disable to restore the stock ComfyUI add-node search.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.bookmarks.enabled` - Node bookmarks (Alt+B, Ctrl+Shift+1..9)

- Default: `true` · Type: boolean · Source: `js/c2c_node_bookmarks.js:232`
- What it does: (No tooltip in source; registered as "Node bookmarks strip (Alt+B, Ctrl+Shift+1..9)".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.bulkEdit.enabled` - Bulk Value Editor (Alt+Shift+E)

- Default: `true` · Type: boolean · Source: `js/c2c_bulk_edit.js:265`
- What it does: (No tooltip in source; registered as "Bulk Value Editor (Alt+Shift+E)".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.expressionFields.enabled` - Expressions in number fields (=expr)

- Default: `true` · Type: boolean · Source: `js/c2c_expression_fields.js:250`
- What it does: Type `=512*2` or `=$5.width/2` into any INT/FLOAT widget.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.modelSwap.enabled` - Quick-swap models (Ctrl+M)

- Default: `true` · Type: boolean · Source: `js/c2c_model_swap.js:274`
- What it does: (No tooltip in source; registered as "C2C ▸ Quick-Swap Models (Ctrl+M)".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.modelSwap.lorasOnly` - Quick-swap models: LoRA loaders only

- Default: `false` · Type: boolean · Source: `js/c2c_model_swap.js:279`
- What it does: (No tooltip in source; registered as "C2C ▸ Quick-Swap: LoRA loaders only".)
- When to change: Off by default; turn it on when you want this behaviour.

### `mec.clipboard.autoCopy` - Copy node metadata with Ctrl+C

- Default: `true` · Type: boolean · Source: `js/c2c_clipboard.js:1093`
- What it does: When enabled, plain Ctrl+C also writes a portable JSON payload (with widget values, link metadata and source-pack info) to the OS clipboard. Disable to use only LiteGraph's native clipboard. The diagnostics sidebar's Clipboard tab still lets you re-copy any past payload manually.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.reset.enabled` - Ctrl+R resets nodes to their defaults

- Default: `false` · Type: boolean · Source: `js/c2c_reset_to_defaults.js:314`
- What it does: When ON, Ctrl+R resets the selected nodes (or, after a confirmation, all nodes) to their defaults. OFF: Ctrl+R reloads the page as usual. Right-click a node for 'Reset to ORIGINAL'.
- When to change: Turn on if you want Ctrl+R to reset nodes instead of reloading the page.

### `mec.seed_sweep.enabled` - Seed sweep (right-click menu)

- Default: `true` · Type: boolean · Source: `js/c2c_seed_sweep.js:149`
- What it does: Queue multiple prompts with sequential seed values from a node's right-click menu.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `mec.batch_runner.enabled` - Batch runner (right-click menu)

- Default: `true` · Type: boolean · Source: `js/c2c_batch_runner.js:561`
- What it does: Sweep one or more widgets over a list of values and auto-queue all combinations.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `mec.batch_runner.max_runs` - Batch runner: most runs per batch

- Default: `256` · Type: number · Source: `js/c2c_batch_runner.js:568`
- What it does: Hard ceiling on how many prompts a single batch can queue (1–4096).
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.group_presets.enabled` - Group presets: on

- Default: `true` · Type: boolean · Source: `js/c2c_group_presets.js:594`
- What it does: Save selections as reusable presets and recall via the 📚 button.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.overlays.groupPresetsBtn` - Group presets: show button

- Default: `false` · Type: boolean · Source: `js/c2c_overlay_visibility.js:130`
- What it does: 📚 save & recall node-group templates.
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.ab_split.enabled` - A/B split: on

- Default: `true` · Type: boolean · Source: `js/c2c_ab_canvas.js:1137`
- What it does: Capture last runs and offer ⚖ compare overlay.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.overlays.abSplitBtn` - A/B split: show button

- Default: `false` · Type: boolean · Source: `js/c2c_overlay_visibility.js:98`
- What it does: ⚖ compare last two outputs.
- When to change: Off by default; turn it on when you want this behaviour.

### `mec.sticky_notes.enabled` - Sticky notes (right-click the canvas)

- Default: `true` · Type: boolean · Source: `js/c2c_sticky_notes.js:216`
- What it does: (No tooltip in source; registered as "Sticky Notes: right-click canvas → Add".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `mec.token_counter.enabled` - Token counter on prompt boxes

- Default: `true` · Type: boolean · Source: `js/c2c_token_counter.js:194`
- What it does: Show a live x/77 token-count under CLIPTextEncode prompts.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

## Workflows & files

### `c2c.migrate.auto` - Update old C2C nodes when a workflow loads

- Default: `true` · Type: boolean · Source: `js/c2c_auto_migrate.js:86`
- What it does: When a workflow uses a C2C node that was merged or removed, replace it with its successor as the workflow loads (links and values carried over, anything that cannot be is listed). Off = ComfyUI asks.
- When to change: Turn off only to inspect an old workflow exactly as saved.

### `c2c.workflowDrop.enabled` - Load a workflow when a .json file is dropped

- Default: `true` · Type: boolean · Source: `js/c2c_workflow_drop.js:121`
- What it does: Drop a workflow/API .json onto the canvas to load it. Hold Shift to use ComfyUI's native handler instead.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.safeDrop.enabled` - Safe image drop: on

- Default: `true` · Type: boolean · Source: `js/c2c_safe_image_drop.js:135`
- What it does: (No tooltip in source; registered as "C2C ▸ Safe image drop (corrupt metadata fallback)".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.safeDrop.mode` - Safe image drop: mode

- Default: `auto` · Type: combo · Source: `js/c2c_safe_image_drop.js:142`
- What it does: (No tooltip in source; registered as "C2C ▸ Safe drop mode".)
- When to change: Pick another option when the default does not match how you work.

### `c2c.safeDrop.confirmWorkflow` - Safe image drop: ask before loading a workflow found in an image

- Default: `false` · Type: boolean · Source: `js/c2c_safe_image_drop.js:154`
- What it does: Off (default): dropping an image with an embedded ComfyUI workflow loads it automatically. On: show the metadata inspector first.
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.metaInspect.enabled` - Show image metadata when a PNG is dropped

- Default: `true` · Type: boolean · Source: `js/c2c_metadata_inspector.js:237`
- What it does: (No tooltip in source; registered as "C2C ▸ Metadata Inspector on PNG drop".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.autocheckpoint.enabled` - Auto-checkpoint: on

- Default: `true` · Type: boolean · Source: `js/c2c_autocheckpoint.js:330`
- What it does: (No tooltip in source; registered as "C2C ▸ Auto-Checkpoint ▸ Enabled".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.autocheckpoint.ringSize` - Auto-checkpoint: snapshots kept

- Default: `20` (RING_MAX_DEFAULT = 20 in js/c2c_autocheckpoint.js) · Type: slider · Source: `js/c2c_autocheckpoint.js:332`
- What it does: (No tooltip in source; registered as "C2C ▸ Auto-Checkpoint ▸ Ring size".)
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.autocheckpoint.showButton` - Auto-checkpoint: show button

- Default: `true` · Type: boolean · Source: `js/c2c_autocheckpoint.js:334`
- What it does: (No tooltip in source; registered as "C2C ▸ Auto-Checkpoint ▸ Show top-left button".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.undo_panel.enabled` - Undo panel: keep graph snapshots

- Default: `true` · Type: boolean · Source: `js/c2c_undo_panel.js:538`
- What it does: Snapshot the graph after each change so the Undo Panel can step back through it.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.undo_panel.max` - Undo panel: snapshots kept

- Default: `30` · Type: number · Source: `js/c2c_undo_panel.js:539`
- What it does: How many snapshots to keep. Each one holds a copy of the graph, so a large number costs memory.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.overlays.undoBtn` - Undo panel: show button

- Default: `false` · Type: boolean · Source: `js/c2c_overlay_visibility.js:122`
- What it does: ↶ Undo history viewer.
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.reset.settingsButton` - Reset every C2C setting to its default

- Default: `(empty)` · Type: _renderResetSettingsButton · Source: `js/c2c_reset_to_defaults.js:307`
- What it does: Lists the C2C settings that differ from their defaults and asks before changing anything.
- When to change: Use it when C2C behaves unexpectedly after many changes; it lists what differs and asks before resetting.

## Performance & memory

### `c2c.perf.mode` - Performance mode

- Default: `"Auto (recommended)"` (_readStoredMode() in js/_c2c_lite.js falls back to MODE_AUTO; the choice is also mirrored in the browser's localStorage) · Type: combo · Source: `js/_c2c_lite.js:163`
- What it does: Auto (recommended) enables Lite when the browser renders without a GPU (SwiftShader, llvmpipe, etc.). Lite turns off eye-candy and always-on overlays while keeping functional tools. Applies after a page reload.
- When to change: Pick Lite on a weak or software-rendered browser (no GPU, remote desktop, VM) or when the canvas stutters; Full forces every visual extra on. Reload the page after changing it.

### `c2c.autobatch.mode` - Image batching

- Default: `"internal"` (the server file /c2c/autobatch/config is the source of truth; the panel shows three buttons Off / Internal / Universal) · Type: three-button choice · Source: `js/c2c_autobatch.js:187`
- What it does: Internal (default): C2C's own image / mask nodes and the measured core list split a long batch into memory-sized chunks when it would not fit, and give the same result. Universal: any author's image / mask nodes, each checked frame-independent first (experimental). Off: never split. Per node type: right-click a node > Image batching for this node type. Env C2C_AUTOBATCH=0 overrides everything.
- When to change: Off when you suspect batching changes a result or you are measuring a node on its own; Universal (experimental) to let other packs' image / mask nodes split long batches. Batching kill switch for the whole server: environment variable C2C_AUTOBATCH=0 (C2C_AUTOBATCH_ADAPTERS=0 for the Universal adapters only; nodes/_autobatch.py, nodes/_autobatch_adapters.py).

### `c2c.memGuard.enabled` - Memory guard: on

- Default: `true` · Type: boolean · Source: `js/c2c_memory_guard.js:126`
- What it does: Auto-frees C2C caches/preview blobs before the browser tab runs out of JS heap (prevents 'Aw, Snap' OOM crashes).
- When to change: Leave on. Turn off only to rule it out while profiling the browser.

### `c2c.memGuard.warnPct` - Memory guard: trim at browser memory (%)

- Default: `75` · Type: slider · Source: `js/c2c_memory_guard.js:128`
- What it does: Heap usage at which to start flushing C2C caches.
- When to change: Lower it if the browser tab crashes or freezes on long videos; raise it if trims happen too often on a machine with plenty of RAM.

### `c2c.browser.headroomGb` - Keep GPU memory free for the browser (GB)

- Default: `0` · Type: slider · Source: `js/c2c_browser_guard.js:230`
- What it does: Reserves GPU memory for the browser and desktop so 3D views are less likely to lose WebGL context. 0 = ComfyUI's own default.
- When to change: Raise it if the browser or desktop goes black / WebGL is lost during runs; lower it to give models more VRAM on a dedicated render machine.

### `c2c.gpu.spillNotice` - Tell me when GPU memory spills into system RAM

- Default: `true` · Type: boolean · Source: `js/c2c_gpu_spill.js:46`
- What it does: After a run, a one-time notice if it used more GPU memory than the card has (Windows' NVIDIA driver then uses system RAM, many times slower), with the driver setting that fixes it.
- When to change: Turn off if the notice is noise on a machine where spilling is expected.

### `c2c.distributed.enabled` - Multi-GPU: on

- Default: `true` · Type: boolean · Source: `nodes/_c2c_settings.py:296` · Env override: `C2C_DISTRIBUTED`
- What it does: Split work across several GPUs (C2C Distributed nodes). Off: the C2C Distributed nodes stop with an error that says it is switched off, and models they patched earlier run as a normal single-GPU call.
- When to change: Turn off on a single-GPU machine or to rule multi-GPU out while debugging.

### `c2c.distributed.idleUnloadS` - Multi-GPU: unload idle GPU workers after (s)

- Default: `0` · Type: number · Source: `nodes/_c2c_settings.py:301` · Env override: `C2C_DISTRIBUTED_IDLE_UNLOAD_S`
- What it does: C2C Distributed keeps a model loaded on each extra GPU between runs. After this many idle seconds it is unloaded to free VRAM; 0 = keep it loaded.
- When to change: Set a value (seconds) to free GPU workers' memory between runs; 0 keeps them.

## Run monitoring

### `mec.system_hud.enabled` - System HUD: on

- Default: `true` · Type: boolean · Source: `js/c2c_system_hud.js:510`
- What it does: (No tooltip in source; registered as "System HUD — show queue/VRAM/cost chip".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.overlays.systemHud` - System HUD: show

- Default: `true` · Type: boolean · Source: `js/c2c_overlay_visibility.js:57`
- What it does: Bottom-right chip with queue depth + VRAM + AI $ today.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `mec.system_hud.vram` - System HUD: include GPU memory

- Default: `true` · Type: boolean · Source: `js/c2c_system_hud.js:520`
- What it does: (No tooltip in source; registered as "System HUD — include VRAM usage".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `mec.system_hud.cost` - System HUD: include AI cost

- Default: `true` · Type: boolean · Source: `js/c2c_system_hud.js:527`
- What it does: (No tooltip in source; registered as "System HUD — include AI cost".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.statsPill.enabled` - Stats pill: on

- Default: `true` · Type: boolean · Source: `js/c2c_stats_pill.js:764`
- What it does: Single live-stat pill (VRAM/Queue/AI$). Scroll-wheel cycles between them; click expands a navbar with all of them.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.statsPill.placement` - Stats pill: placement

- Default: `manager` · Type: combo · Source: `js/c2c_stats_pill.js:779`
- What it does: Where the System HUD pill lives. 'manager' = top-right next to OmniPill; 'dock' = floating bottom-right above other HUD chips.
- When to change: Pick another option when the default does not match how you work.

### `c2c.statusStrip.enabled` - Status strip, bottom right (older)

- Default: `false` · Type: boolean · Source: `js/C2C_status_strip.js:209`
- What it does: Legacy floating strip — off by default. The OmniBar (C2C pill in the Manager bar) is the canonical stats surface.
- When to change: Off by default; turn it on when you want this behaviour.

### `mec.progress_hud.enabled` - Progress HUD: per-node overlay

- Default: `true` · Type: boolean · Source: `js/c2c_progress_hud.js:271`
- What it does: (No tooltip in source; registered as "Progress HUD — enable per-node overlay".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `mec.progress_hud.eta` - Progress HUD: time left and rate

- Default: `true` · Type: boolean · Source: `js/c2c_progress_hud.js:281`
- What it does: (No tooltip in source; registered as "Progress HUD — show ETA + rate".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.insight.enabled` - Per-node time and memory: on

- Default: `true` · Type: boolean · Source: `nodes/_c2c_settings.py:245` · Env override: `C2C_INSIGHT`
- What it does: Measures each node's run time and memory and shows it under the node. Off: the executor hook is not installed at all.
- When to change: Turn off to remove the per-node timing badges and their bookkeeping.

### `mec.insight_overlay.always_on` - Per-node time and memory: always show badges

- Default: `false` · Type: boolean · Source: `js/nukenodemax/insight_overlay.js:209`
- What it does: Paint VRAM/timing badges below every node continuously. When OFF (default), badges are still computed and visible on right-click → Insight, but the canvas stays clean. Disable this if the badges scale awkwardly when you zoom the canvas.
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.int.pollMs` - INT badge: refresh every (ms)

- Default: `4000` (DEFAULT_POLL_MS = 4000 in js/c2c_int_badge.js; minimum MIN_POLL_MS = 1500) · Type: number · Source: `js/c2c_int_badge.js:1129`
- What it does: Minimum 1500 ms.
- When to change: Raise to poll less often on slow machines.

### `c2c.int.windowSeconds` - INT badge: runtime window (s)

- Default: `300` (DEFAULT_WINDOW_S = 300 in js/c2c_int_badge.js) · Type: number · Source: `js/c2c_int_badge.js:1122`
- What it does: How far back to look for runtime errors / OOMs / VRAM peaks.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.flamegraph.enabled` - Flame graph: on

- Default: `true` · Type: boolean · Source: `js/c2c_flamegraph.js:544`
- What it does: Show the ⏱ button for the execution flame graph.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.flamegraph.auto_show` - Flame graph: open after each run

- Default: `false` · Type: boolean · Source: `js/c2c_flamegraph.js:555`
- What it does: Automatically open the flame graph panel when a prompt finishes.
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.overlays.flamegraphBtn` - Flame graph: show button

- Default: `false` · Type: boolean · Source: `js/c2c_overlay_visibility.js:114`
- What it does: ⏱ per-node execution timing.
- When to change: Off by default; turn it on when you want this behaviour.

### `mec.complexity_hud.enabled` - Complexity HUD: on

- Default: `true` · Type: boolean · Source: `js/c2c_complexity_hud.js:361`
- What it does: Show the Easy/Medium/Advanced complexity chip at the top of the canvas.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.overlays.complexityHud` - Complexity HUD: show

- Default: `true` · Type: boolean · Source: `js/c2c_overlay_visibility.js:65`
- What it does: Workflow complexity / node count badge.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `mec.cost_estimator.enabled` - Cost estimator: on

- Default: `true` · Type: boolean · Source: `js/c2c_cost_estimator.js:512`
- What it does: Show 💰 button to predict render time before queueing.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.overlays.costBtn` - Cost estimator: show button

- Default: `false` · Type: boolean · Source: `js/c2c_overlay_visibility.js:106`
- What it does: 💰 estimate render cost.
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.tensor_inspector.enabled` - Tensor inspector

- Default: `true` · Type: boolean · Source: `nodes/_c2c_settings.py:287` · Env override: `C2C_TENSOR_INSPECTOR`
- What it does: Right-click a node -> 'Inspect tensor outputs'. Off also skips the executor hook that measures every node's outputs (from the next start).
- When to change: Turn off if per-node statistics slow a run with very large tensors.

### `c2c.wsLogger.enabled` - WebSocket logger: on

- Default: `true` · Type: boolean · Source: `js/c2c_ws_logger.js:243`
- What it does: (No tooltip in source; registered as "C2C ▸ WebSocket Logger: enabled".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.wsLogger.buffer_size` - WebSocket logger: messages kept

- Default: `500` · Type: slider · Source: `js/c2c_ws_logger.js:248`
- What it does: (No tooltip in source; registered as "C2C ▸ WebSocket Logger: buffer size".)
- When to change: Raise to keep more history when debugging; lower to save memory.

### `c2c.omnibar.visible` - OmniBar: show

- Default: `true` · Type: boolean · Source: `js/c2c_omnibar.js:1242`
- What it does: Hide OmniBar entirely (re-enable here to bring it back).
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.omnibar.position` - OmniBar: position

- Default: `"top"` · Type: combo · Source: `js/c2c_omnibar.js:1228`
- What it does: Where the OmniBar lives. Defaults to top edge.
- When to change: Pick another option when the default does not match how you work.

### `c2c.omnibar.density` - OmniBar: density

- Default: `comfortable` · Type: combo · Source: `js/c2c_omnibar.js:1250`
- What it does: Comfortable shows labels; Compact forces icon-only mode (also auto-enabled when viewport is narrow or position is left/right).
- When to change: Pick another option when the default does not match how you work.

## Errors & help

### `c2c.overlays.errorToast` - Error pop-ups: show

- Default: `true` · Type: boolean · Source: `js/c2c_overlay_visibility.js:177`
- What it does: Bottom-center error toasts.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.error_toast.enabled` - Error pop-ups: rewrite in plain English

- Default: `true` · Type: boolean · Source: `js/c2c_error_toast.js:548`
- What it does: Rewrite red error toasts using the MEC error explainer.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.ai.errorTranslator.enabled` - Error panel: large plain-English panel

- Default: `true` · Type: boolean · Source: `js/c2c_ai_error_translator.js:350`
- What it does: When a workflow fails, pop a large red panel that explains the error in simple English with fix steps.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.ai.errorTranslator.autoAskAI` - Error panel: ask AI for a deeper explanation

- Default: `false` · Type: boolean · Source: `js/c2c_ai_error_translator.js:354`
- What it does: Also stream a model-written explanation automatically (needs Ollama or a cloud key). Off = offline rule pack only.
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.doctor.showButton` - Workflow doctor: show button

- Default: `true` · Type: boolean · Source: `js/c2c_workflow_doctor.js:386`
- What it does: (No tooltip in source; registered as "C2C â–¸ Doctor â–¸ Show top-left button".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.issues.button.show` - Workflow issues: show button

- Default: `true` · Type: boolean · Source: `js/c2c_workflow_issues.js:587`
- What it does: The '⚠ N workflow issues' button appears while the graph has stale model names or unconnected required inputs. Drag it anywhere; right-click it to reset or hide it. Off = no button (the list still opens from the command 'C2C: Open workflow issues').
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.issues.button.size` - Workflow issues: button size

- Default: `normal` · Type: combo · Source: `js/c2c_workflow_issues.js:598`
- What it does: (No tooltip in source; registered as "Workflow Issues button size".)
- When to change: Pick another option when the default does not match how you work.

### `c2c.graphHealth.enabled` - Graph health overlay (dead ends, loops, loose wires)

- Default: `true` · Type: boolean · Source: `js/c2c_graph_health.js:367`
- What it does: (No tooltip in source; registered as "Graph health overlay (dead/cycle/dangling)".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.whats_wired.enabled` - What's wired: workflow legend

- Default: `true` · Type: boolean · Source: `js/c2c_whats_wired.js:594`
- What it does: Floating window summarising the active pipeline (model, sampler, size, LoRAs, conditioning, prompts, outputs).
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.overlays.whatsWired` - What's wired: show chip

- Default: `true` · Type: boolean · Source: `js/c2c_overlay_visibility.js:73`
- What it does: Live link / wire summary chip.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.workflow_wizard.enabled` - Workflow wizard: on

- Default: `true` · Type: boolean · Source: `js/c2c_workflow_wizard.js:764`
- What it does: Show 🧙 button to launch step-by-step workflow wizards.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.overlays.wizardBtn` - Workflow wizard: show button

- Default: `false` · Type: boolean · Source: `js/c2c_overlay_visibility.js:82`
- What it does: 🧙 floating wizard launcher (already in C2C Launcher sidebar).
- When to change: Off by default; turn it on when you want this behaviour.

### `mec.node_explain.surface` - Node explainer: where it shows

- Default: `panel` · Type: combo · Source: `js/c2c_node_explain.js:1658`
- What it does: Where node/slot info is shown. 'panel' = fixed bottom-right dock (draggable, sticky). 'popover' = floating bubble next to node (legacy).
- When to change: Pick another option when the default does not match how you work.

### `mec.node_explain.dwell_ms` - Node explainer: hover delay (ms)

- Default: `250` (DEFAULT_DWELL_MS = 250 in js/c2c_node_explain.js) · Type: slider · Source: `js/c2c_node_explain.js:1697`
- What it does: How long to hover a node title before the explanation card appears. Lower = snappier.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `mec.node_explain.backend` - Node explainer: AI backend

- Default: `auto` · Type: combo · Source: `js/c2c_node_explain.js:1666`
- What it does: Which backend to use for 'What does this node do?' hover tooltips. auto = a local GGUF model if one is installed, else the built-in text (never a paid service). api = your cloud provider key: every hover is a paid request. gguf = local model only. off = built-in text only.
- When to change: Pick another option when the default does not match how you work.

### `mec.node_explain.gguf_quant` - Node explainer: GGUF quantisation

- Default: `Q4_K_M` · Type: combo · Source: `js/c2c_node_explain.js:1674`
- What it does: Which Qwen3.5-2B quantisation to use for local inference.
- When to change: Pick another option when the default does not match how you work.

### `c2c.inspector.ai_widget_blurb` - Node explainer: AI descriptions of widgets

- Default: `true` · Type: boolean · Source: `js/c2c_node_explain.js:1687`
- What it does: When a widget has no written description, ask the LLM backend for one and cache it. Turn this off to keep the inspector entirely offline - written descriptions still show.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.depcheck.enabled` - Warn about pip conflicts after a Manager install

- Default: `true` · Type: boolean · Source: `js/c2c_dep_conflict_modal.js:319`
- What it does: When ComfyUI-Manager finishes installing a pack, check its requirements.txt against the live environment and pop a modal listing any breaking or risky version conflicts.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.registry.showOnBoot` - Show the component status notice at start-up

- Default: `true` · Type: boolean · Source: `js/c2c_registry_status.js:222`
- What it does: Pop a non-blocking notice in the bottom-right when any optional C2C backend failed to load.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

## AI

### `c2c.ai.paused` - Pause all AI calls

- Default: `false` · Type: boolean · Source: `js/c2c_ai_status_bar.js:419`
- What it does: (No tooltip in source; registered as "C2C ▸ AI ▸ Pause all AI calls".)
- When to change: Turn on to stop every AI request at once (privacy, cost, offline).

### `c2c.ai.explainer.enabled` - 'Explain with AI' in the node menu

- Default: `true` · Type: boolean · Source: `js/c2c_ai_explainer.js:337`
- What it does: (No tooltip in source; registered as "C2C ▸ AI ▸ Show 'Explain with AI' in node menu".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.ai.hudVisible` - AI chip in the OmniBar

- Default: `true` · Type: boolean · Source: `js/c2c_ai_status_bar.js:417`
- What it does: (No tooltip in source; registered as "C2C ▸ AI ▸ Show OmniBar AI chip".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.overlays.aiStatusBar` - AI status pills, top right

- Default: `true` · Type: boolean · Source: `js/c2c_overlay_visibility.js:49`
- What it does: ⚡ active-backend / $ daily cost / ● online pills + flyout.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `mec.surprise_me.enabled` - Surprise me: on

- Default: `true` · Type: boolean · Source: `js/c2c_surprise_me.js:400`
- What it does: Show 🎰 button (left-click = use default profile, right-click = picker).
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.overlays.surpriseBtn` - Surprise me: show button

- Default: `false` · Type: boolean · Source: `js/c2c_overlay_visibility.js:90`
- What it does: 🎰 randomize seeds & queue.
- When to change: Off by default; turn it on when you want this behaviour.

### `mec.surprise_me.profile` - Surprise me: default profile

- Default: `mild` · Type: combo · Source: `js/c2c_surprise_me.js:408`
- What it does: Profile used on left-click. Right-click the 🎰 button to switch.
- When to change: Pick another option when the default does not match how you work.

### `mec.surprise_me.dry_run` - Surprise me: try without queueing

- Default: `false` · Type: boolean · Source: `js/c2c_surprise_me.js:424`
- What it does: Mutate widgets without queueing a prompt — useful for inspecting what changed.
- When to change: Off by default; turn it on when you want this behaviour.

### `mec.surprise_me.spice_prompts` - Surprise me: AI style tags (chaos profile only)

- Default: `false` · Type: boolean · Source: `js/c2c_surprise_me.js:417`
- What it does: When the chaos profile runs, append one short AI-generated style descriptor to the first positive CLIPTextEncode.
- When to change: Off by default; turn it on when you want this behaviour.

## Previews & video

### `c2c.preview.method` - Sampler preview: method

- Default: `auto` · Type: combo · Source: `js/c2c_preview_toggle.js:43`
- What it does: Live denoising preview inside the sampler node — works for core KSampler AND Kijai WanVideoSampler. 'Auto' picks the right previewer per model on every run: video/Wan latents get the TAESD path (their own video previewer — taehv if you drop taew2_1/taew2_2.safetensors in models/vae_approx, otherwise a Wan-factor Latent2RGB fallback), and image latents (SD/SDXL/Flux) get core Auto (TAESD when the decoder is present, else fast Latent2RGB). Force a single method with the other options. 'Off' = no preview.
- When to change: Change when sampler previews are too slow or too low in quality.

### `c2c.preview.noForce` - Sampler preview: do not force it on

- Default: `false` · Type: boolean · Source: `nodes/_c2c_settings.py:276` · Env override: `C2C_NO_FORCE_PREVIEW`
- What it does: C2C switches ComfyUI's sampler previews on at start-up so long video runs show progress. On: leave ComfyUI's own preview setting alone.
- When to change: Turn on if you set the preview method yourself in core settings and C2C should not override it.

### `c2c.preview.videoFrame` - Video preview: frame shown

- Default: `"sweep"` · Type: combo · Source: `nodes/_c2c_settings.py:281` · Env override: `C2C_PREVIEW_VIDEO_FRAME`
- Options: `sweep`, `middle`, `first`
- What it does: Which frame of a video latent the sampler preview shows. sweep: the next frame on every preview (motion and temporal problems become visible); middle: one frame from the centre; first: frame 0, ComfyUI's own behaviour.
- When to change: Pick another option when the default does not match how you work.

### `c2c.video.autoDecoder` - Load video: automatic decoder may use

- Default: `"exact"` · Type: combo · Source: `nodes/_c2c_settings.py:306` · Env override: `C2C_VIDEO_AUTO`
- Options: `exact`, `fast`, `gpu`
- What it does: Load Video (C2C) with decoder 'auto': exact = always the exact reader (measured as fast on the CPU); fast / gpu = allow the ffmpeg fast path (gpu: NVDEC) for large loads after a self-check.
- When to change: Change when a clip decodes wrongly or slowly with the automatic choice.

### `c2c.video.uploadMaxMB` - Load video: largest upload (MB)

- Default: `20000` · Type: number · Source: `nodes/_c2c_settings.py:237` · Env override: `C2C_UPLOAD_MAX_MB`
- What it does: Biggest single file Load Video (C2C) / Load Images accept from the upload button.
- When to change: Lower to refuse very large uploads on a shared server; raise for huge source files.

### `c2c.video.sourceProxy` - Load video: write a source proxy

- Default: `true` · Type: boolean · Source: `nodes/_c2c_settings.py:272` · Env override: `C2C_SAVE_SOURCE_PROXY`
- What it does: Save Video (C2C) also writes a small H.264 proxy of the clip for the player and review.
- When to change: Turn off to save disk space when you never scrub the source in the player.

### `c2c.framePlayer.proxyAbove` - Frame player: one proxy video above (frames)

- Default: `120` · Type: number · Source: `nodes/_c2c_settings.py:312` · Env override: `C2C_FRAME_PLAYER_PROXY_ABOVE`
- What it does: Clips longer than this reach the Video Frame Player as ONE small proxy video instead of a picture per frame (bounded disk and browser memory). 0 = always one picture per frame.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.video.frameCacheMB` - Load video: decoded frame cache (MB)

- Default: `512` · Type: number · Source: `nodes/_c2c_settings.py:318` · Env override: `C2C_FRAME_CACHE_MB`
- What it does: RAM kept for recently decoded image-sequence frames, so overlapping window reads do not decode the same files again. 0 = no cache.
- When to change: Lower on low-RAM machines; raise for smoother scrubbing of long clips.

### `c2c.video.pixelKeepMB` - Pixel readout: keep recent images (MB)

- Default: `256` · Type: number · Source: `nodes/_c2c_settings.py:323` · Env override: `C2C_PIXEL_KEEP_MB`
- What it does: RAM kept for the latest CPU images so a pixel readout click still answers after the run. 0 = weak references only (a click may answer 'gone').
- When to change: Lower on low-RAM machines.

### `c2c.video.saveFfmpeg` - Save video: encode with FFmpeg

- Default: `true` · Type: boolean · Source: `nodes/_c2c_settings.py:262` · Env override: `C2C_SAVE_FFMPEG`
- What it does: Save Video (C2C) uses an installed FFmpeg for the codecs it supports (NVENC, ProRes, ...). Off: always the built-in PyAV encoder.
- When to change: Turn off only when FFmpeg is missing or misbehaves on this machine.

### `c2c.saveVideo.naming` - Save video: file naming

- Default: `"Folder Version Incrementer"` · Type: combo · Source: `nodes/_c2c_settings.py:213`
- Options: `Folder Version Incrementer`, `ComfyUI counter`
- What it does: (No tooltip in source; registered as "Save Video file naming".)
- When to change: Pick another option when the default does not match how you work.

### `mec.frame_overlay.enabled` - Frame scrubber on multi-image previews: on

- Default: `true` · Type: boolean · Source: `js/c2c_frame_overlay.js:228`
- What it does: (No tooltip in source; registered as "Frame Overlay: scrubber on multi-image previews".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.overlays.frameOverlay` - Frame scrubber on multi-image previews: show

- Default: `true` · Type: boolean · Source: `js/c2c_overlay_visibility.js:157`
- What it does: Sample frame thumbnails drawn over video nodes.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `mec.frame_overlay.fps` - Frame scrubber on multi-image previews: playback FPS

- Default: `12` · Type: number · Source: `js/c2c_frame_overlay.js:235`
- What it does: (No tooltip in source; registered as "Frame Overlay: playback FPS".)
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.vme.previewMaxPx` - Video mask editor: frame size (long side, 0 = original)

- Default: `4096` · Type: number · Source: `js/video_mask_editor.js:1583`
- What it does: Frames larger than this are shown scaled down. The mask is always painted at the clip's own resolution.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.vme.sampledFrames` - Video mask editor: sampled frames

- Default: `32` · Type: number · Source: `js/video_mask_editor.js:1586`
- What it does: When no exact frame plan is available, sample this many evenly spaced frames from the video preview element.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.vme.cacheFrames` - Video mask editor: decoded frames kept

- Default: `48` · Type: number · Source: `js/video_mask_editor.js:1589`
- What it does: Decoded frames kept in memory while the editor is open.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.vme.playFps` - Video mask editor: playback FPS

- Default: `12` · Type: number · Source: `js/video_mask_editor.js:1591`
- What it does: Frames per second when the editor plays the clip.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.matte.viewer` - Matte: viewer

- Default: `true` · Type: boolean · Source: `nodes/_c2c_settings.py:249` · Env override: `C2C_VIEWER`
- What it does: The interactive viewer on Mask + Matting and the SAM nodes. Off: their plain widgets (picks as a text box). A saved selection still applies, so results never change.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.matte.livePreview` - Matte: live preview while running

- Default: `true` · Type: boolean · Source: `nodes/_c2c_settings.py:253` · Env override: `C2C_MASK_LIVE_PREVIEW`
- What it does: While Mask + Matting runs, its viewer shows the matte of the newest finished frame and the frame count (at most twice a second, one small frame). Off: the result only at the end.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.matte.sam31Refine` - Matte: SAM 3.1 refine pass

- Default: `false` · Type: boolean · Source: `nodes/_c2c_settings.py:269` · Env override: `MEC_SAM31_REFINE`
- What it does: One extra refinement pass on SAM 3.1's mask logits (slower).
- When to change: Off by default; turn it on when you want this behaviour.

### `c2c.inpaintCrop.livePreview` - Inpaint crop: live preview

- Default: `true` · Type: boolean · Source: `js/c2c_inpaint_crop_live.js:88`
- What it does: Inpaint Crop Pro's preview follows a changed crop setting right away (from the last run's masks). Off = the preview changes only when the node runs.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.seedvr2.preview` - SeedVR2: preview

- Default: `true` · Type: boolean · Source: `nodes/_c2c_settings.py:291` · Env override: `C2C_SEEDVR2_PREVIEW`
- What it does: Live before/after view on the SeedVR2 Video Upscaler. Off also stops wrapping the upscaler for new runs (a module wrapped earlier stays wrapped until restart).
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `mec.colorspace_badges.enabled` - Colour-space badges on image outputs

- Default: `true` · Type: boolean · Source: `js/c2c_colorspace_badges.js:131`
- What it does: (No tooltip in source; registered as "Colorspace Badges: show inferred OCIO/colorspace on IMAGE nodes".)
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

## Colour management

### `c2c.video.cm.processing` - Processing

- Default: `"Auto"` · Type: combo · Source: `nodes/_c2c_settings.py:222`
- Options: `Auto`, `Exact CPU`, `OCIO GPU`
- What it does: (No tooltip in source; registered as "Processing".)
- When to change: Change when footage needs a specific colour pipeline instead of Auto.

### `c2c.video.cm.builtinConfig` - Built-in OCIO config

- Default: `"studio (latest)"` · Type: combo · Source: `nodes/_c2c_settings.py:218`
- Options: `studio (latest)`, `cg (latest)`, `studio ACES 1.3`, `cg ACES 1.3`
- What it does: (No tooltip in source; registered as "Built-in OCIO config".)
- When to change: Change to match the colour config version your pipeline uses.

### `c2c.video.cm.ocioConfig` - OCIO config file (used when $OCIO is not set)

- Default: `""` · Type: text · Source: `nodes/_c2c_settings.py:216`
- What it does: (No tooltip in source; registered as "OCIO config file (used when $OCIO is not set)".)
- When to change: Set to your studio OCIO config path when $OCIO is not set in the environment.

### `c2c.video.cm.view` - Display view (empty = the config's default)

- Default: `""` · Type: text · Source: `nodes/_c2c_settings.py:224`
- What it does: (No tooltip in source; registered as "Display view (empty = the config's default)".)
- When to change: Set when a specific display view is needed instead of the config default.

## Models & downloads

### `c2c.models.neverDownload` - Never download models

- Default: `false` · Type: boolean · Source: `nodes/_c2c_settings.py:230` · Env override: `C2C_NO_DOWNLOADS`
- What it does: On: no node of CustomNodePacks, WanNodeExperiments, WanAnimatePreprocessV2 or GLM-Image downloads model weights, even with its own 'Allow Download' ticked; nodes use installed copies or their labelled model-free method and say which model is missing. Downloads you start yourself (Model Browser) are not affected.
- When to change: Turn on for offline / air-gapped machines or metered connections.

### `c2c.models.fallbacks` - Model-free fallbacks

- Default: `true` · Type: boolean · Source: `nodes/_c2c_settings.py:258` · Env override: `C2C_MODEL_FALLBACK`
- What it does: When a mask / matting model is missing, run the labelled model-free method instead of stopping with an error.
- When to change: Turn off when you want a run to fail loudly instead of using a model-free fallback.

### `c2c.lora_scrubber.enabled` - LoRA scrubber

- Default: `true` · Type: boolean · Source: `js/c2c_lora_scrubber.js:204`
- What it does: Right-click a LoRA loader → 'Scrub strength_model' for an inline slider.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

## Vault

### `c2c.vault.scope` - Unlock applies to

- Default: `"Selected nodes"` · Type: combo · Source: `js/c2c_vault.js:2292`
- What it does: Selected nodes: lock/seal a canvas selection into a vault node. Whole workflow: encrypt the entire saved file, or seal every node into one vault.
- When to change: Whole workflow when the entire saved file should be encrypted or sealed; Selected nodes to seal only a selection.

### `c2c.vault.ttlMinutes` - Unlock lasts (minutes)

- Default: `480` · Type: number · Source: `nodes/_c2c_settings.py:265` · Env override: `C2C_VAULT_TTL_MINUTES`
- What it does: How long an unlocked Vault stays unlocked. 0 = until ComfyUI restarts.
- When to change: Lower on shared machines; 0 or less means the unlock never expires.

## OmniScale

### `OmniScale.ApiKey` - API key

- Default: `(empty)` · Type: text · Source: `ComfyUI-OmniScale/web/omniscale.js:201`
- What it does: Magnific API key. This is not the webhook secret.
- When to change: Set once to use OmniScale; never paste it into a workflow.

### `c2c.omniscale.check` - Check the OmniScale connection (API key or Magnific sign-in)

- Default: `(empty)` · Type: renderCheckButton · Source: `js/c2c_omniscale_key.js:67`
- What it does: Asks the active OmniScale / Magnific nodes whether they can reach the service: an API key set (OmniScale pack) or a signed-in account (CustomNodePacks' copy).
- When to change: Change only when the description above applies to you.

### `c2c.omniscale.httpTimeoutS` - Network timeout (seconds)

- Default: `30` · Type: number · Source: `ComfyUI-OmniScale/web/omniscale_settings.js:31`
- What it does: How long one request may wait for the server (uploads and downloads get 4x). MAGNIFIC_HTTP_TIMEOUT_SECONDS overrides this when it is set.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.omniscale.restWorkers` - Requests in parallel

- Default: `4` · Type: number · Source: `ComfyUI-OmniScale/web/omniscale_settings.js:41`
- What it does: How many tasks are submitted or checked at the same time. It changes speed, not how many tasks are paid for (the cost gate decides that). MAGNIFIC_REST_WORKERS overrides this.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.omniscale.restMaxRetries` - Attempts per request

- Default: `3` · Type: number · Source: `ComfyUI-OmniScale/web/omniscale_settings.js:70`
- What it does: Attempts for a request the server refused before doing any work (rate limit, 425 / 429) and for free GETs. A paid submit that may have been accepted is never sent twice. MAGNIFIC_REST_MAX_RETRIES overrides this.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.omniscale.restPollS` - Status check interval (seconds)

- Default: `3` · Type: number · Source: `ComfyUI-OmniScale/web/omniscale_settings.js:51`
- What it does: Time between free status checks of a running task. MAGNIFIC_REST_POLL_SECONDS overrides this.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.omniscale.restDeadlineS` - Give up waiting after (seconds)

- Default: `3000` · Type: number · Source: `ComfyUI-OmniScale/web/omniscale_settings.js:60`
- What it does: The node stops waiting after this long; tasks already accepted keep running on the provider and a re-run picks them up instead of paying again. MAGNIFIC_REST_DEADLINE_SECONDS overrides this.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.omniscale.maxDownloadGB` - Largest result download (GB)

- Default: `4` · Type: number · Source: `ComfyUI-OmniScale/web/omniscale_settings.js:80`
- What it does: A result larger than this is refused (videos stream to disk). MAGNIFIC_MAX_DOWNLOAD_BYTES (in bytes) overrides this.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.omniscale.maxImagesGB` - Largest all-frames IMAGE batch (GB of RAM, 0 = half the free RAM)

- Default: `0` · Type: number · Source: `ComfyUI-OmniScale/web/omniscale_settings.js:21`
- What it does: A run whose images output would need more RAM than this is refused before anything is sent. The environment variable OMNISCALE_MAX_IMAGES_GB overrides this when it is set.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.omniscale.maxWaveFrames` - Frames sent at once on the per-frame path

- Default: `8` · Type: number · Source: `ComfyUI-OmniScale/web/omniscale_settings.js:11`
- What it does: Paid upscales go out in waves of at most this many frames; after a failed wave no new wave is sent. The environment variable OMNISCALE_MAX_WAVE_FRAMES overrides this when it is set.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.omniscale.retouchMaxEdge` - Retouch: longest edge sent (px)

- Default: `2048` · Type: number · Source: `ComfyUI-OmniScale/web/omniscale_settings.js:90`
- What it does: Images Retouch sends a picture scaled to at most this edge (a multiple of 8); the provider renders it inside one request and times out on very large pictures. MAGNIFIC_RETOUCH_MAX_EDGE overrides this.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

## LTX-Enhanced

### `c2c.ltxe.enabled` - Load the LTX-Enhanced nodes (restart to apply)

- Default: `true` · Type: boolean · Source: `ComfyUI-LTX-Enhanced/web/ltxe_settings.js:10`
- What it does: Off: after the next restart the pack registers no nodes, and saved workflows show them as missing instead of running something different. LTXE_DISABLE=1 does the same and wins.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.ltxe.hdr.enabled` - Load the SDR -> HDR helper nodes (restart to apply)

- Default: `true` · Type: boolean · Source: `ComfyUI-LTX-Enhanced/web/ltxe_settings.js:19`
- What it does: Off: after the next restart only the HDR helper nodes are left out. LTXE_DISABLE_HDR=1 does the same and wins.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

### `c2c.ltxe.tiling.enabled` - LTXE Tiled Model splits the model call into tiles

- Default: `true` · Type: boolean · Source: `ComfyUI-LTX-Enhanced/web/ltxe_settings.js:28`
- What it does: Off: LTXE Tiled Model passes the model through unchanged (applies to the next run). LTXE_DISABLE_TILING=1 does the same and wins.
- When to change: Leave on; turn it off when you do not use this feature or want less on screen.

## NukeMax

### `c2c.nukemax.uploadMaxMB.exr` - Largest EXR upload (MB)

- Default: `4096` · Type: number · Source: `ComfyUI-NukeMaxNodes/web/nukemax_settings.js:10`
- What it does: Biggest single file the EXR reader accepts from its upload button. The environment variable NUKEMAX_UPLOAD_MAX_MB overrides this when it is set.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

### `c2c.nukemax.uploadMaxMB.media` - Largest media upload (MB)

- Default: `16384` · Type: number · Source: `ComfyUI-NukeMaxNodes/web/nukemax_settings.js:20`
- What it does: Biggest single file the media reader accepts from its upload button. The environment variable NUKEMAX_UPLOAD_MAX_MB overrides this when it is set.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.

## MiniMax H3

### `c2c.minimax.autoContinue` - Let long H3 jobs queue their next run by themselves

- Default: `true` · Type: boolean · Source: `ComfyUI-MiniMaxSuite/web/mmx_settings.js:10`
- What it does: Off: H3 Job Controller and Subject Track stop after each run, and you queue the next one. A node's own auto_continue option must also be on. The environment variable H3_AUTO_CONTINUE=0 switches this off when it is set.
- When to change: Turn off when a long H3 job should stop after each run instead of queueing the next one.

## Wan experiments

### `c2c.wne.proxyCacheMB` - Video proxy cache size (MB)

- Default: `2048` · Type: number · Source: `ComfyUI-WanNodeExperiments/web/js/wne_settings.js:10`
- What it does: Disk space the Video Import preview proxies may use; the oldest proxies are removed first. The environment variable WNE_PROXY_CACHE_MB overrides this when it is set.
- When to change: Keep the default unless it does not suit your machine or graph; the description names the trade-off.
