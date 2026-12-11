# Finish effects

A finish effect plays once after a run that succeeds. The default is a short light effect on the wires. You can choose a
full-screen scene instead: 34 film scenes, 32 classic effects, or Random.

## Choose one

- **Settings > C2C > Celebrations > Choose and preview...** shows a picture of every effect. Click a picture to play it,
  *Use* to choose it, and the tick box to put it in the random set. Nothing ticked means Random may pick any effect.
- **Right-click the canvas > Finish scene.** Film scenes and Classics each have their own list.

A click or Esc skips a scene, and the click still reaches what is under it. Reduced motion and the Lite performance mode
play nothing. You can also set the title text, strength, length, picture size, a shortest run time and "only when the
whole queue is done".

## Film scenes

| Scene | Saved name | What you see |
|---|---|---|
| John Wick | `film-john-wick` | A fight in a hall of mirrors and neon; a gold coin joins the title |
| Joker | `film-joker` | The dance on the long stairs, coloured smoke, a hand of cards |
| The Lord of the Rings: the One Ring | `film-one-ring` | The ring falls through fire, its script lights up, the burning eye |
| Batman: the Dark Knight | `film-dark-knight` | Rain, the signal on the clouds, a dive from a gargoyle, the landing on a tower |
| Superman: Man of Steel | `film-man-of-steel` | One fist on the ice, the take-off, up into the sunrise |
| The Flash | `film-scarlet-bolt` | A red and gold bolt; time stops and the rain hangs in the air |
| Avengers: portals | `film-portals` | One man with a shield, then the portals open behind him |
| Doctor Strange: mirror city | `film-mirror-city` | The city bends and closes like a kaleidoscope |
| Spider-Verse | `film-spider-verse` | The leap into a printed city, then four of them side by side |
| Spider-Man: web swing | `film-web-swing` | He swings between towers and hangs under the title; one of two suits |
| Jurassic Park: storm rex | `film-storm-rex` | Rings in a cup of water, then the tyrannosaur in the jeep lights |
| Dune: sand worm | `film-sand-worm` | The thumper beats and the worm opens over two riders |
| Godzilla: atomic breath | `film-atomic-king` | The back plates light up one by one, then the blue beam |
| Akira: bike slide | `film-neo-slide` | The red bike turns broadside and slides to a stop |
| Mad Max Fury Road: war rig | `film-storm-rig` | The rig races from a wall of dust and lightning |
| Terminator 2: liquid metal | `film-liquid-steel` | Drops of metal become a man; his arm becomes a blade |
| Interstellar: black hole | `film-black-hole` | A ring ship passes the glowing, bent disc |
| Inception: folding city | `film-folding-city` | A Paris street rolls up over our heads |
| Back to the Future: clock tower | `film-clock-tower` | Lightning, the wire, and two lines of fire on the road |
| Pirates of the Caribbean: ghost ship | `film-ghost-ship` | The ship bursts out of the sea and the kraken takes it |
| Kill Bill | `film-kill-bill` | Shadows on a blue paper wall, one cut, the yellow suit |
| Everything Everywhere: the bagel | `film-everything-bagel` | The black bagel pulls the world in until a googly eye answers |
| Alien | `film-alien` | A motion tracker counts down, then the ceiling moves |
| Oppenheimer | `film-oppenheimer` | One silent white point, then the fire |
| Blade Runner 2049 | `film-blade-runner` | A giant woman of light bends down to one small man |
| Saber duel (Star Wars style) | `film-saber-duel` | Two fencers, three exchanges, crossed blades |
| Light grid race (Tron style) | `film-light-grid` | Two racers, light walls, two discs that meet |
| Code rain (Matrix style) | `film-code-rain` | Invented signs pour down and lock into the title |
| Beam trap (Ghostbusters style) | `film-beam-trap` | Two beams pull a wisp of light into a floor box |
| Neon noir corridor | `film-neon-noir` | A detective, a wet corridor, three lamps shot out |
| Night drive | `film-night-drive` | A palm coast at sunset and a sliding car |
| Golden blade | `film-golden-blade` | A cloaked knight draws one wide golden arc |
| Ring world | `film-ring-world` | Light runs round a huge band of land |
| Voxel night | `film-voxel-night` | A falling star block; the blocks build the title |

The scenes are drawn in code while they play. No film pictures, music or logo files are included, and this pack is not
connected with the films or their owners.

## Speed

Nothing is loaded at start. A scene is fetched when it first plays, and nothing runs between plays. Some scenes use small
shader programs; they get ready before the picture appears, so the first play can start a moment late. With *picture size*
on `auto`, a slow computer gets a smaller picture. If a scene cannot be loaded, the effect on the wires plays instead.

Old saved names (`tron`, `saber-duel`, `confetti`, ...) still play their own classic effect.
