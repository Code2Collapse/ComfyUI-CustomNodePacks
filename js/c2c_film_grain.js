/** L9.589 U2.8 lazy stub — loads js/lazy/c2c_film_grain.mjs on first FilmGrainMEC node. */
import { registerLazyNodeExtension } from "./lazy/_lazy_node.mjs";
registerLazyNodeExtension({
    name: "C2C.FilmGrainUI",
    match: (d) => d?.name === "FilmGrainMEC",
    load: () => import("./lazy/c2c_film_grain.mjs"),
});
