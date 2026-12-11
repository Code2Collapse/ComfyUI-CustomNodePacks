/** Nodes 2.0: every new C2C node (all packs) stores the height it is shown with (see keepShownHeight). */
import { app } from "../../scripts/app.js";
import { c2cFolder } from "./c2c_widget_cards.js";
import { keepShownHeight } from "./c2c_ui/nodes2.js";

app.registerExtension({
    name: "C2C.ShownHeight",
    nodeCreated(node) {
        if (c2cFolder(node?.constructor?.nodeData)) keepShownHeight(node);
    },
});
