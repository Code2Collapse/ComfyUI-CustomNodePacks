/**
 * c2c_ui/errors_core.js - plain-English error explanation shared by every C2C surface (L9.169 "error explanation",
 * A25 spec 3.2). No DOM: Node-tested.
 *   explainError(raw)   the AI error translator's rule table (validation + runtime), moved verbatim
 *   EXCEPTION_TEXT       exception type -> one sentence, the integrity badge's table, moved verbatim
 * Both adopters (js/c2c_ai_error_translator.js, js/c2c_int_badge.js) import these now; their text is unchanged.
 *
 * License: Apache-2.0
 */

export function explainError(raw) {
    if (!raw || typeof raw !== "string") return "Something went wrong while running this workflow.";
    const rules = [
        // ── Validation errors (fire BEFORE the run — the most common failures) ──
        [/required input.*missing|required_input_missing|missing.*required input/i, "A required input on this node isn't connected or filled in. Wire something into the empty (highlighted) socket."],
        [/value.*not in.*list|value_not_in_list|not in \[/i, "The option chosen on the node no longer exists — a model/file was renamed, moved, or isn't installed. Re-open the dropdown and pick a valid one."],
        [/value.*smaller than.*min|value_smaller_than_min/i, "A number on the node is below its allowed minimum. Raise it."],
        [/value.*(bigger|larger) than.*max|value_(bigger|larger)_than_max/i, "A number on the node is above its allowed maximum. Lower it."],
        [/bad_linked_input|return type.*mismatch|does not match.*input type|type mismatch/i, "Two connected nodes don't speak the same type — a wire links an output to an input that expects something else. Connect compatible sockets (matching colours)."],
        [/invalid prompt|prompt has no outputs|does not have outputs|cannot execute because/i, "The workflow can't run as wired — usually nothing is connected to a Save/Preview output, or a node upstream is missing an input."],
        [/custom validation failed|VALIDATE_INPUTS|validation failed/i, "The node rejected your settings during its own check. Re-read the node's tooltips and fix the flagged field."],
        // ── Runtime (traceback) errors ──
        [/AttributeError.*NoneType|NoneType.*attribute/i, "A required input is not connected. Check the node that failed — one of its input sockets is empty."],
        [/CUDA out of memory|out of memory/i, "Your GPU ran out of memory. Lower the resolution or batch size, or restart ComfyUI with --lowvram."],
        [/FileNotFoundError|No such file|cannot find the file/i, "A model or file is missing. Check that the file the node points to actually exists."],
        [/KeyError/i, "A setting or key the node expected is missing. Check the node's parameters and inputs."],
        [/mat1 and mat2 shapes cannot be multiplied|size mismatch|RuntimeError.*size|shape/i, "Two things don't fit together (sizes don't match). The connected models or images are from different families — check they belong together."],
        [/expected .* channels.*but got/i, "Wrong latent type. You connected a latent from a different model family (e.g. Flux into SD1.5). Use the matching checkpoint and VAE."],
        [/ConnectionError|HTTPError|Max retries|Connection refused/i, "Could not reach a server or service. Make sure the service (Ollama, API, etc.) is running."],
        [/expected .* but got|dtype|scalar type/i, "Wrong data type between two nodes. The output type doesn't match what the next node expects."],
        [/ModuleNotFoundError|ImportError|No module named/i, "A required Python package is missing. The node pack needs something installed — check its requirements.txt."],
        [/ValueError/i, "A value passed into the node is not allowed. Check the numbers/text you entered on the node."],
        [/IndexError|out of range/i, "The node tried to read past the end of a list — usually an empty batch or a missing item upstream."],
    ];
    for (const [re, msg] of rules) if (re.test(raw)) return msg;
    const line = raw.split("\n").reverse().find(l => l.trim() && !l.startsWith(" ") && !l.startsWith("\t")) || raw.slice(0, 140);
    return "Error: " + line.trim();
}

export const EXCEPTION_TEXT = Object.freeze({
    "OutOfMemoryError":       "GPU ran out of VRAM. Try a smaller batch or lower resolution.",
    "torch.cuda.OutOfMemoryError": "GPU ran out of VRAM. Try a smaller batch or lower resolution.",
    "RuntimeError":           "Something went wrong while a node was running.",
    "FileNotFoundError":      "A file the workflow asked for is missing on disk.",
    "PermissionError":        "ComfyUI is not allowed to read or write that path.",
    "ModuleNotFoundError":    "A Python package is missing. Install it (pip install ...) and restart.",
    "ImportError":            "A Python package failed to import \u2014 likely version mismatch.",
    "ValueError":             "A node received an input that isn't a valid value.",
    "TypeError":              "A node received an input of the wrong type.",
    "KeyError":               "A dictionary lookup failed (often a missing config key).",
    "IndexError":             "A list/tensor index is out of range.",
    "ConnectionError":        "A network call to an external service failed.",
    "TimeoutError":           "Something took too long and was cancelled.",
    "JSONDecodeError":        "A JSON file is corrupt or has trailing/missing commas.",
    "AssertionError":         "A safety check inside a node failed \u2014 see the message below.",
    "NotImplementedError":    "This node feature is not implemented yet.",
    "ZeroDivisionError":      "A divide-by-zero happened \u2014 likely an empty mask or zero-length input.",
});
