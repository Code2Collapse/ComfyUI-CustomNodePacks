"""Which outputs of a node the running prompt reads (L9.607 X17). Standard library only - safe to import anywhere.

ComfyUI hands a node the ORIGINAL prompt as its hidden PROMPT input (execution.py: dynprompt.get_original_prompt()).
A node made by node expansion (C2C Vault, loops, any GraphBuilder expansion: ids like '7.0.0.12') is never in it, and
nothing in it reads that node's outputs; core passes {} when there is no dynamic prompt at all. In those cases the
prompt cannot say which outputs are wired, and "nothing found" must not be read as "nothing linked".
"""

from __future__ import annotations

from typing import Any, Optional, Set


def output_links(prompt: Any, unique_id: Any) -> Optional[Set[int]]:
    """The output slots of node `unique_id` that some node of `prompt` reads, or None when the prompt cannot tell.

    None (unknown linkage) when `prompt` is None, empty or not a dict, `unique_id` is None, or the node is neither a
    node of `prompt` nor read by any of its nodes (an expanded node). Otherwise the exact set of linked slots, so
    callers that know the node keep their old answers bit for bit."""
    if unique_id is None or not isinstance(prompt, dict) or not prompt:
        return None
    uid = str(unique_id)
    linked: Set[int] = set()
    referenced = False
    for node in prompt.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, dict):
            continue
        for value in inputs.values():
            if isinstance(value, (list, tuple)) and len(value) == 2 and str(value[0]) == uid:
                try:
                    linked.add(int(value[1]))
                    referenced = True
                except (TypeError, ValueError):
                    pass
    if not referenced and uid not in prompt and uid not in {str(k) for k in prompt}:
        return None
    return linked


def running_prompt(unique_id: Any) -> Optional[dict]:
    """L9.646: the prompt now running that holds node `unique_id` (from PromptServer's queue), or None.

    Core calls IS_CHANGED with PROMPT = {} (execution.py: get_input_data(..., dynprompt=None)), so a node whose
    cache key depends on which of its outputs are wired reads the running prompt here (same as Facepoints)."""
    if unique_id is None:
        return None
    try:
        import server  # ComfyUI PromptServer; absent in unit tests
        queue = server.PromptServer.instance.prompt_queue
        with queue.mutex:
            items = list(getattr(queue, "currently_running", {}).values())
    except Exception:  # noqa: BLE001
        return None
    uid = str(unique_id)
    for item in items:
        p = item[2] if isinstance(item, (list, tuple)) and len(item) > 2 else None
        if isinstance(p, dict) and uid in p:
            return p
    return None
