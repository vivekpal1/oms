"""Host-only, single-request Tinker sampler used by the experimental OMS cells."""

import json
import sys
import uuid


def render_sample(message, stop_reason):
    content = []
    raw = message.get("content") or ""
    if isinstance(raw, str):
        if raw:
            content.append({"type": "text", "text": raw})
    else:
        for part in raw:
            if part["type"] == "text":
                content.append({"type": "text", "text": part["text"]})
            elif part["type"] == "thinking":
                content.append({"type": "thinking", "thinking": part["thinking"]})
    for call in message.get("tool_calls") or []:
        call = call.model_dump() if hasattr(call, "model_dump") else call
        function = call["function"]
        try:
            arguments = json.loads(function["arguments"])
        except (TypeError, ValueError):
            continue
        if isinstance(arguments, dict):
            content.append({"type": "toolCall", "id": f"call_{uuid.uuid4().hex}",
                            "name": function["name"], "arguments": arguments})
    if any(part["type"] == "toolCall" for part in content):
        return content, "toolUse"
    return content, "length" if stop_reason == "length" else "stop"


def sample(request):
    import tinker
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    base = request["base"]
    renderer = get_renderer("tml_v0", get_tokenizer(base))
    prompt = renderer.build_generation_prompt(request["messages"], effort=0.9)
    if prompt.length > request["maxInput"]:
        raise ValueError("Rendered prompt exceeds the input cap")
    service = tinker.ServiceClient(display_name="oms-solbench-r0-mini")
    target = {"model_path": request["checkpoint"]} if request.get("checkpoint") else {"base_model": base}
    client = service.create_sampling_client(**target).result()
    params = tinker.SamplingParams(max_tokens=request["maxTokens"], temperature=0.0,
                                   stop=renderer.get_stop_sequences())
    sequence = client.sample(prompt=prompt, num_samples=1, sampling_params=params).result().sequences[0]
    message, termination = renderer.parse_response(sequence.tokens)
    if not termination.is_clean:
        message = {**message, "tool_calls": []}
    content, stop_reason = render_sample(message, sequence.stop_reason)
    return {"content": content, "stopReason": stop_reason, "input": prompt.length, "output": len(sequence.tokens)}


if __name__ == "__main__":
    try:
        print(json.dumps(sample(json.load(sys.stdin))))
    except Exception as error:
        if getattr(error, "status_code", None) == 429:
            raise SystemExit(3) from None
        raise
