"""One bounded real function exchange; tool execution belongs to this caller.

python -m inference.demo_structured --url http://127.0.0.1:1235/v1 --model MODEL
"""
import argparse
import json
from pathlib import Path

import httpx

from .structured import validate_arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:1235/v1")
    parser.add_argument("--model", default="trtllm/Qwen2.5-3B-Instruct")
    parser.add_argument("--output", type=Path, default=Path("data/inference/structured-demo.json"))
    args = parser.parse_args()
    tools = [{"type": "function", "function": {"name": "multiply", "description": "Multiply two integers exactly.",
        "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                       "required": ["a", "b"], "additionalProperties": False}}}]
    messages = [{"role": "user", "content": "Use multiply(17, 23) to calculate the total cost of 17 boxes at 23 dollars each. After receiving the actual tool result, explain the total cost and what the multiplication represents."}]
    transcript = {"model": args.model, "messages": messages, "responses": []}
    try:
        with httpx.Client(timeout=120, trust_env=False) as client:
            def complete(choice):
                response = client.post(args.url + "/chat/completions", headers={"x-local-inference-metrics": "1"}, json={"model": args.model,
                    "messages": messages, "tools": tools, "tool_choice": choice, "temperature": 0,
                    "max_tokens": 384})
                if not response.is_success:
                    transcript["failure_response"] = response.json()
                response.raise_for_status()
                payload = response.json()
                transcript["responses"].append(payload)
                return payload["choices"][0]
            first = complete({"type": "function", "function": {"name": "multiply"}})
            assert first["finish_reason"] == "tool_calls", first
            assistant = first["message"]
            messages.append(assistant)
            for call in assistant["tool_calls"]:
                assert call["function"]["name"] == "multiply"
                values = json.loads(call["function"]["arguments"])
                validate_arguments(values, tools[0]["function"]["parameters"])
                assert values == {"a": 17, "b": 23}, values
                result = values["a"] * values["b"]
                transcript.setdefault("executions", []).append({"tool_call_id": call["id"],
                    "name": "multiply", "arguments": values, "result": result, "schema_validated": True})
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"product": result})})
            final = complete("none")
            assert final["finish_reason"] == "stop" and final["message"]["content"]
            assert "391" in final["message"]["content"], final
            assert not final["message"].get("tool_calls") and '"tool_calls"' not in final["message"]["content"], final
            messages.append(final["message"])
            transcript["status"] = "completed"
            print(json.dumps(transcript, indent=2, ensure_ascii=False))
    except Exception as exc:
        transcript.update(status="blocked", error=str(exc))
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
