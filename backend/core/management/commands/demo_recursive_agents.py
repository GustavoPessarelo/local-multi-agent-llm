"""One real, bounded collaboration through the same persisted chat executor."""
import json
import re
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError
from django.test import override_settings

from core.models import ChatRun, Flow, FlowVersion, Message, Project
from core.orchestration import validate_graph
from core.runtime import execute_chat_run


class Command(BaseCommand):
    help = "Run one real recursive orchestration demonstration with an existing local model."

    def add_arguments(self, parser):
        parser.add_argument("--url", default="http://127.0.0.1:1235/v1")
        parser.add_argument("--model", default="trtllm/Qwen2.5-3B-Instruct")
        parser.add_argument("--output", type=Path, default=Path("experiments/recursive-demo-result.json"))

    def handle(self, *args, **options):
        model = options["model"]
        graph = validate_graph({"rootId": "root", "nodes": [
            {"id": "root", "name": "Coordinator", "model": model, "temperature": 0, "maxTokens": 384,
             "systemPrompt": "Coordinate a customer quote. You do not know the private catalog price or freight policy. Ask the authorized agents for facts you need. For dependent work, read the actual result before asking the next specialist and include the verified finding in your task. Once sufficient facts are returned, calculate and explain the quote to the customer. Choose the calls yourself; do not invent specialist answers."},
            {"id": "pricing", "name": "Pricing specialist", "model": model, "temperature": 0, "maxTokens": 256,
             "description": "Knows the private catalog unit price and computes merchandise subtotals.",
             "systemPrompt": "The catalog unit price of one box is 23 dollars. Compute the goods subtotal for the quantity requested by your caller and explain it. You do not know freight. Return your actual findings to the caller."},
            {"id": "shipping", "name": "Shipping specialist", "model": model, "temperature": 0, "maxTokens": 256,
             "description": "Knows the private domestic freight policy. Requires a verified merchandise subtotal.",
             "systemPrompt": "Domestic freight costs 19 dollars when the verified merchandise subtotal is below 400 dollars, otherwise it is free. Use the subtotal your caller supplies; explain the applicable rule and freight. Do not invent prices or change the subtotal."},
        ], "edges": [{"source": "root", "target": "pricing"}, {"source": "root", "target": "shipping"}]})
        project = Project.objects.create(name="Step 2 real collaboration")
        conversation = project.conversations.create(title="Verified customer quote")
        flow = Flow.objects.create(project=project, name="Quote specialists", active_version=1)
        version = FlowVersion.objects.create(flow=flow, version=1, graph=graph)
        message = Message.objects.create(conversation=conversation, role="user", content=
            "Quote 17 boxes with domestic shipping. Obtain the actual catalog subtotal and apply the actual freight policy, which depends on that verified subtotal. Explain the goods cost, freight and final total.")
        # Keep the demonstration out of the general worker queue; use the exact
        # same executor directly so a pre-existing worker cannot consume it twice.
        run = ChatRun.objects.create(conversation=conversation, flow_version=version, user_message=message,
                                     model=model, status="running")
        with override_settings(LOCAL_LLM_BASE_URL=options["url"], AGENT_MAX_LLM_CALLS=8, AGENT_MAX_ITERATIONS=4):
            execute_chat_run(run.id)
        run.refresh_from_db()
        root_id = run.agent_state.get("root")
        root = run.agent_state.get("frames", {}).get(root_id, {})
        delegated_results = [e for e in run.events if e.get("type") == "tool_result" and
                             e.get("invocationId") == root_id and e.get("tool") == "call_agent"]
        # A single multi-call response alone cannot satisfy caller-resume: there
        # must be a later root inference after an actual child answer returned.
        turns = [e for e in run.events if e.get("type") == "assistant_response" and e.get("invocationId") == root_id]
        calls_after_return = any(e["id"] > delegated_results[0]["id"] and e.get("finishReason") == "tool_calls" for e in turns) if delegated_results else False
        success = run.status == "completed" and len(delegated_results) >= 2 and calls_after_return
        payload = {"status": "completed" if success else "blocked", "run_id": run.id, "model": model,
                   "graph": graph, "output": run.output, "error": run.error,
                   "caller_delegated_after_actual_return": calls_after_return, "state": run.agent_state, "events": run.events}
        payload["task_validation"] = {"expected_goods_subtotal": 391, "expected_freight": 19, "expected_total": 410,
            "final_contains_expected_amounts": all(re.search(r"\b" + str(n) + r"\b", run.output) for n in (391, 19, 410))}
        options["output"].parent.mkdir(parents=True, exist_ok=True)
        options["output"].write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self.stdout.write(json.dumps({"status": payload["status"], "run_id": run.id, "output": run.output,
                                     "error": run.error, "task_validation": payload["task_validation"],
                                     "llm_calls": run.agent_state.get("llm_calls"), "trace": str(options["output"])}, indent=2))
        if not success:
            raise CommandError("The real model did not complete the required resumed multi-agent exchange; actual trace preserved.")
