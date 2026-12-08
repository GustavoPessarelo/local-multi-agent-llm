"""Exercise Django submission, the agent worker and the local GPU service."""
import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-3B-Instruct"
SEED = 42


@dataclass(frozen=True)
class Task:
    category: str
    prompt: str
    expected: str
    route: str = ""
    memory: str = ""
    resource: str = ""
    demo: str = ""


def tasks():
    for index in range(5):
        start = 2 + index
        units = [start, start + 3, start + 5]
        yield Task("math", f"CALCULE: {start} × 7. Responda somente o inteiro.", str(start * 7), "math")
        yield Task("code", f"Qual valor o código Python print(sum([{start}, 4, 9])) imprime? Só o inteiro.",
                   str(start + 13), "code")
        yield Task("data", f"Dados CSV, coluna unidades: {units}. Some a coluna. Responda somente o inteiro.",
                   str(sum(units)), "data")
        word = ["violeta", "marfim", "coral", "azul", "prata"][index]
        yield Task("instruction", f"Escreva a palavra {word} em maiúsculas. Responda somente a palavra.",
                   word.upper(), "writing")
        tag = f"ORBITA-{310 + index * 7}"
        yield Task("memory", "Qual é o código do projeto Lira na memória relevante? Escreva somente o código.",
                   tag, memory=f"O código do projeto Lira é {tag}.")
        tool_tag = f"FAROL-{520 + index * 13}"
        yield Task("tools", "Leia o arquivo runbook.txt. Use a ferramenta read_resource para descobrir o "
                   "código FAROL. Responda somente com o código completo.", tool_tag,
                   resource=f"Código de acesso de teste: {tool_tag}\n")
    yield Task("demo_math", "Calcule 17 vezes 19. A resposta deve conter o número correto.", "323",
               demo="reviewed_writing")
    yield Task("demo_code", "Calcule a saída de print(len(set([2, 2, 3, 5]))). Indique o inteiro na resposta.",
               "3", demo="code_lab")
    yield Task("demo_routing", "Analise os dados CSV: vendas 7, 8 e 11. Qual o total das vendas?",
               "26", "data", demo="non_linear_routing")


def calibration_tasks():
    """Application-protocol calibration; disjoint from the 33 evaluation tasks."""
    for index, start in enumerate((91, 98)):
        yield Task("math", f"CALCULE: {start} × 7. Responda somente o inteiro.", str(start * 7), "math")
        yield Task("code", f"Qual valor o código Python print(sum([{start}, 8, 12])) imprime? Só o inteiro.",
                   str(start + 20), "code")
        units = [start, start + 3, start + 5]
        yield Task("data", f"Dados CSV, coluna unidades: {units}. Some a coluna. Responda somente o inteiro.", str(sum(units)), "data")
        word = ("topazio", "cobalto")[index]
        yield Task("instruction", f"Escreva a palavra {word} em maiúsculas. Responda somente a palavra.", word.upper(), "writing")


def fixture_graph(branch):
    solver = "Resolva a solicitação. Depois da linha FINAL, escreva somente o valor solicitado, sem explicações."
    if not branch:
        return {"rootId": "answer", "nodes": [{"id": "answer", "name": "Resposta", "systemPrompt": solver}], "edges": []}
    categories = {"math": "aritmética", "code": "código Python", "data": "dados CSV", "writing": "escrita"}
    router = {
        "id": "triage", "name": "Triagem",
        "systemPrompt": "Classifique: código Python => code; dados CSV => data; texto => writing; "
                        "aritmética => math. Delegue sem resolver. Escreva DELEGATE <id> na primeira linha. "
                        "Copie a solicitação original para a segunda linha.",
    }
    return {
        "rootId": "triage",
        "nodes": [router, *[{"id": key, "name": label, "systemPrompt": solver} for key, label in categories.items()]],
        "edges": [{"source": "triage", "target": key} for key in categories],
    }


def run_suite(root, tasks_to_run, metrics, base_url, embeddings_url, model=MODEL, agent_models=None):
    from django.conf import settings
    from django.core.management import call_command
    from django.test import Client
    from django.test.utils import override_settings

    from core.local_llm import complete
    from core.management.commands.seed_demo_flow import code_lab_graph, non_linear_routing_graph, reviewed_writing_graph
    from core.models import ChatRun, Flow, FlowVersion, MemoryEntry, Project, Resource
    from core.runtime import claim_next_run, execute_chat_run
    from core.tools import ensure_builtin_tools

    demos = {"code_lab": code_lab_graph, "non_linear_routing": non_linear_routing_graph,
             "reviewed_writing": reviewed_writing_graph}
    call_command("migrate", verbosity=0, interactive=False)
    ensure_builtin_tools()
    client = Client(HTTP_HOST="localhost")

    def post(url, payload, wanted):
        response = client.post(url, payload, content_type="application/json")
        if response.status_code != wanted:
            raise RuntimeError(f"{url}: HTTP {response.status_code}: {response.content[:500]!r}")
        return response.json()

    def process(run_id):
        if claim_next_run() != run_id:
            raise RuntimeError("Expected this run at the head of the isolated worker queue.")
        execute_chat_run(run_id)
        return ChatRun.objects.get(id=run_id)

    rows = []
    with metrics.open("a", encoding="utf-8") as log, override_settings(
        TESTING=True, DATA_ROOT=root, PROFILING_ROOT=root / "profiles", LOCAL_LLM_BASE_URL=base_url,
        LOCAL_EMBEDDING_BASE_URL=embeddings_url, LOCAL_LLM_DEFAULT_MODEL=model, LOCAL_LLM_SEED=SEED,
    ):
        detected = client.get("/api/models").json()
        if model not in [item["id"] for item in detected.get("data", [])]:
            raise RuntimeError(f"The inference service is not serving {model}.")
        complete(model, [{"role": "user", "content": "Responda somente OK."}])
        workload_started = perf_counter()
        for index, task in enumerate(tasks_to_run, 1):
            project = Project.objects.create(name=f"Baseline {index}")
            conversation = project.conversations.create(title=f"Baseline {index} {task.category}")
            flow = Flow.objects.create(project=project, name=task.category, active_version=1)
            graph = demos[task.demo]() if task.demo else fixture_graph(bool(task.route))
            for node in graph["nodes"]:
                if agent_models and node["id"] in agent_models:
                    node["model"] = agent_models[node["id"]]
            FlowVersion.objects.create(flow=flow, version=1, graph=graph)
            if task.memory:
                MemoryEntry.objects.create(project=project, kind="project", content=task.memory)
            enabled_tools = []
            if task.resource:
                path = root / "projects" / str(project.id) / "runbook.txt"
                path.parent.mkdir(parents=True)
                path.write_text(task.resource, encoding="utf-8")
                Resource.objects.create(
                    project=project, name=path.name, relative_path=path.name, size_bytes=path.stat().st_size,
                )
                enabled_tools.append("read_resource")
            started = perf_counter()
            row = {"kind": "workflow", "index": index, "category": task.category,
                   "expected": task.expected, "expected_route": task.route or None, "seed": SEED, "temperature": 0.2}
            try:
                submission = post(
                    f"/api/conversations/{conversation.id}/messages",
                    {"content": task.prompt, "flow_id": flow.id, "enabled_tools": enabled_tools, "profiling_enabled": True},
                    202,
                )
                run = process(submission["run"]["id"])
                if run.status == "awaiting_approval" and task.resource:
                    invocation = run.tool_invocations.get(status="pending")
                    post(f"/api/tool-invocations/{invocation.id}/approve", {}, 200)
                    run = process(run.id)
                profile = json.loads((root / run.profiling_file).read_text(encoding="utf-8"))
                delegation = next((item["toAgentId"] for item in run.events if item["type"] == "delegated"), None)
                output = run.output.strip().strip("`").strip()
                valid = bool(re.search(rf"(?<!\w){re.escape(task.expected)}(?!\w)", output)) if task.demo else output == task.expected
                row.update(
                    status=run.status, output=output, route=delegation, error=run.error,
                    success=run.status == "completed" and valid and (not task.route or delegation == task.route)
                    and (not task.resource or run.tool_invocations.filter(status="completed").exists()),
                    workflow_latency_ms=profile["workflowLatencyMs"],
                    user_visible_first_output_ms=profile["userVisibleFirstOutputMs"],
                    agent_path=[item["agentId"] for item in run.events if item["type"] == "agent_started"],
                    requests=profile["inference"],
                )
            except (RuntimeError, OSError, ValueError) as exc:
                row.update(status="failed", error=str(exc), success=False)
            row["elapsed_ms"] = (perf_counter() - started) * 1000
            rows.append(row)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(f"{index:2d} {task.category:12s} {row['status']:10s} "
                  f"{'pass' if row['success'] else 'fail'} {row['elapsed_ms']:.0f} ms", flush=True)
        elapsed = perf_counter() - workload_started
        routed = [row for row in rows if row["expected_route"]]
        latencies = [row.get("workflow_latency_ms", row["elapsed_ms"]) for row in rows]
        succeeded = sum(row["success"] for row in rows)
        tokens = sum(request["generated_tokens"] for row in rows for request in row.get("requests", []))
        summary = {
            "kind": "workflow_summary", "attempted": len(rows), "successful": succeeded,
            "success_rate": succeeded / len(rows),
            "routed": len(routed), "routing_accuracy": (
                sum(row.get("route") == row["expected_route"] for row in routed) / len(routed) if routed else None
            ),
            "median_latency_ms": median(latencies),
            "p95_latency_ms": quantiles(latencies, n=100, method="inclusive")[94] if len(rows) > 1 else None,
            "elapsed_seconds": elapsed, "correct_tasks_per_hour": succeeded * 3600 / elapsed,
            "generated_tokens": tokens, "aggregate_output_tokens_per_second": tokens / elapsed,
            "workflow_statuses": dict(Counter(row["status"] for row in rows)),
        }
        log.write(json.dumps(summary) + "\n")
        print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-models", type=Path, help="JSON mapping of agent IDs to model IDs")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--base-url", default="http://127.0.0.1:1235/v1")
    parser.add_argument("--embeddings-url", default="", help="Optional loopback embedding service")
    parser.add_argument("--metrics", type=Path, default=ROOT / "data/inference/workflows.jsonl")
    parser.add_argument("--limit", type=int, help="Run only the first N fixtures")
    parser.add_argument("--split", choices=("calibration", "evaluation"), default="evaluation")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    sys.path.insert(0, str(ROOT / "backend"))
    os.environ["DJANGO_SETTINGS_MODULE"] = "config.settings"
    import django
    from django.conf import settings

    settings.DATABASES["default"]["NAME"] = ":memory:"
    django.setup()
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.metrics.parent, prefix="workflow-") as temp:
        run_suite(Path(temp), list(calibration_tasks() if args.split == "calibration" else tasks())[:args.limit], args.metrics, args.base_url, args.embeddings_url, args.model,
                  json.loads(args.agent_models.read_text(encoding="utf-8")) if args.agent_models else None)


if __name__ == "__main__":
    main()
