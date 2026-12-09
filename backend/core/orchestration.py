"""Executor local de grafos multiagente com monitoramento persistido."""
from __future__ import annotations

import re
import threading

from django.conf import settings
from django.db import close_old_connections
from django.utils import timezone

from .models import FlowRun, MemoryEntry, Message


def collaborative_graph():
    """Editable permissions, with no required call count or reviewer stage."""
    return validate_graph({"rootId": "root", "nodes": [
        {"id": "root", "name": "Root", "x": 70, "y": 220,
         "description": "Coordinates the task and synthesizes actual specialist contributions.",
         "systemPrompt": "Understand the user's objective. Use call_agent to request useful specialist contributions when needed. Read returned answers before deciding what to do next; request revisions when necessary. You may also answer directly. Publish a substantive synthesis based on actual results. Choose the sequence yourself."},
        {"id": "analyst", "name": "Analyst", "x": 390, "y": 45,
         "description": "Analyzes requirements, evidence, assumptions and calculations.",
         "systemPrompt": "Investigate your caller's question. Separate facts, assumptions and missing information. Explain your findings concisely. Use authorized specialists when useful, then return your answer to the caller."},
        {"id": "implementer", "name": "Implementer", "x": 390, "y": 380,
         "description": "Develops concrete solutions, procedures, examples and code.",
         "systemPrompt": "Develop a practical solution to the delegated task using the supplied findings. Explain decisions and limits. You may ask authorized specialists for help. Return the solution to your caller; do not claim unperformed execution."},
        {"id": "reviewer", "name": "Reviewer", "x": 750, "y": 220,
         "description": "Checks a supplied answer for mistakes, omissions and unsupported claims.",
         "systemPrompt": "Review the delegated material against its objective. Identify specific errors, verify calculations where possible and propose corrections. Return findings to your caller. You are an optional specialist, not a required final stage."},
    ], "edges": [{"id": f"{a}-{b}", "source": a, "target": b} for a, b in [
        ("root", "analyst"), ("root", "implementer"), ("root", "reviewer"),
        ("implementer", "analyst"), ("implementer", "reviewer"), ("analyst", "reviewer")]]})


FLOW_TEMPLATES = [
    {
        "key": "planner-executor-reviewer",
        "name": "Planejador → Executor → Revisor",
        "description": "Decompõe a tarefa, produz a solução e faz uma revisão final.",
        "graph": {
            "rootId": "planner",
            "nodes": [
                {"id": "planner", "name": "Planejador", "x": 70, "y": 170, "systemPrompt": "Crie um plano objetivo. Delegue ao Executor quando o plano estiver pronto."},
                {"id": "executor", "name": "Executor", "x": 390, "y": 170, "systemPrompt": "Execute a tarefa com precisão. Delegue ao Revisor para validar a entrega."},
                {"id": "reviewer", "name": "Revisor", "x": 710, "y": 170, "systemPrompt": "Revise o resultado, corrija falhas e produza a resposta final."},
            ],
            "edges": [{"id": "e1", "source": "planner", "target": "executor"}, {"id": "e2", "source": "executor", "target": "reviewer"}],
        },
    },
    {
        "key": "context-router",
        "name": "Roteador contextual",
        "description": "Classifica o pedido e direciona para um agente técnico ou de redação antes da revisão.",
        "graph": {
            "rootId": "router",
            "nodes": [
                {"id": "router", "name": "Roteador", "x": 60, "y": 190, "systemPrompt": "Escolha e delegue ao especialista mais adequado ao pedido."},
                {"id": "technical", "name": "Especialista técnico", "x": 370, "y": 70, "systemPrompt": "Resolva tarefas de código, dados e arquitetura de forma verificável e delegue ao Revisor."},
                {"id": "writer", "name": "Especialista em texto", "x": 370, "y": 310, "systemPrompt": "Produza textos claros e adequados ao público, depois delegue ao Revisor."},
                {"id": "reviewer", "name": "Revisor", "x": 710, "y": 190, "systemPrompt": "Valide a entrega e apresente a resposta final sem mencionar o processo interno."},
            ],
            "edges": [
                {"id": "e1", "source": "router", "target": "technical"}, {"id": "e2", "source": "router", "target": "writer"},
                {"id": "e3", "source": "technical", "target": "reviewer"}, {"id": "e4", "source": "writer", "target": "reviewer"},
            ],
        },
    },
]


def validate_graph(graph: dict) -> dict:
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("edges"), list):
        raise ValueError("O grafo precisa conter nodes e edges.")
    nodes, edges = graph["nodes"], graph["edges"]
    if not 1 <= len(nodes) <= 50 or len(edges) > 100:
        raise ValueError("O grafo deve ter entre 1 e 50 nós e no máximo 100 arestas.")
    ids = [str(node.get("id", "")) for node in nodes]
    if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", item) for item in ids) or len(ids) != len(set(ids)):
        raise ValueError("IDs de nós devem ser únicos e usar letras, números, _ ou -.")
    known = set(ids)
    for node in nodes:
        node["name"] = str(node.get("name") or node["id"])[:120]
        node["systemPrompt"] = str(node.get("systemPrompt") or node.get("prompt", ""))[:12_000]
        node["x"] = max(0, min(float(node.get("x", 0)), 4000))
        node["y"] = max(0, min(float(node.get("y", 0)), 4000))
        model = node.get("model", "")
        if model is None:
            model = ""
        if not isinstance(model, str) or len(model) > 240:
            raise ValueError("O modelo do agente deve ser um identificador de até 240 caracteres.")
        node["model"] = model.strip()
        role = node.get("precisionRole", "") or ""
        if not isinstance(role, str) or (role and not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", role)):
            raise ValueError("O papel do agente deve usar até 80 letras, números, _ ou -.")
        if role:
            node["precisionRole"] = role
        node["description"] = str(node.get("description") or "")
        backend = node.get("backend") or ""
        if not isinstance(backend, str) or (backend and not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", backend)):
            raise ValueError("Agent backend must be a valid local backend identifier.")
        if backend:
            node["backend"] = backend
        if "tools" in node and (not isinstance(node["tools"], list) or any(not isinstance(t, str) for t in node["tools"])):
            raise ValueError("Agent tools must be a list of registered function names.")
        temperature = node.get("temperature", 0.2)
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
            raise ValueError("Agent temperature must be between 0 and 2.")
        node["temperature"] = temperature
        maximum = node.get("maxTokens")
        if maximum is not None and (type(maximum) is not int or maximum <= 0):
            raise ValueError("Agent maxTokens must be a positive integer.")
    for edge in edges:
        if edge.get("source") not in known or edge.get("target") not in known or edge.get("source") == edge.get("target"):
            raise ValueError("Aresta inválida.")
    root_id = str(graph.get("rootId", ""))
    if root_id not in known:
        raise ValueError("Defina exatamente um agente root válido.")
    outgoing = {node_id: [] for node_id in known}
    for edge in edges:
        outgoing[edge["source"]].append(edge["target"])
    visiting, visited = set(), set()
    def visit(node_id):
        if node_id in visiting:
            raise ValueError("O flow contém um ciclo. Remova a delegação circular.")
        if node_id in visited:
            return
        visiting.add(node_id)
        for target in outgoing[node_id]:
            visit(target)
        visiting.remove(node_id)
        visited.add(node_id)
    for node_id in known:
        visit(node_id)
    clean_edges = [{"id": str(edge.get("id") or f"{edge['source']}-{edge['target']}")[:100], "source": edge["source"], "target": edge["target"]} for edge in edges]
    return {"rootId": root_id, "nodes": nodes, "edges": clean_edges}


def execute_flow(run_id: int) -> None:
    from .agent_loop import AgentCancelled, AwaitingApproval, execute_agents
    close_old_connections()
    # FlowRun requests are started on threads. Claim once so duplicate approval
    # requests cannot execute the same saved continuation concurrently.
    if not FlowRun.objects.filter(pk=run_id, status="queued").update(status="running"):
        return
    run = FlowRun.objects.select_related("flow_version__flow__project", "conversation").get(pk=run_id)
    run.started_at = run.started_at or timezone.now()
    run.save(update_fields=["started_at"])
    try:
        history = [{"role": m.role, "content": m.content} for m in run.conversation.messages.exclude(role="tool").filter(
            created_at__lt=run.created_at).order_by("created_at")] if run.conversation_id else []
        result = execute_agents(run, run.flow_version.graph, settings.LOCAL_LLM_DEFAULT_MODEL, run.task, history)
        run.status = "completed" if result.status == "completed" else "failed"
        run.output, run.error = result.answer, result.error or (result.status if run.status != "completed" else "")
        if run.conversation_id and result.answer:
            Message.objects.create(conversation=run.conversation, role="assistant", content=result.answer,
                metadata={"flowRunId": run.id, "invocationId": result.invocation_id, "traceStatus": result.status})
        if result.status == "completed":
            MemoryEntry.objects.create(project=run.flow_version.flow.project, conversation=run.conversation, kind="episodic",
                content=f"Task: {run.task}\nResult: {result.answer}", source_type="flow_run", source_id=str(run.id),
                metadata={"invocation_id": result.invocation_id})
    except AwaitingApproval:
        run.status = "awaiting_approval"
    except AgentCancelled:
        run.status = "cancelled"
    except Exception as exc:
        run.status, run.error = "failed", str(exc)
    finally:
        if run.status != "awaiting_approval":
            run.current_node, run.completed_at = "", timezone.now()
        run.save(update_fields=["status", "output", "error", "current_node", "completed_at"])
        close_old_connections()


def start_flow_run(run_id: int) -> None:
    threading.Thread(target=execute_flow, args=(run_id,), name=f"flow-run-{run_id}", daemon=True).start()
