"""Persistent chat worker; recursive execution lives in agent_loop."""
from django.db import close_old_connections, connection
from django.utils import timezone

from .agent_loop import AgentCancelled, AwaitingApproval, execute_agents
from .models import AuditEvent, ChatRun, MemoryEntry, Message
from .profiling import write_profile
import json

TERMINAL = {"completed", "cancelled", "failed"}


def trace_agents(events):
    agents = {}
    for event in events:
        if event.get("type") == "agent_started":
            agents.setdefault(event["agentId"], {"id": event["agentId"], "name": event.get("agentName", event["agentId"])})
    return list(agents.values())


def append_event(run, event_type, **payload):
    run.refresh_from_db(fields=["events"])
    events = list(run.events or [])
    event = {"id": events[-1]["id"] + 1 if events else 1, "runId": run.id,
             "type": event_type, "at": timezone.now().isoformat(), **payload}
    events.append(event)
    run.events = events
    run.save(update_fields=["events"])
    return event


def cancellation_requested(run):
    return ChatRun.objects.filter(pk=run.pk, cancel_requested=True).exists()


def _finalize(run, status, output="", error=""):
    run.status, run.output, run.error, run.current_agent = status, output, error, ""
    run.completed_at = timezone.now()
    run.save(update_fields=["status", "output", "error", "current_agent", "completed_at"])
    try:
        run.profiling_file = write_profile(run)
        if run.profiling_file:
            run.save(update_fields=["profiling_file"])
    except Exception as exc:
        append_event(run, "profiling_failed", error=str(exc))


def _cancel(run):
    run.refresh_from_db(fields=["agent_state"])
    for frame in run.agent_state.get("frames", {}).values():
        if not frame.get("result"):
            frame["status"] = "cancelled"
    run.save(update_fields=["agent_state"])
    append_event(run, "cancelled", message="Execution cancelled by user.")
    _finalize(run, "cancelled", run.output)


def execute_chat_run(run_id):
    close_old_connections()
    run = ChatRun.objects.select_related("conversation__project", "flow_version__flow", "user_message").get(pk=run_id)
    if run.status in TERMINAL:
        return
    if run.cancel_requested:
        _cancel(run)
        return
    run.status, run.error = "running", ""
    run.started_at = run.started_at or timezone.now()
    run.save(update_fields=["status", "error", "started_at"])
    append_event(run, "run_started", model=run.model)
    try:
        objective = run.user_message.content if run.user_message_id else ""
        if not run.flow_version_id:
            raise ValueError("This chat has no saved playbook version. Select a playbook and submit a new message.")
        graph = run.flow_version.graph
        if not graph.get("nodes") or graph.get("rootId") not in {node["id"] for node in graph["nodes"]}:
            raise ValueError("The saved playbook has no valid root agent.")
        if any(not node.get("model", "").strip() for node in graph["nodes"]):
            raise ValueError("The saved playbook must configure a model for every agent.")
        append_event(run, "playbook_selected", flowId=run.flow_version.flow_id,
            flowName=run.user_message.metadata.get("flowName", run.flow_version.flow.name) if run.user_message_id else run.flow_version.flow.name,
            flowVersion=run.flow_version.version, rootId=graph["rootId"],
            nodeCount=len(graph["nodes"]), edgeCount=len(graph["edges"]))
        history = [{"role": m.role, "content": m.content} for m in
                   run.conversation.messages.exclude(role="tool").filter(pk__lt=run.user_message_id).order_by("created_at")] if run.user_message_id else []
        result = execute_agents(run, graph, run.model, objective, history)
        if cancellation_requested(run):
            raise AgentCancelled()
        status = "completed" if result.status == "completed" else "failed"
        if result.answer:
            if not run.first_token_at:
                run.first_token_at = timezone.now()
                run.save(update_fields=["first_token_at"])
            append_event(run, "delta", content=result.answer, invocationId=result.invocation_id)
            run.refresh_from_db(fields=["events"])
            message, _ = Message.objects.get_or_create(conversation=run.conversation, role="assistant", metadata__chatRunId=run.id,
                defaults={"content": result.answer, "metadata": {"chatRunId": run.id, "flowId": run.flow_version.flow_id if run.flow_version_id else None,
                          "flowName": run.flow_version.flow.name if run.flow_version_id else None,
                          "invocationId": result.invocation_id, "traceAgents": trace_agents(run.events), "traceStatus": result.status}})
            append_event(run, status, messageId=message.id, invocationId=result.invocation_id)
        _finalize(run, status, result.answer, result.error or (result.status if status != "completed" else ""))
        if result.status == "completed":
            MemoryEntry.objects.create(project=run.conversation.project, conversation=run.conversation, kind="episodic",
                content=f"Task: {objective}\nResult: {result.answer}", source_type="chat_run", source_id=str(run.id),
                metadata={"invocation_id": result.invocation_id})
        AuditEvent.objects.create(project=run.conversation.project, event_type="chat_run_" + status, payload={"run_id": run.id})
    except AwaitingApproval:
        run.status = "awaiting_approval"
        run.save(update_fields=["status"])
    except AgentCancelled:
        _cancel(run)
    except Exception as exc:
        append_event(run, "failed", error=str(exc))
        _finalize(run, "failed", run.output, str(exc))
    finally:
        close_old_connections()


def reachable_successors(graph, current_id, default_model, depth_limit=4):
    """Bounded scheduling metadata; hints never select application routes."""
    nodes = {str(node["id"]): node for node in graph.get("nodes", [])}
    children = {}
    for edge in graph.get("edges", []):
        source, target = str(edge.get("source")), str(edge.get("target"))
        if source in nodes and target in nodes:
            children.setdefault(source, []).append(target)
    result, queue, expanded = [], [(current_id, 0)], set()
    while queue and len(result) < 128:
        parent, depth = queue.pop(0)
        if parent in expanded or depth >= depth_limit:
            continue
        expanded.add(parent)
        for target in dict.fromkeys(children.get(parent, [])):
            hint = {"agent_id": target, "model": nodes[target].get("model") or default_model,
                    "parent_agent_id": parent, "depth": depth + 1}
            if nodes[target].get("precisionRole"):
                hint["role"] = nodes[target]["precisionRole"]
            result.append(hint)
            if len(json.dumps(result, separators=(",", ":"))) > 7000 or len(result) > 128:
                result.pop()
                return result
            queue.append((target, depth + 1))
    return result



def claim_next_run() -> int | None:
    # One write avoids SQLite's read-transaction -> write-lock upgrade race.
    table = connection.ops.quote_name(ChatRun._meta.db_table)
    with connection.cursor() as cursor:
        cursor.execute(f"UPDATE {table} SET status = %s WHERE id = "
            f"(SELECT id FROM {table} WHERE status = %s ORDER BY created_at, id LIMIT 1) "
            "AND status = %s RETURNING id", ["running", "queued", "queued"])
        row = cursor.fetchone()
    return row[0] if row else None


def request_cancel(run: ChatRun) -> None:
    if run.status in TERMINAL:
        return
    previous_status = run.status
    run.cancel_requested = True
    run.status = "cancelling"
    run.save(update_fields=["cancel_requested", "status"])
    run.tool_invocations.filter(status="pending").update(status="cancelled", completed_at=timezone.now())
    append_event(run, "cancelling", message="Cancelamento solicitado.")
    if run.started_at is None or previous_status == "awaiting_approval":
        _cancel(run)
