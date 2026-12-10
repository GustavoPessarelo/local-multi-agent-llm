import type { RunEvent, ToolCall } from './api.service';

export type ExecutionEntry = {key: string; child?: Invocation; event?: RunEvent; call?: ToolCall};
export type Invocation = {
  id: string; parentId: string | null; agentId: string; name: string; task: string;
  status: string; model: string; backend: string; precision: string; durationMs?: number;
  entries: ExecutionEntry[];
};

export function buildExecutionTree(events: RunEvent[]): Invocation[] {
  const nodes = new Map<string, Invocation>();
  const roots: Invocation[] = [];
  const sorted = [...new Map(events.map(e => [e.id, e])).values()].sort((a, b) => a.id - b.id);
  for (const event of sorted) {
    if (typeof event.invocationId !== 'string') continue; // Older traces use the legacy timeline.
    const id = event.invocationId;
    let node = nodes.get(id);
    if (!node) {
      node = {id, parentId: event.parentInvocationId ?? null, agentId: event.agentId ?? '',
        name: event.agentName ?? event.agentId ?? 'Agent', task: '', status: 'running',
        model: '', backend: '', precision: '', entries: []};
      nodes.set(id, node);
    }
    if (event.type === 'agent_started') {
      node.task = event.objective ?? event.task ?? '';
      node.model = event.model ?? '';
      node.backend = event.backend ?? '';
      node.precision = event.precision ?? '';
    }
    if (event.type === 'inference_metrics') {
      node.precision = event.metrics?.model?.precision ?? node.precision;
      node.model = event.metrics?.precision_selection?.selected_variant ?? node.model;
      node.entries.push({key: String(event.id), event});
      continue;
    }
    if (event.type === 'assistant_response' && typeof event.message === 'object') {
      for (const call of event.message.tool_calls ?? []) node.entries.push({key: `${event.id}:${call.id}`, call, event});
      continue;
    }
    if (event.type === 'agent_completed') {
      node.status = event.status ?? 'completed';
      node.durationMs = event.durationMs;
    } else if (event.type === 'agent_cancelled') node.status = 'cancelled';
    else if (event.type === 'tool_approval_required') node.status = 'awaiting_approval';
    else if (event.type === 'agent_resumed' || event.type === 'tool_result') node.status = 'running';
    if (['tool_result', 'tool_approval_required', 'agent_resumed', 'agent_completed', 'agent_cancelled',
         'inference_protocol_error', 'context_compacted', 'backend_status', 'tool_recovery', 'tool_validation_error', 'delegation_blocked'].includes(event.type)) {
      node.entries.push({key: String(event.id), event});
    }
  }
  // Insert children at their start sequence, not at the end of a parent's log.
  // Invocation IDs keep repeat calls to the same agent distinct.
  for (const node of nodes.values()) {
    const start = sorted.find(e => e.invocationId === node.id && e.type === 'agent_started');
    const parent = node.parentId ? nodes.get(node.parentId) : undefined;
    if (parent) parent.entries.push({key: `child:${node.id}`, child: node,
      event: start ?? sorted.find(e => e.invocationId === node.id)});
    else roots.push(node);
  }
  for (const node of nodes.values()) node.entries.sort((a, b) => (a.event?.id ?? 0) - (b.event?.id ?? 0));
  return roots;
}

export function mergeEvents(existing: RunEvent[], incoming: RunEvent[]): RunEvent[] {
  return [...new Map([...existing, ...incoming].map(e => [e.id, e])).values()].sort((a, b) => a.id - b.id);
}
