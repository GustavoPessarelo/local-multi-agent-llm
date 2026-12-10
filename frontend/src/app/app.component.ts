import { CommonModule } from '@angular/common';
import { ChangeDetectorRef, Component, HostListener, NgZone, OnDestroy, OnInit } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { ExecutionTreeComponent } from './execution-tree.component';
import { MarkdownPipe } from './markdown.pipe';
import { mergeEvents } from './execution-tree';
import {
  ApiService, ChatMessage, ChatRun, Conversation, Flow, FlowEdge, FlowGraph, FlowNode,
  FlowTemplate, MemoryEntry, ModelInfo, Project, Resource, RunEvent, SearchResult, Tool,
} from './api.service';

type Page = 'chat' | 'flows' | 'config';
type ConfigTab = 'memory' | 'tools' | 'resources';
type Approval = { id: number; tool: string; arguments: Record<string, unknown>; created: boolean; chatRunId?: number };
type DeleteTarget = { type: 'conversation' | 'project'; id: number; name: string };
type TraceFilter = 'all' | 'agents' | 'tools' | 'errors';
type NodePosition = {id: string; x: number; y: number};

@Component({
  selector: 'lap-root', standalone: true, imports: [CommonModule, FormsModule, ExecutionTreeComponent, MarkdownPipe],
  templateUrl: './app.component.html', styleUrl: './app.component.css',
})
export class AppComponent implements OnInit, OnDestroy {
  authenticated = false;
  authChecked = false;
  username = '';
  loginUser = '';
  loginPassword = '';
  loginBusy = false;
  page: Page = 'chat';
  sidebarOpen = false;
  configTab: ConfigTab = 'memory';
  projects: Project[] = [];
  conversations: Conversation[] = [];
  resources: Resource[] = [];
  tools: Tool[] = [];
  models: string[] = [];
  modelInfo: ModelInfo[] = [];
  activeBackend = '';
  residencyCounters: Record<string, number> = {};
  residencyMemory: {host_weight_bytes: number; allocated_bytes: number; reserved_bytes: number} | null = null;
  messages: ChatMessage[] = [];
  flows: Flow[] = [];
  flowTemplates: FlowTemplate[] = [];
  flowVersions: Array<{id: number; version: number; graph: FlowGraph; createdAt: string}> = [];
  memories: MemoryEntry[] = [];
  searchResults: SearchResult[] = [];
  project: Project | null = null;
  conversation: Conversation | null = null;
  selectedFlow: Flow | null = null;
  selectedChatFlowId: number | null = null;
  chatFlow: Flow | null = null;
  chatFlowLoading = false;
  private chatFlowLoadToken = 0;
  graph: FlowGraph = {rootId: '', nodes: [], edges: []};
  selectedNode: FlowNode | null = null;
  selectedEdgeId: string | null = null;
  draggingNodeId: string | null = null;
  flowLoading = false;
  layoutStatus = '';
  layoutError = false;
  connectingFromId = '';
  currentRun: ChatRun | null = null;
  runEvents: RunEvent[] = [];
  traceRun: ChatRun | null = null;
  traceOpen = false;
  traceLoading = false;
  traceFilter: TraceFilter = 'all';
  traceQuery = '';
  selectedTraceEventId: number | null = null;
  model = 'google/gemma-3-4b';
  input = '';
  newProjectName = '';
  editingConversationTitle = '';
  error = '';
  notice = '';
  generationStatus = '';
  profilingEnabled = false;
  busy = false;
  creatingConversation = false;
  savingFlow = false;
  approval: Approval | null = null;
  deleteTarget: DeleteTarget | null = null;
  selectedTool = '';
  enabledTools: string[] = [];
  toolResourceId: number | null = null;
  toolQuery = 'SELECT * FROM source LIMIT 20';
  calculatorExpression = '17 * 23';
  pythonCode = 'print("hello")\nresult = 17 * 23';
  memoryKind: MemoryEntry['kind'] = 'project';
  memoryContent = '';
  memoryQuery = '';
  memoryBusy = false;
  private projectLoadToken = 0;
  private streamController?: AbortController;
  private traceLoadToken = 0;
  private flowLoadToken = 0;
  private stopDrag?: (cancelled: boolean) => void;
  private draggedClickId: string | null = null;
  private layoutTimer?: ReturnType<typeof setTimeout>;
  private pendingPositions = new Map<number, Map<string, NodePosition>>();
  private localPositions = new Map<number, Map<string, NodePosition>>();
  private persistenceTask: Promise<void> = Promise.resolve();
  private destroyed = false;

  constructor(private readonly api: ApiService, private readonly changeDetector: ChangeDetectorRef, private readonly zone: NgZone) {}

  async ngOnInit() {
    try {
      const session = await this.api.session();
      this.authenticated = session.authenticated;
      this.username = session.username;
      if (this.authenticated) await this.initializeData();
    } catch (error) { this.fail(error); }
    finally { this.authChecked = true; this.render(); }
  }

  ngOnDestroy() {
    this.destroyed = true;
    this.stopDrag?.(true);
    this.streamController?.abort();
    void this.flushPositions();
  }

  refresh() { this.render(); }
  toggleSidebar() { this.sidebarOpen = !this.sidebarOpen; this.render(); }
  navigate(page: Page) { this.stopDrag?.(true); this.page = page; this.sidebarOpen = false; this.render(); }
  setConfigTab(tab: ConfigTab) { this.configTab = tab; this.render(); }

  async login() {
    if (!this.loginUser.trim() || !this.loginPassword || this.loginBusy) return;
    this.loginBusy = true;
    this.error = '';
    try {
      const session = await this.api.login(this.loginUser.trim(), this.loginPassword);
      this.authenticated = true;
      this.username = session.username;
      this.loginPassword = '';
      await this.initializeData();
    } catch (error) { this.fail(error); }
    finally { this.loginBusy = false; this.render(); }
  }

  async logout() {
    if (this.busy) await this.stopGeneration();
    await this.api.logout();
    this.authenticated = false;
    this.username = '';
    this.projects = [];
    this.render();
  }

  private async initializeData() {
    const [projects, tools, templates] = await Promise.all([this.api.projects(), this.api.tools(), this.api.flowTemplates()]);
    this.projects = projects.projects;
    this.tools = tools.tools;
    this.flowTemplates = templates.templates;
    this.selectedTool = this.tools[0]?.name ?? '';
    try {
      const catalog = await this.api.models();
      this.modelInfo = catalog.data;
      this.activeBackend = catalog.active_backend ?? catalog.data[0]?.backend ?? 'local';
      this.residencyCounters = catalog.runtime?.counters ?? {};
      this.residencyMemory = catalog.runtime?.memory ?? null;
      this.models = this.modelInfo.map(item => item.id).filter(id => !id.toLowerCase().includes('embed'));
      const preferred = localStorage.getItem('local-agent-model');
      if (preferred && this.models.includes(preferred)) this.model = preferred;
      if (!this.models.includes(this.model) && this.models[0]) this.model = this.models[0];
    } catch { this.models = [this.model]; }
    const preferredProject = Number(localStorage.getItem(`local-agent-project:${this.username}`));
    if (this.projects.length) await this.selectProject(this.projects.find(p => p.id === preferredProject) ?? this.projects[0]);
    else await this.createProject('Meu primeiro projeto');
  }

  async createProject(name = this.newProjectName) {
    if (!name.trim()) return;
    try {
      const response = await this.api.createProject(name.trim());
      this.projects = [response.project, ...this.projects];
      this.newProjectName = '';
      await this.selectProject(response.project);
    } catch (error) { this.fail(error); }
    finally { this.render(); }
  }

  async selectProject(project: Project) {
    if (this.busy) return;
    const token = ++this.projectLoadToken;
    this.sidebarOpen = false;
    this.project = project;
    localStorage.setItem(`local-agent-project:${this.username}`, String(project.id));
    this.conversation = null;
    this.messages = [];
    this.selectedFlow = null;
    this.selectedChatFlowId = null;
    this.chatFlow = null;
    this.chatFlowLoading = false;
    ++this.chatFlowLoadToken;
    try {
      const [conversations, resources, flows, memories] = await Promise.all([
        this.api.conversations(project.id), this.api.resources(project.id), this.api.flows(project.id), this.api.memories(project.id),
      ]);
      if (token !== this.projectLoadToken) return;
      this.conversations = conversations.conversations;
      this.resources = resources.resources;
      this.flows = flows.flows;
      this.memories = memories.memories;
      const preferredFlow = Number(localStorage.getItem(this.chatFlowStorageKey()));
      if (this.flows.some(flow => flow.id === preferredFlow)) await this.selectChatFlow(preferredFlow);
      if (token !== this.projectLoadToken) return;
      if (this.conversations[0]) await this.selectConversation(this.conversations[0]); else await this.newConversation();
      const editorFlow = this.flows.find(flow => flow.id === this.selectedChatFlowId) ?? this.flows[0];
      if (editorFlow) await this.selectFlow(editorFlow, false);
    } catch (error) { this.fail(error); }
    finally { this.render(); }
  }

  async newConversation() {
    if (!this.project || this.creatingConversation || this.busy) return;
    this.creatingConversation = true;
    try {
      const response = await this.api.createConversation(this.project.id);
      this.conversations = [response.conversation, ...this.conversations.filter(item => item.id !== response.conversation.id)];
      this.page = 'chat';
      await this.selectConversation(response.conversation);
    } catch (error) { this.fail(error); }
    finally { this.creatingConversation = false; this.render(); }
  }

  async selectConversation(conversation: Conversation) {
    if (this.busy) return;
    this.sidebarOpen = false;
    this.closeTrace();
    this.conversation = conversation;
    this.editingConversationTitle = conversation.title;
    try {
      const response = await this.api.messages(conversation.id);
      this.messages = response.messages;
      this.runEvents = [];
      this.currentRun = response.latestRun ? (await this.api.chatRun(response.latestRun.id)).run : null;
      if (this.currentRun) {
        this.runEvents = this.currentRun.events;
        if (this.isActive(this.currentRun)) {
          this.busy = true;
          this.messages.push({role: 'assistant', content: this.currentRun.output || '', metadata: {chatRunId: this.currentRun.id}});
          void this.followRun(this.currentRun.id, this.currentRun.lastEventId);
        }
      }
    }
    catch (error) { this.fail(error); }
    finally { this.render(); }
  }

  async renameConversation() {
    const title = this.editingConversationTitle.trim();
    if (!this.conversation || !title || title === this.conversation.title) return;
    try {
      const result = await this.api.renameConversation(this.conversation.id, title);
      this.conversation = result.conversation;
      this.conversations = this.conversations.map(item => item.id === result.conversation.id ? result.conversation : item);
      this.notice = 'Conversa renomeada.';
    } catch (error) { this.fail(error); }
    finally { this.render(); }
  }

  confirmDeleteConversation(item: Conversation, event?: Event) { event?.stopPropagation(); this.deleteTarget = {type: 'conversation', id: item.id, name: item.title}; this.render(); }
  confirmDeleteProject(item: Project, event?: Event) { event?.stopPropagation(); this.deleteTarget = {type: 'project', id: item.id, name: item.name}; this.render(); }
  cancelDelete() { this.deleteTarget = null; this.render(); }

  async executeDelete() {
    const target = this.deleteTarget;
    if (!target) return;
    this.deleteTarget = null;
    this.render();
    try {
      if (target.type === 'conversation') {
        await this.api.deleteConversation(target.id);
        this.conversations = this.conversations.filter(item => item.id !== target.id);
        if (this.conversation?.id === target.id) {
          this.conversation = null; this.messages = [];
          if (this.conversations[0]) await this.selectConversation(this.conversations[0]); else await this.newConversation();
        }
        this.notice = 'Conversa excluída.';
      } else {
        await this.api.deleteProject(target.id);
        this.projects = this.projects.filter(item => item.id !== target.id);
        if (this.project?.id === target.id) {
          this.project = null; this.conversation = null; this.messages = []; this.conversations = []; this.flows = [];
          if (this.projects[0]) await this.selectProject(this.projects[0]);
        }
        this.notice = 'Projeto excluído.';
      }
    } catch (error) { this.fail(error); }
    finally { this.render(); }
  }

  titleKeydown(event: KeyboardEvent) { if (event.key === 'Enter') { event.preventDefault(); void this.renameConversation(); } }
  onComposerKeydown(event: KeyboardEvent) { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); void this.send(); } }

  private chatFlowStorageKey() { return `local-agent-chat-flow:${this.username}:${this.project?.id}`; }

  get chatFlowIssue() {
    if (this.chatFlowLoading) return 'Carregando playbook salvo…';
    const graph = this.chatFlow?.graph;
    if (!this.chatFlow || !graph || !this.chatFlow.activeVersion || !graph.nodes.some(n => n.id === graph.rootId))
      return 'Selecione um playbook salvo antes de enviar.';
    if (graph.nodes.some(n => !n.model?.trim())) return 'Configure o modelo de cada agente e salve uma versão do playbook.';
    for (const node of graph.nodes) {
      const info = this.modelInfo.find(m => m.id === node.model || m.aliases?.includes(node.model!));
      if (info?.supported === false) return info.unsupported_reason ?? 'Modelo indisponível no backend global.';
      if (node.model?.startsWith('vllm/') || node.model?.startsWith('trtllm/')) {
        if (info && info.precision !== 'bfloat16') return 'A seleção nativa BF16 salva não pode ser convertida silenciosamente. Selecione um modelo explícito.';
      }
    }
    return '';
  }

  async selectChatFlow(id: number | null) {
    const token = ++this.chatFlowLoadToken;
    this.selectedChatFlowId = id === null ? null : Number(id);
    this.chatFlow = null;
    this.chatFlowLoading = false;
    if (id === null) { localStorage.removeItem(this.chatFlowStorageKey()); this.render(); return; }
    this.chatFlowLoading = true;
    this.render();
    try {
      if (!this.flows.some(flow => flow.id === Number(id))) throw new Error('Playbook indisponível neste projeto. Selecione outro.');
      const {flow} = await this.api.flow(Number(id));
      if (token !== this.chatFlowLoadToken) return;
      this.chatFlow = {...flow, graph: flow.graph ? this.copyGraph(flow.graph) : undefined};
      localStorage.setItem(this.chatFlowStorageKey(), String(flow.id));
    } catch (error) { if (token === this.chatFlowLoadToken) { this.selectedChatFlowId = null; this.fail(error); } }
    finally { if (token === this.chatFlowLoadToken) { this.chatFlowLoading = false; this.render(); } }
  }

  async send() {
    if (!this.input.trim() || !this.conversation || this.busy) return;
    if (this.chatFlowIssue) { this.error = this.chatFlowIssue; this.render(); return; }
    const flow = this.chatFlow!;
    const content = this.input.trim();
    const conversationId = this.conversation.id;
    this.input = '';
    this.messages = [...this.messages, {role: 'user', content}, {role: 'assistant', content: ''}];
    this.runEvents = [];
    this.busy = true;
    this.generationStatus = 'Aguardando worker local…';
    this.error = '';
    this.render();
    try {
      const response = await this.api.startChat(conversationId, {
        content, enabled_tools: this.enabledTools,
        flow_id: flow.id, flow_version: flow.activeVersion, profiling_enabled: this.profilingEnabled,
      });
      this.currentRun = response.run;
      const placeholder = this.messages[this.messages.length - 1];
      if (placeholder?.role === 'assistant') placeholder.metadata = {chatRunId: response.run.id};
      await this.refreshConversations(conversationId);
      await this.followRun(response.run.id, 0);
    } catch (error) { this.fail(error); this.finishBusy(); }
  }

  async stopGeneration() {
    if (!this.currentRun || !this.busy) return;
    this.generationStatus = 'Cancelando execução…';
    this.render();
    try {
      const response = await this.api.cancelChat(this.currentRun.id);
      this.streamController?.abort();
      this.mergeRun(response.run);
      this.notice = 'Cancelamento solicitado.';
      if (this.isActive(response.run)) await this.followRun(response.run.id, response.run.lastEventId);
      else { await this.reloadConversation(); this.finishBusy(); }
    } catch (error) { this.fail(error); this.render(); }
  }

  isActive(run: ChatRun) { return !['completed', 'failed', 'cancelled'].includes(run.status); }
  hasInvocations(events: RunEvent[]) { return events.some(e => e.type === 'agent_started' && typeof e.invocationId === 'string'); }

  private mergeRun(state: ChatRun) {
    const previous = this.currentRun?.id === state.id ? this.currentRun.events : [];
    this.currentRun = {...state, events: mergeEvents(previous, state.events)};
    this.runEvents = this.currentRun.events;
    if (this.traceRun?.id === state.id) this.traceRun = this.currentRun;
  }

  private async followRun(runId: number, after: number) {
    this.streamController?.abort();
    const controller = new AbortController();
    this.streamController = controller;
    let cursor = after;
    while (!controller.signal.aborted) {
      try {
        const response = await fetch(`/api/chat-runs/${runId}/events?after=${cursor}`, {signal: controller.signal});
        if (!response.ok || !response.body) throw new Error(await this.responseError(response));
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        try {
          while (!controller.signal.aborted) {
            const next = await reader.read();
            if (next.done) break;
            buffer += decoder.decode(next.value, {stream: true});
            const packets = buffer.split('\n\n');
            buffer = packets.pop() ?? '';
            for (const packet of packets) this.consumePacket(packet);
            cursor = this.currentRun?.lastEventId ?? cursor;
          }
        } finally { reader.releaseLock(); }
        if (controller.signal.aborted) return;
        const latest = (await this.api.chatRun(runId)).run;
        this.mergeRun(latest);
        cursor = latest.lastEventId;
        if (latest.status === 'awaiting_approval' && latest.pendingApproval) {
          this.approval = {...latest.pendingApproval, created: true, chatRunId: latest.id};
          this.generationStatus = 'Aguardando aprovação de tool.';
          this.render();
          return;
        }
        if (!this.isActive(latest)) {
          if (latest.status === 'failed') this.error = latest.error;
          if (latest.profilingFile) this.notice = `Profiling salvo em ${latest.profilingFile}`;
          await this.reloadConversation();
          this.finishBusy();
          return;
        }
        // SSE windows expire deliberately; continue the same persisted run.
      } catch (error) {
        if (controller.signal.aborted || (error as Error)?.name === 'AbortError') return;
        this.generationStatus = 'Ligação interrompida. Reconectando à execução…';
        this.render();
        await new Promise(resolve => setTimeout(resolve, 1000));
      }
    }
  }

  private consumePacket(packet: string) {
    if (!packet || packet.startsWith(':')) return;
    const type = packet.match(/^event: (.+)$/m)?.[1];
    const raw = packet.match(/^data: (.+)$/m)?.[1];
    if (!type || !raw) return;
    const payload = JSON.parse(raw) as RunEvent | ChatRun;
    if (type === 'run_state') {
      const state = payload as ChatRun;
      this.mergeRun(state);
      this.render();
      return;
    }
    const event = payload as RunEvent;
    if (typeof event.id === 'number') {
      if (this.runEvents.some(item => item.id === event.id)) return;
      this.runEvents = mergeEvents(this.runEvents, [event]);
      if (this.currentRun) {
        this.currentRun.lastEventId = Math.max(this.currentRun.lastEventId, event.id);
        this.currentRun.events = [...this.currentRun.events.filter(item => item.id !== event.id), event];
      }
      const openTrace = this.traceRun;
      if (openTrace && this.currentRun && openTrace.id === this.currentRun.id) {
        openTrace.events = [...openTrace.events.filter(item => item.id !== event.id), event];
      }
    }
    if (type === 'run_started') { this.generationStatus = 'Execução iniciada no modelo local.'; if (this.currentRun) this.currentRun.status = 'running'; }
    if (type === 'agent_started') this.generationStatus = (typeof event.message === 'string' ? event.message : `${event.agentName} trabalhando…`);
    if (type === 'backend_status' && typeof event.message === 'string') this.generationStatus = event.message;
    if (type === 'delegated') this.generationStatus = (typeof event.message === 'string' ? event.message : `${event.fromAgentId} → ${event.toAgentId}`);
    if (type === 'delta') {
      this.generationStatus = '';
      const last = this.messages[this.messages.length - 1];
      if (last?.role === 'assistant') last.content += event.content ?? '';
    }
    if (type === 'cancelling') this.generationStatus = 'Cancelando execução…';
    if (type === 'failed') this.error = event.error ?? 'Falha na execução local.';
    this.render();
  }

  private finishBusy() {
    this.busy = false;
    this.generationStatus = '';
    this.streamController = undefined;
    if (!this.messages[this.messages.length - 1]?.content && this.messages[this.messages.length - 1]?.role === 'assistant') this.messages = this.messages.slice(0, -1);
    this.render();
    void this.refreshCatalog();
  }

  async refreshCatalog() {
    try {
      const catalog = await this.api.models();
      this.modelInfo = catalog.data;
      this.activeBackend = catalog.active_backend ?? this.activeBackend;
      this.residencyCounters = catalog.runtime?.counters ?? {};
      this.residencyMemory = catalog.runtime?.memory ?? null;
    } catch (error) { this.fail(error); }
    this.render();
  }

  messageRunId(message: ChatMessage): number | null {
    const value = Number(message.metadata?.['chatRunId']);
    return Number.isFinite(value) && value > 0 ? value : null;
  }

  messageTraceLabel(message: ChatMessage): string {
    const agents = message.metadata?.['traceAgents'];
    if (!Array.isArray(agents) || !agents.length) return 'Ver execução';
    return agents.map(item => String((item as {name?: string}).name ?? '')).filter(Boolean).join(' → ');
  }

  async openMessageTrace(message: ChatMessage) {
    const runId = this.messageRunId(message);
    if (runId) await this.openTrace(runId);
  }

  async openCurrentTrace(event?: RunEvent) {
    if (!this.currentRun) return;
    await this.openTrace(this.currentRun.id, event?.id);
  }

  async openTrace(runId: number, eventId: number | null = null) {
    const token = ++this.traceLoadToken;
    this.traceOpen = true;
    this.traceRun = this.currentRun?.id === runId ? this.currentRun : null;
    this.traceLoading = !this.traceRun;
    this.selectedTraceEventId = eventId;
    this.traceFilter = 'all';
    this.traceQuery = '';
    this.render();
    try {
      const result = await this.api.chatRun(runId);
      if (token === this.traceLoadToken) this.traceRun = result.run;
    } catch (error) { if (token === this.traceLoadToken) this.fail(error); }
    finally { if (token === this.traceLoadToken) { this.traceLoading = false; this.render(); } }
  }

  closeTrace() {
    ++this.traceLoadToken;
    this.traceOpen = false;
    this.traceLoading = false;
    this.traceRun = null;
    this.selectedTraceEventId = null;
    this.render();
  }

  setTraceFilter(filter: TraceFilter) { this.traceFilter = filter; this.render(); }

  visibleTraceEvents(): RunEvent[] {
    const query = this.traceQuery.trim().toLowerCase();
    return (this.traceRun?.events ?? []).filter(event => {
      if (event.type === 'delta') return false;
      const isAgent = event.type.startsWith('agent_') || event.type === 'delegated';
      const isTool = event.type.startsWith('tool_');
      const isError = event.type === 'failed' || event.type === 'cancelled' || event.type === 'cancelling' || Boolean(event.error);
      if (this.traceFilter === 'agents' && !isAgent) return false;
      if (this.traceFilter === 'tools' && !isTool) return false;
      if (this.traceFilter === 'errors' && !isError) return false;
      if (!query) return true;
      return JSON.stringify(event).toLowerCase().includes(query);
    });
  }

  traceEventTitle(event: RunEvent): string {
    if (event.type === 'run_started') return 'Execução iniciada';
    if (event.type === 'agent_started') return `${event.agentName ?? 'Agente'} iniciou`;
    if (event.type === 'agent_completed') return `${event.agentName ?? 'Agente'} concluiu`;
    if (event.type === 'delegated') return `${event.fromAgentName ?? 'Agente'} → ${event.toAgentName ?? 'Agente'}`;
    if (event.type === 'tool_approval_required') return `Aprovação: ${event.tool ?? 'tool'}`;
    if (event.type === 'tool_completed') return `Tool concluída: ${event.tool ?? 'tool'}`;
    if (event.type === 'tool_declined') return `Tool recusada: ${event.tool ?? 'tool'}`;
    if (event.type === 'completed') return 'Execução concluída';
    if (event.type === 'failed') return 'Execução falhou';
    if (event.type === 'cancelled') return 'Execução cancelada';
    if (event.type === 'cancelling') return 'Cancelamento solicitado';
    return String(event.type || 'evento').replace(/_/g, ' ');
  }

  traceEventSummary(event: RunEvent): string {
    if (typeof event.message === 'string') return event.message;
    if (event.type === 'run_started') return `Modelo local: ${this.traceRun?.model ?? ''}`;
    if (event.type === 'agent_started') return event.objective ? `Objetivo: ${event.objective.slice(0, 180)}` : 'Agente recebeu a etapa.';
    if (event.type === 'agent_completed') return event.decision === 'delegate' ? `Decidiu delegar para ${event.targetAgentName ?? event.targetAgentId}.` : 'Produziu a resposta desta etapa.';
    if (event.error) return event.error;
    return '';
  }

  traceEventIcon(event: RunEvent): string {
    if (event.type === 'failed') return '!';
    if (event.type.startsWith('tool_')) return 'T';
    if (event.type === 'delegated') return '→';
    if (event.type === 'agent_started') return 'A';
    if (event.type === 'agent_completed' || event.type === 'completed') return '✓';
    if (event.type.includes('cancel')) return '■';
    return '•';
  }

  formatDuration(duration?: number | null): string {
    if (duration === null || duration === undefined) return '—';
    return duration < 1000 ? `${duration} ms` : `${(duration / 1000).toFixed(2)} s`;
  }

  private async reloadConversation() {
    if (!this.conversation) return;
    this.messages = (await this.api.messages(this.conversation.id)).messages;
    await this.refreshConversations(this.conversation.id);
  }

  async refreshConversations(selectedId?: number) {
    if (!this.project) return;
    this.conversations = (await this.api.conversations(this.project.id)).conversations;
    const selected = this.conversations.find(item => item.id === (selectedId ?? this.conversation?.id));
    if (selected) { this.conversation = selected; this.editingConversationTitle = selected.title; }
  }

  async upload(event: Event) {
    const file = (event.target as HTMLInputElement).files?.[0];
    if (!file || !this.project) return;
    try { const result = await this.api.upload(this.project.id, file); this.resources = [result.resource, ...this.resources]; this.notice = `${file.name} adicionado.`; }
    catch (error) { this.fail(error); } finally { this.render(); }
  }

  async requestTool() {
    if (!this.project || !this.selectedTool) return;
    const compute = ['calculator', 'python_execute'].includes(this.selectedTool);
    if (!compute && !this.toolResourceId) { this.error = 'Selecione um resource.'; this.render(); return; }
    const arguments_: Record<string, unknown> = this.selectedTool === 'calculator' ? {expression: this.calculatorExpression} :
      this.selectedTool === 'python_execute' ? {code: this.pythonCode} : {resource_id: Number(this.toolResourceId)};
    if (this.selectedTool === 'duckdb_query_csv') arguments_['query'] = this.toolQuery;
    if (!this.tools.find(tool => tool.name === this.selectedTool)?.requiresApproval) {
      try {
        const result = await this.api.invoke(this.project.id, this.conversation?.id ?? null, this.selectedTool, arguments_);
        this.messages = [...this.messages, {role: 'tool', content: JSON.stringify(result.invocation.result, null, 2)}];
        this.page = 'chat';
      } catch (error) { this.fail(error); }
      this.render(); return;
    }
    this.approval = {id: 0, tool: this.selectedTool, arguments: arguments_, created: false};
    this.render();
  }

  async approveTool() {
    if (!this.project || !this.approval) return;
    const approval = this.approval;
    this.approval = null;
    this.render();
    try {
      const id = approval.created ? approval.id : (await this.api.invoke(this.project.id, this.conversation?.id ?? null, approval.tool, approval.arguments)).invocation.id;
      const result = await this.api.approve(id);
      if (approval.chatRunId) await this.followRun(approval.chatRunId, this.currentRun?.lastEventId ?? 0);
      else {
        this.messages = [...this.messages, {role: 'tool', content: JSON.stringify(result.invocation.result, null, 2)}];
        if (result.assistant) this.messages.push(result.assistant);
        this.page = 'chat';
      }
    } catch (error) {
      this.fail(error);
      // A failed tool is still a real result and the API requeues its caller.
      // Keep following that continuation instead of abandoning the live run.
      if (approval.chatRunId) await this.followRun(approval.chatRunId, this.currentRun?.lastEventId ?? 0);
      else this.finishBusy();
    }
  }

  async declineTool() {
    const approval = this.approval;
    this.approval = null;
    this.render();
    if (!approval) return;
    try {
      if (approval.created) await this.api.decline(approval.id);
      if (approval.chatRunId) await this.followRun(approval.chatRunId, this.currentRun?.lastEventId ?? 0);
    } catch (error) { this.fail(error); this.finishBusy(); }
  }

  nodeModels(node: FlowNode) { return this.modelInfo.map(m => m.id); }
  modelLabel(id: string) { const item = this.modelInfo.find(m => m.id === id); return `${id} · ${item?.precision ?? ''}${item?.supported === false ? ' · indisponível neste backend' : ''}`; }
  modelUnsupported(id: string) { return this.modelInfo.find(m => m.id === id)?.supported === false; }
  toggleNodeTool(node: FlowNode, name: string) { node.tools = this.toggle(node.tools ?? this.enabledTools.filter(item => ['read_resource','pandas_profile_csv','duckdb_query_csv'].includes(item)), name); this.render(); }
  exportGraph() {
    const blob = new Blob([JSON.stringify(this.graph, null, 2)], {type: 'application/json'});
    const url = URL.createObjectURL(blob); const a = document.createElement('a');
    a.href = url; a.download = 'playbook.json'; a.click(); URL.revokeObjectURL(url);
  }
  async importGraph(event: Event) {
    const file = (event.target as HTMLInputElement).files?.[0];
    if (!file || !this.project) return;
    const projectId = this.project.id;
    try {
      const graph = JSON.parse(await file.text()) as FlowGraph;
      if (!Array.isArray(graph.nodes) || !Array.isArray(graph.edges) || !graph.rootId) throw new Error('JSON de playbook inválido.');
      const root = graph.nodes.find(node => node.id === graph.rootId);
      if (!root) throw new Error('Defina um agente root válido.');
      const result = await this.api.createFlow(projectId, {name: root.name || file.name.replace(/\.json$/i, ''), graph});
      if (this.project?.id !== projectId) return;
      this.flows = [result.flow, ...this.flows];
      await this.selectFlow(result.flow, false);
      await this.selectChatFlow(result.flow.id);
      this.notice = `Playbook importado e salvo: ${result.flow.name} · v${result.flow.activeVersion}. Selecionado no chat.`;
    } catch (error) { this.fail(error); }
    finally { (event.target as HTMLInputElement).value = ''; this.render(); }
  }
  toggleAgentTool(name: string) { this.enabledTools = this.toggle(this.enabledTools, name); this.render(); }

  async createFlow(template: FlowTemplate) {
    if (!this.project) return;
    try { const result = await this.api.createFlow(this.project.id, {templateKey: template.key}); this.flows = [result.flow, ...this.flows]; await this.selectFlow(result.flow); }
    catch (error) { this.fail(error); } finally { this.render(); }
  }

  async createBlankFlow() {
    if (!this.project) return;
    const root = this.newNode(120, 160, 'Agente 1');
    const graph: FlowGraph = {rootId: root.id, nodes: [root], edges: []};
    try { const result = await this.api.createFlow(this.project.id, {name: 'Novo flow', description: 'Rede de agentes local', graph}); this.flows = [result.flow, ...this.flows]; await this.selectFlow(result.flow); }
    catch (error) { this.fail(error); } finally { this.render(); }
  }

  selectNodeById(id: string) {
    this.selectedNode = this.graph.nodes.find(n => n.id === id) ?? null;
    this.selectedEdgeId = null;
    this.render();
  }
  async selectFlowById(id: number) { const flow = this.flows.find(f => f.id === Number(id)); if (flow) await this.selectFlow(flow); }
  async createCollaborativeFlow() { const template = this.flowTemplates.find(t => t.key === 'collaborative-agents'); if (template) await this.createFlow(template); }
  async selectFlow(flow: Flow, selectForChat = true) {
    this.stopDrag?.(true);
    const token = ++this.flowLoadToken;
    this.selectedFlow = {...flow};
    this.graph = this.withLocalPositions(flow.id, flow.graph ?? {rootId: '', nodes: [], edges: []});
    this.selectedNode = this.graph.nodes[0] ?? null;
    this.selectedEdgeId = null;
    this.connectingFromId = '';
    this.flowVersions = [];
    this.flowLoading = !flow.graph;
    this.layoutStatus = '';
    this.render();
    if (selectForChat) void this.selectChatFlow(flow.id);
    // Version-history latency must not delay opening the graph or inspector.
    void this.api.flowVersions(flow.id).then(result => {
      if (token === this.flowLoadToken) { this.flowVersions = result.versions; this.render(); }
    }).catch(error => { if (token === this.flowLoadToken) { this.fail(error); this.render(); } });
    if (flow.graph) return;
    try {
      const detail = await this.api.flow(flow.id);
      if (token !== this.flowLoadToken) return;
      this.selectedFlow = detail.flow;
      this.graph = this.withLocalPositions(flow.id, detail.flow.graph ?? {rootId: '', nodes: [], edges: []});
      this.flows = this.flows.map(item => item.id === flow.id ? {...item, graph: detail.flow.graph} : item);
      this.selectedNode = this.graph.nodes[0] ?? null;
    } catch (error) { if (token === this.flowLoadToken) this.fail(error); }
    finally { if (token === this.flowLoadToken) { this.flowLoading = false; this.render(); } }
  }

  addAgent() {
    const index = this.graph.nodes.length;
    const node = this.newNode(120 + Math.floor(index / 4) * 300, 100 + (index % 4) * 180, `Agente ${index + 1}`);
    this.graph = {...this.graph, rootId: this.graph.rootId || node.id, nodes: [...this.graph.nodes, node]};
    this.selectedNode = node;
    this.selectedEdgeId = null;
    this.render();
  }

  arrangeAgents() {
    this.graph.nodes.forEach((node, index) => {
      node.x = 120 + Math.floor(index / 4) * 300;
      node.y = 100 + (index % 4) * 180;
    });
    this.graph = {...this.graph, nodes: [...this.graph.nodes]};
    this.notice = 'Agentes organizados. Salve uma nova versão para persistir as posições.';
    this.render();
  }

  removeNode(node: FlowNode) {
    const nodes = this.graph.nodes.filter(item => item.id !== node.id);
    this.graph = {nodes, edges: this.graph.edges.filter(edge => edge.source !== node.id && edge.target !== node.id), rootId: this.graph.rootId === node.id ? (nodes[0]?.id ?? '') : this.graph.rootId};
    this.selectedNode = nodes[0] ?? null;
    this.selectedEdgeId = null;
    this.render();
  }

  defineRoot(node: FlowNode) { this.graph = {...this.graph, rootId: node.id}; this.notice = `${node.name} definido como root.`; this.render(); }
  beginConnection(node: FlowNode, event: Event) {
    event.stopPropagation();
    this.selectedEdgeId = null;
    this.connectingFromId = this.connectingFromId === node.id ? '' : node.id;
    this.selectedNode = node;
    this.notice = this.connectingFromId ? `Selecione o agente que ${node.name} poderá invocar.` : '';
    this.render();
  }
  cancelConnection() { this.connectingFromId = ''; this.render(); }
  handleNodeClick(node: FlowNode, event: Event) {
    event.stopPropagation();
    if (this.draggedClickId === node.id) { this.draggedClickId = null; return; }
    this.selectedEdgeId = null;
    if (this.connectingFromId && this.connectingFromId !== node.id) {
      this.connectTo(node);
      return;
    }
    this.selectedNode = node;
    this.render();
  }
  connectTo(target: FlowNode) {
    const source = this.connectingFromId;
    if (!source || source === target.id) return;
    if (this.graph.edges.some(edge => edge.source === source && edge.target === target.id)) {
      this.notice = 'Essa ligação já existe.';
      this.connectingFromId = '';
      this.render();
      return;
    }
    const sourceName = this.nodeName(source);
    this.graph = {...this.graph, edges: [...this.graph.edges, {id: `e-${Date.now()}`, source, target: target.id}]};
    this.connectingFromId = '';
    this.notice = `${sourceName} agora pode invocar ${target.name}. Salve uma nova versão para persistir.`;
    this.render();
  }
  get selectedEdge() { return this.graph.edges.find(edge => edge.id === this.selectedEdgeId) ?? null; }
  get canvasWidth() { return Math.max(1500, ...this.graph.nodes.map(node => node.x + 260)); }
  get canvasHeight() { return Math.max(900, ...this.graph.nodes.map(node => node.y + 180)); }

  selectEdge(edge: FlowEdge, event: Event) {
    event.preventDefault();
    event.stopPropagation();
    this.selectedEdgeId = edge.id;
    this.selectedNode = null;
    this.connectingFromId = '';
    this.render();
  }

  clearCanvasSelection(event: MouseEvent) {
    if (event.target !== event.currentTarget) return;
    this.selectedEdgeId = null;
    this.render();
  }

  removeEdge(edge: FlowEdge) {
    this.graph = {...this.graph, edges: this.graph.edges.filter(item => item.id !== edge.id)};
    if (this.selectedEdgeId === edge.id) this.selectedEdgeId = null;
    this.notice = 'Ligação removida. Salve uma versão para persistir a alteração.';
    this.render();
  }

  @HostListener('document:keydown', ['$event'])
  onEditorKeyDown(event: KeyboardEvent) {
    if (event.key === 'Escape' && this.stopDrag) { event.preventDefault(); this.stopDrag(true); return; }
    if (this.page !== 'flows' || event.key !== 'Delete' || event.ctrlKey || event.altKey || event.metaKey) return;
    const target = event.target as HTMLElement | null;
    if (target?.closest('input, textarea, select, [contenteditable], [role="textbox"]')) return;
    if (this.selectedEdge) { event.preventDefault(); this.removeEdge(this.selectedEdge); }
  }

  onNodePointerDown(event: PointerEvent, node: FlowNode) {
    if (event.button !== 0 || !event.isPrimary || this.connectingFromId || this.flowLoading) return;
    if ((event.target as HTMLElement).closest('button, input, textarea, select, a')) return;
    this.stopDrag?.(true);
    event.preventDefault();
    const card = event.currentTarget as HTMLElement;
    const canvas = card.closest('.canvas') as HTMLElement;
    const scroller = canvas.parentElement!;
    const flowId = this.selectedFlow?.id;
    const origin = {x: node.x, y: node.y, pointerX: event.clientX, pointerY: event.clientY,
      scrollX: scroller.scrollLeft, scrollY: scroller.scrollTop};
    this.selectedNode = node;
    this.selectedEdgeId = null;
    this.draggingNodeId = node.id;
    this.draggedClickId = null;
    this.render();
    card.focus({preventScroll: true});
    const edgeGroups = Array.from(canvas.querySelectorAll<SVGGElement>('[data-edge-id]'));
    const connections = this.graph.edges.filter(edge => edge.source === node.id || edge.target === node.id).map(edge => ({
      edge, lines: edgeGroups
        .filter(group => group.dataset['edgeId'] === edge.id).flatMap(group => Array.from(group.querySelectorAll('line')))
    }));
    let lastX = event.clientX, lastY = event.clientY, frame = 0, moved = false, finished = false, cancelledDrag = false;
    const paint = () => {
      frame = 0;
      node.x = cancelledDrag ? origin.x : Math.max(12, Math.min(4000, origin.x + lastX - origin.pointerX + scroller.scrollLeft - origin.scrollX));
      node.y = cancelledDrag ? origin.y : Math.max(12, Math.min(4000, origin.y + lastY - origin.pointerY + scroller.scrollTop - origin.scrollY));
      moved ||= Math.abs(node.x - origin.x) + Math.abs(node.y - origin.y) > 2;
      card.style.left = `${node.x}px`;
      card.style.top = `${node.y}px`;
      canvas.style.width = `${this.canvasWidth}px`;
      canvas.style.height = `${this.canvasHeight}px`;
      for (const connection of connections) {
        const points = this.edgeLine(connection.edge);
        for (const line of connection.lines) for (const [name, value] of Object.entries(points)) line.setAttribute(name, String(value));
      }
    };
    const move = (next: PointerEvent) => {
      if (next.pointerId !== event.pointerId) return;
      lastX = next.clientX; lastY = next.clientY;
      if (!frame) frame = requestAnimationFrame(paint);
    };
    const finish = (cancelled: boolean) => {
      if (finished) return;
      finished = true;
      if (frame) cancelAnimationFrame(frame);
      document.removeEventListener('pointermove', move);
      document.removeEventListener('pointerup', up);
      document.removeEventListener('pointercancel', cancel);
      card.removeEventListener('lostpointercapture', cancel);
      window.removeEventListener('blur', blur);
      cancelledDrag = cancelled;
      paint();
      this.stopDrag = undefined;
      if (card.hasPointerCapture(event.pointerId)) card.releasePointerCapture(event.pointerId);
      this.zone.run(() => {
        this.draggingNodeId = null;
        this.draggedClickId = !cancelled && moved ? node.id : null;
        if (!cancelled && moved && flowId) this.queuePosition(flowId, {id: node.id, x: node.x, y: node.y});
        if (!this.destroyed) this.render();
      });
    };
    const up = (next: PointerEvent) => {
      if (next.pointerId !== event.pointerId) return;
      lastX = next.clientX; lastY = next.clientY; finish(false);
    };
    const cancel = (next: PointerEvent) => { if (next.pointerId === event.pointerId) finish(true); };
    const blur = () => finish(true);
    this.stopDrag = finish;
    // Pointer traffic paints only the dragged card and its incident lines. It
    // does not run Angular change detection or HTTP work on every pointer move.
    this.zone.runOutsideAngular(() => {
      card.setPointerCapture(event.pointerId);
      document.addEventListener('pointermove', move, {passive: true});
      document.addEventListener('pointerup', up);
      document.addEventListener('pointercancel', cancel);
      card.addEventListener('lostpointercapture', cancel);
      window.addEventListener('blur', blur);
    });
  }

  private withLocalPositions(flowId: number, saved: FlowGraph) {
    const graph = this.copyGraph(saved);
    for (const node of graph.nodes) {
      const position = this.localPositions.get(flowId)?.get(node.id);
      if (position) { node.x = position.x; node.y = position.y; }
    }
    return graph;
  }

  private queuePosition(flowId: number, position: NodePosition) {
    if (!this.localPositions.has(flowId)) this.localPositions.set(flowId, new Map());
    this.localPositions.get(flowId)!.set(position.id, position);
    if (!this.pendingPositions.has(flowId)) this.pendingPositions.set(flowId, new Map());
    this.pendingPositions.get(flowId)!.set(position.id, position);
    this.layoutStatus = 'Layout a guardar…';
    this.layoutError = false;
    if (this.layoutTimer) clearTimeout(this.layoutTimer);
    this.layoutTimer = setTimeout(() => { void this.flushPositions(); }, 150);
  }

  private enqueuePersistence(action: () => Promise<void>) {
    const task = this.persistenceTask.then(action);
    this.persistenceTask = task.catch(() => {});
    return task;
  }

  flushPositions(): Promise<void> {
    if (this.layoutTimer) clearTimeout(this.layoutTimer);
    this.layoutTimer = undefined;
    const batch = this.pendingPositions;
    this.pendingPositions = new Map();
    if (!batch.size) return this.persistenceTask;
    return this.enqueuePersistence(async () => {
      for (const [flowId, positions] of batch) {
        try {
          // Merge only layout into the latest persisted graph. Unsaved prompts,
          // tools, nodes and edges are not implicitly saved by a drag gesture.
          const {flow} = await this.api.flow(flowId);
          const graph = this.copyGraph(flow.graph!);
          let changed = false;
          for (const node of graph.nodes) {
            const position = positions.get(node.id);
            if (position && (node.x !== position.x || node.y !== position.y)) {
              node.x = position.x; node.y = position.y; changed = true;
            }
          }
          if (changed) {
            const result = await this.api.saveFlowVersion(flowId, graph);
            this.flows = this.flows.map(item => item.id === flowId ? {...item, activeVersion: result.version.version, graph: result.version.graph} : item);
            if (this.selectedFlow?.id === flowId) {
              this.selectedFlow.activeVersion = result.version.version;
              this.selectedFlow.graph = result.version.graph;
              const versions = await this.api.flowVersions(flowId);
              if (this.selectedFlow?.id === flowId) this.flowVersions = versions.versions;
            }
          }
          if (this.selectedFlow?.id === flowId) {
            this.layoutStatus = [...positions.keys()].some(id => !graph.nodes.some(node => node.id === id))
              ? 'Guarde uma versão para persistir os agentes novos.' : 'Layout guardado';
            this.layoutError = false;
          }
        } catch {
          if (!this.pendingPositions.has(flowId)) this.pendingPositions.set(flowId, new Map());
          const pending = this.pendingPositions.get(flowId)!;
          for (const [id, position] of positions) if (!pending.has(id)) pending.set(id, position);
          this.layoutStatus = 'Não foi possível guardar o layout.';
          this.layoutError = true;
        }
      }
      if (!this.destroyed) this.render();
    });
  }

  edgeLine(edge: FlowEdge) {
    const source = this.graph.nodes.find(node => node.id === edge.source);
    const target = this.graph.nodes.find(node => node.id === edge.target);
    return {x1: (source?.x ?? 0) + 220, y1: (source?.y ?? 0) + 55, x2: target?.x ?? 0, y2: (target?.y ?? 0) + 55};
  }
  outgoing(node: FlowNode) { return this.graph.edges.filter(edge => edge.source === node.id); }
  nodeName(id: string) { return this.graph.nodes.find(node => node.id === id)?.name ?? id; }

  async saveFlow() {
    if (!this.selectedFlow || this.savingFlow) return;
    if (!this.graph.rootId) { this.error = 'Defina um agente root.'; this.render(); return; }
    const {id, name, description} = this.selectedFlow;
    const graph = this.copyGraph(this.graph);
    const layoutAtSave = new Map(this.localPositions.get(id));
    this.savingFlow = true;
    this.render();
    try {
      void this.flushPositions();
      await this.enqueuePersistence(async () => {
        await this.api.renameFlow(id, name, description);
        const result = await this.api.saveFlowVersion(id, graph);
        this.flows = this.flows.map(item => item.id === id ? {...item, name, activeVersion: result.version.version, graph: result.version.graph} : item);
        if (this.selectedFlow?.id === id) {
          this.selectedFlow.activeVersion = result.version.version;
          this.selectedFlow.graph = result.version.graph;
          const versions = await this.api.flowVersions(id);
          if (this.selectedFlow?.id === id) this.flowVersions = versions.versions;
        }
        for (const [nodeId, position] of layoutAtSave) {
          if (this.localPositions.get(id)?.get(nodeId) === position) this.localPositions.get(id)!.delete(nodeId);
          if (this.pendingPositions.get(id)?.get(nodeId) === position) this.pendingPositions.get(id)!.delete(nodeId);
        }
        this.notice = `Flow salvo na versão ${result.version.version}.`;
        if (this.selectedChatFlowId === id) await this.selectChatFlow(id);
      });
    } catch (error) { this.fail(error); }
    finally { this.savingFlow = false; this.render(); }
  }

  restoreVersion(version: {version: number; graph: FlowGraph}) {
    this.stopDrag?.(true);
    this.graph = this.copyGraph(version.graph);
    this.selectedNode = this.graph.nodes[0] ?? null;
    this.selectedEdgeId = null;
    this.notice = `Versão ${version.version} carregada no editor.`;
    this.render();
  }

  async addMemory() {
    if (!this.project || !this.memoryContent.trim()) return;
    this.memoryBusy = true;
    try { const result = await this.api.createMemory(this.project.id, this.memoryKind, this.memoryContent.trim(), this.conversation?.id); this.memories = [result.memory, ...this.memories]; this.memoryContent = ''; }
    catch (error) { this.fail(error); } finally { this.memoryBusy = false; this.render(); }
  }
  async removeMemory(memory: MemoryEntry) { try { await this.api.deleteMemory(memory.id); this.memories = this.memories.filter(item => item.id !== memory.id); } catch (error) { this.fail(error); } finally { this.render(); } }
  async searchMemory() { if (!this.project || !this.memoryQuery.trim()) return; this.memoryBusy = true; try { this.searchResults = (await this.api.search(this.project.id, this.memoryQuery)).results; } catch (error) { this.fail(error); } finally { this.memoryBusy = false; this.render(); } }

  trackId(_: number, item: {id: number | string}) { return item.id; }
  private toggle(values: string[], value: string) { return values.includes(value) ? values.filter(item => item !== value) : [...values, value]; }
  private newNode(x: number, y: number, name = `Agente ${this.graph.nodes.length + 1}`): FlowNode { return {id: `agent-${Date.now()}-${Math.floor(Math.random() * 1000)}`, name, x, y, model: '', description: '', backend: '', temperature: 0.2, maxTokens: null, tools: [], systemPrompt: 'Você é um agente local especializado. Resolva a tarefa com precisão.'}; }
  private copyGraph(graph: FlowGraph): FlowGraph {
    const copy = JSON.parse(JSON.stringify(graph)) as FlowGraph;
    copy.nodes.forEach(node => {
      node.model ??= '';
      const info = this.modelInfo.find(m => m.id === node.model || m.aliases?.includes(node.model!));
      const legacyNative = node.model.startsWith('vllm/') || node.model.startsWith('trtllm/');
      if (info && (!legacyNative || info.precision === 'bfloat16')) node.model = info.id;
      node.description ??= ''; node.temperature ??= 0.2; node.maxTokens ??= null;
    });
    return copy;
  }
  private render() { this.changeDetector.detectChanges(); }
  private fail(error: unknown) { const detail = error as {error?: {error?: string}; message?: string}; this.error = detail?.error?.error ?? detail?.message ?? String(error); }
  private async responseError(response: Response) { const text = await response.text(); try { return JSON.parse(text).error ?? text; } catch { return text || 'Falha na requisição.'; } }
}
