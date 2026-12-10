import json
from copy import deepcopy
from unittest.mock import patch
from uuid import uuid4

from django.test import TestCase, override_settings

from .agent_loop import AgentSession, execute_agents
from .models import ChatRun, Flow, FlowRun, FlowVersion, Message, Project, ToolDefinition, ToolInvocation
from .orchestration import execute_flow, validate_graph
from .runtime import execute_chat_run


def final(text):
    return {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}


def call(target, task="Investigate", name="call_agent", arguments=None):
    return {"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "call_" + uuid4().hex,
        "type": "function", "function": {"name": name, "arguments": json.dumps(arguments if arguments is not None else
            {"agent_id": target, "task": task})}}]}, "finish_reason": "tool_calls"}


class RecursiveAgentsTests(TestCase):
    def setUp(self):
        self.project = Project.objects.create(name="Recursive fixture")
        self.conversation = self.project.conversations.create()
        self.message = Message.objects.create(conversation=self.conversation, role="user", content="Original objective")
        graph = {"rootId": "root", "nodes": [{"id": "root", "name": "Root", "model": "root-model"},
            {"id": "b", "name": "B", "model": "b-model"}, {"id": "c", "name": "C", "model": "default"}],
            "edges": [{"source": "root", "target": "b"}, {"source": "root", "target": "c"}, {"source": "b", "target": "c"}]}
        self.graph = validate_graph(graph)
        flow = Flow.objects.create(project=self.project, name="Recursive", active_version=1)
        self.version = FlowVersion.objects.create(flow=flow, version=1, graph=self.graph)
        self.run = ChatRun.objects.create(conversation=self.conversation, flow_version=self.version,
            user_message=self.message, model="default")
        self.memory = patch("core.agent_loop.memory_context", return_value="")
        self.memory.start()
        self.addCleanup(self.memory.stop)
        self.count = patch("core.local_llm.count_chat_tokens", return_value={"prompt_tokens": 100, "context_limit": 4096})
        self.count.start()
        self.addCleanup(self.count.stop)
        self.ensure = patch('core.local_llm.ensure_model_backend')
        self.ensure.start()
        self.addCleanup(self.ensure.stop)
        self.catalog = patch('core.local_llm.list_models', return_value={'data': [{'id': name, 'backend': 'pytorch'} for name in ('root-model', 'b-model', 'default')]})
        self.catalog.start()
        self.addCleanup(self.catalog.stop)
        self.release = patch('core.local_llm.release_invocation', return_value=True)
        self.release.start()
        self.addCleanup(self.release.stop)

    def infer(self, outputs, runner=None):
        outputs = iter(outputs)
        self.requests = []
        active = False

        def stream(model, messages, **kwargs):
            nonlocal active
            self.assertFalse(active, "Child inference began while parent HTTP generator was active")
            active = True
            self.requests.append((model, deepcopy(messages), kwargs))
            try:
                yield next(outputs)
            finally:
                active = False
        with patch("core.local_llm.stream_structured_chat", side_effect=stream):
            (runner or (lambda: execute_chat_run(self.run.id)))()
        self.run.refresh_from_db()

    def test_recursive_repeated_and_sequential_calls_resume_caller_and_only_root_finalizes(self):
        self.infer([call("b"), call("c"), final("C first"), final("B first"),
                    call("b", "Revise using previous findings"), final("B revised"),
                    call("c", "Check revised answer"), final("C second"), final("Root synthesis")])
        self.assertEqual(self.run.status, "completed")
        self.assertEqual(self.run.output, "Root synthesis")
        self.assertEqual(self.conversation.messages.filter(role="assistant").count(), 1)
        frames = list(self.run.agent_state["frames"].values())
        self.assertEqual(len(frames), 5)
        self.assertEqual(sum(f["agent_id"] == "b" for f in frames), 2)
        self.assertTrue(any(f["depth"] == 2 for f in frames))
        root = self.run.agent_state["frames"][self.run.agent_state["root"]]
        self.assertEqual(len(root["results"]), 3)
        self.assertEqual(root["results"][0]["result"]["answer"], "B first")
        self.assertIn("B first", json.dumps(self.requests[5][1]))
        self.assertEqual([r[0] for r in self.requests], ["root-model", "b-model", "default", "b-model",
                         "root-model", "b-model", "root-model", "default", "root-model"])
        child_hints = self.requests[1][2]["successors"]
        self.assertTrue(any(h["relation"] == "return" and h["model"] == "root-model" for h in child_hints))
        self.assertTrue(all(r[2]["invocation_id"] for r in self.requests))
        self.assertNotEqual(self.requests[0][2]["session_id"], self.requests[1][2]["session_id"])

    def test_invalid_target_becomes_tool_error_and_parent_can_recover(self):
        self.infer([call("forbidden"), final("Root recovered")])
        self.assertEqual(len(self.run.agent_state["frames"]), 1)
        root = self.run.agent_state["frames"][self.run.agent_state["root"]]
        self.assertEqual(root["results"][0]["result"]["status"], "failed")
        self.assertTrue(self.run.output.startswith("Root recovered"))
        self.assertIn('Reported execution failures', self.run.output)

    @override_settings(AGENT_MAX_LLM_CALLS=2)
    def test_shared_budget_returns_actual_partial_results_without_extra_inference(self):
        self.infer([call("b"), final("Actual B answer")])
        self.assertEqual(self.run.status, "failed")
        self.assertIn("Actual B answer", self.run.output)
        self.assertIn("Unfinished", self.run.output)
        self.assertEqual(self.run.agent_state["llm_calls"], 2)

    @override_settings(AGENT_MAX_DEPTH=0)
    def test_depth_limit_returns_error_without_invoking_child(self):
        self.infer([call("b"), final("Cannot delegate further")])
        self.assertEqual(len(self.run.agent_state["frames"]), 1)
        self.assertIn("depth limit", self.requests[1][1][-1]["content"])

    @override_settings(AGENT_MAX_ITERATIONS=1)
    def test_iteration_budget_applies_independently_to_each_frame(self):
        self.infer([call("b"), final("Actual contribution")])
        self.assertEqual(self.run.status, "failed")
        self.assertIn("Actual contribution", self.run.output)

    def test_multiple_calls_are_serial_and_preserve_result_order(self):
        response = call("b")
        response["message"]["tool_calls"].extend(call("c")["message"]["tool_calls"])
        self.infer([response, final("B result"), final("C result"), final("Root answer")])
        root = self.run.agent_state["frames"][self.run.agent_state["root"]]
        self.assertEqual([r["result"]["answer"] for r in root["results"]], ["B result", "C result"])

    def test_protocol_correction_is_bounded_and_counted(self):
        from .local_llm import InferenceProtocolError
        def broken(model, messages, **kwargs):
            raise InferenceProtocolError("Wrong function")
            yield
        with patch("core.local_llm.stream_structured_chat", side_effect=broken) as infer:
            execute_chat_run(self.run.id)
        self.run.refresh_from_db()
        self.assertEqual(infer.call_count, 3)
        self.assertEqual(self.run.agent_state["llm_calls"], 3)
        self.assertEqual(self.run.status, "failed")

    def test_child_identity_and_invalid_calls_recover_with_tools_disabled(self):
        from .local_llm import InferenceProtocolError
        requests = []
        outputs = iter([call('b'), InferenceProtocolError('bad agent\n' + 'schema ' * 1000),
                        InferenceProtocolError('bad again'), final('Direct B answer'), final('Root synthesis')])
        def stream(model, messages, **kwargs):
            requests.append((deepcopy(messages), kwargs))
            value = next(outputs)
            if isinstance(value, Exception):
                raise value
            yield value
        with patch('core.local_llm.stream_structured_chat', side_effect=stream):
            execute_chat_run(self.run.id)
        self.run.refresh_from_db()
        self.assertEqual(self.run.status, 'completed')
        child = requests[1][0]
        self.assertIn('Your agent ID is b', child[0]['content'])
        self.assertIn('Authorized specialist IDs: ["c"]', child[0]['content'])
        self.assertIn('Your delegated task', child[-1]['content'])
        self.assertEqual(requests[3][1]['tools'], [])
        self.assertEqual(requests[3][1]['tool_choice'], 'none')
        self.assertNotIn('schema schema', json.dumps(requests[2][0]))
        self.assertTrue(any('schema schema' in e.get('error', '') for e in self.run.events))

    def test_identical_failed_delegation_needs_new_evidence_but_successful_repeats_remain_allowed(self):
        from .agent_loop import AgentResult
        session = AgentSession(self.run, self.graph, 'default', 'Original objective')
        parent = session.create_frame('root', 'Original objective', None)
        def fail(agent, task, session, parent, child_id):
            return AgentResult('', 'failed', child_id, 'Specialist failed')
        with patch('core.agent_loop.run_agent', side_effect=fail) as invoke:
            session.call_agent(parent, {'agent_id': 'b', 'task': 'Check input'}, 'a')
            reused = session.call_agent(parent, {'agent_id': 'b', 'task': '  check   INPUT '}, 'b')
            self.assertTrue(reused['reused_failure'])
            self.assertFalse(parent.get('direct_answer', False))
            session.call_agent(parent, {'agent_id': 'b', 'task': 'Check input'}, 'b-again')
            self.assertFalse(parent.get('direct_answer', False), 'Other authorized specialists remain available after failed repeats')
            self.assertEqual(invoke.call_count, 1)
            session.state['findings'].append({'status': 'completed', 'answer': 'New actual measurement'})
            session.call_agent(parent, {'agent_id': 'b', 'task': 'Check input'}, 'c')
            self.assertEqual(invoke.call_count, 2)

    def test_old_episodic_turns_require_explicit_opt_in(self):
        session = AgentSession(self.run, self.graph, 'default', 'Current objective')
        frame = session.create_frame('b', 'Calculate current input', None)
        with patch('core.agent_loop.memory_context', return_value='') as retrieve:
            session.build_messages(frame)
            self.assertEqual(retrieve.call_args.args[2], ['long_term', 'project'])
            session.nodes['b']['memory'] = ['episodic']
            session.build_messages(frame)
            self.assertEqual(retrieve.call_args.args[2], ['episodic'])

    def test_run38_completed_reviewer_loop_reuses_result_until_new_evidence(self):
        from .agent_loop import AgentResult
        problem = '3 requests, 600 or 750 tokens each; A=90 tokens/s, B=72 tokens/s, C=54 tokens/s.'
        session = AgentSession(self.run, self.graph, 'default', problem)
        root = session.create_frame('root', problem, None)
        performance = session.create_frame('b', 'Calculate completion times', root)
        answer = 'I need the actual performance findings before I can calculate.'
        def reviewer(agent, task, session, parent, child_id):
            child = session.state['frames'][child_id]
            messages = session.build_messages(child)
            self.assertIn(problem, json.dumps(messages))
            self.assertIn('Your agent ID is c', messages[0]['content'])
            self.assertIn('Calculate completion times', messages[-1]['content'])
            session.state['findings'].append({'agent_id': 'c', 'invocation_id': child_id,
                'status': 'completed', 'answer': answer})
            return AgentResult(answer, 'completed', child_id)
        with patch('core.agent_loop.run_agent', side_effect=reviewer) as invoke:
            for index in range(7):
                task = 'Calculate completion times' if index == 0 else '  calculate   COMPLETION times '
                result = session.call_agent(performance, {'agent_id': 'c', 'task': task}, f'review-{index}')
                performance['results'].append({'tool_call_id': f'review-{index}', 'result': result})
                session.state['findings'].append({'agent_id': 'c', 'invocation_id': f'duplicate-{index}',
                    'timestamp': str(index), 'status': 'completed', 'answer': answer})
                self.assertEqual(result['answer'], answer)
                self.assertEqual(invoke.call_count, 1)
            self.assertIn('Change strategy', performance['progress_instruction'])
            self.assertEqual(session.registry(performance).definitions(), [])
            session.state['findings'].append({'status': 'completed', 'answer': 'New measurement: throughput is 80 tokens/s.'})
            self.assertTrue(session.registry(performance).definitions())
            session.call_agent(performance, {'agent_id': 'c', 'task': 'Calculate completion times'}, 'with-new-data')
            self.assertEqual(invoke.call_count, 2)

    def test_invalid_ordinary_arguments_never_create_or_execute_tool_invocation(self):
        self.graph["nodes"][0]["tools"] = ["read_resource"]
        self.version.graph = self.graph
        self.version.save()
        ToolDefinition.objects.create(name="read_resource", input_schema={"resource_id": "integer"})
        self.infer([call("read", name="read_resource", arguments={"resource_id": "wrong type"}), final("Invalid tool input corrected")])
        self.assertFalse(ToolInvocation.objects.exists())
        self.assertEqual(self.run.status, "completed")

    def test_approval_resume_preserves_both_frames_and_does_not_repeat_call(self):
        node = self.graph["nodes"][1]
        node["tools"] = ["read_resource"]
        self.version.graph = self.graph
        self.version.save()
        definition = ToolDefinition.objects.create(name="read_resource", description="Read", input_schema={"resource_id": "integer"})
        self.infer([call("b"), call("read", name="read_resource", arguments={"resource_id": 1})])
        self.assertEqual(self.run.status, "awaiting_approval")
        original_root = self.run.agent_state["root"]
        invocation = ToolInvocation.objects.get(chat_run=self.run)
        def approved(tool, **kwargs):
            tool.status, tool.result = "completed", {"content": "actual approved contents"}
            tool.save()
            return tool.result
        with patch("core.views.execute", side_effect=approved):
            response = self.client.post(f"/api/tool-invocations/{invocation.id}/approve")
        self.assertEqual(response.status_code, 200, response.content)
        self.run.refresh_from_db()
        self.assertEqual(self.run.status, "queued")
        self.infer([final("B used actual approved contents"), final("Root used B")])
        self.assertEqual(self.run.status, "completed")
        self.assertEqual(self.run.agent_state["root"], original_root)
        self.assertEqual(ToolInvocation.objects.count(), 1)
        self.assertEqual(self.run.agent_state["llm_calls"], 4)
        self.assertIn("actual approved contents", json.dumps(self.requests[0][1]))

    def test_flowrun_uses_same_recursive_loop(self):
        run = FlowRun.objects.create(flow_version=self.version, conversation=self.conversation, task="Flow task")
        self.infer([call("b"), final("Actual child"), call("c"), final("Actual other"), final("Root Flow answer")],
                   runner=lambda: execute_flow(run.id))
        run.refresh_from_db()
        self.assertEqual(run.status, "completed")
        self.assertEqual(run.output, "Root Flow answer")
        self.assertEqual(len(run.agent_state["frames"]), 3)
        self.assertEqual(self.conversation.messages.filter(role="assistant").count(), 1)

    def test_cancel_during_inference_cancels_whole_tree_without_final_message(self):
        def cancel(model, messages, **kwargs):
            ChatRun.objects.filter(pk=self.run.pk).update(cancel_requested=True)
            yield final("Must not publish")
        with patch("core.local_llm.stream_structured_chat", side_effect=cancel):
            execute_chat_run(self.run.id)
        self.run.refresh_from_db()
        self.assertEqual(self.run.status, "cancelled")
        self.assertFalse(self.conversation.messages.filter(role="assistant").exists())

    def test_context_compaction_counts_rendered_tokens_and_retains_pairs_and_original(self):
        self.infer([call("b"), final("X" * 20000), final("Summary")])
        # Exercise the token-driven admission separately on the real saved pair.
        session = AgentSession(self.run, self.graph, "default", self.message.content)
        frame = session.state["frames"][session.state["root"]]
        def count(model, messages, **kwargs):
            return {"prompt_tokens": sum(len(m.get("content") or "") for m in messages) // 4, "context_limit": 2000}
        with patch("core.local_llm.count_chat_tokens", side_effect=count) as counter:
            session.admit(frame, session.registry(frame).definitions(), "auto", 384)
        self.assertGreater(counter.call_count, 1)
        self.assertTrue(session.state["artifacts"])
        self.assertTrue(any("X" * 20000 in v for v in session.state["artifacts"].values()))
        self.assertTrue(any(m.get("tool_calls") for m in frame["messages"]))
        self.assertTrue(any(m["role"] == "tool" and m.get("tool_call_id") for m in frame["messages"]))

    def test_compaction_archives_duplicate_failures_as_complete_pairs(self):
        session = AgentSession(self.run, self.graph, 'default', 'Keep original objective')
        frame = session.create_frame('root', 'Keep original objective', None)
        frame['messages'] = session.build_messages(frame)
        original = deepcopy(frame['messages'])
        for index in range(3):
            message = call('b')['message']
            frame['messages'].append(message)
            frame['messages'].append({'role': 'tool', 'tool_call_id': message['tool_calls'][0]['id'],
                'content': json.dumps({'status': 'failed', 'error': 'Same invalid request'})})
        session.admit(frame, session.registry(frame).definitions(), 'auto', 128)
        self.assertEqual(sum(m['role'] == 'tool' for m in frame['messages']), 1)
        self.assertEqual(sum(bool(m.get('tool_calls')) for m in frame['messages']), 1)
        self.assertEqual(frame['messages'][:len(original)], original)
        self.assertTrue(session.state['artifacts'])

    def test_graph_settings_survive_validation(self):
        graph = deepcopy(self.graph)
        graph["nodes"][0].update(tools=["read_resource"], memory=["project"], temperature=0.7,
                                 maxTokens=256, description="Root description")
        node = validate_graph(graph)["nodes"][0]
        self.assertEqual(node["tools"], ["read_resource"])
        self.assertEqual(node["memory"], ["project"])
        self.assertEqual(node["temperature"], 0.7)
