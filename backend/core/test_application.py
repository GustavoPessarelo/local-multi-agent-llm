from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.core.management import call_command
from django.db import OperationalError
from django.test import TestCase, override_settings

from .models import ChatRun, Flow, FlowVersion, Project
from .runtime import claim_next_run
from .worker import WorkerLease, worker_status


class ApplicationIntegrationTests(TestCase):
    def setUp(self):
        self.project = Project.objects.create(name="Application fixture")
        self.conversation = self.project.conversations.create()
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.override = override_settings(WORKER_LOCK_PATH=Path(self.temp.name) / "worker.lock")
        self.override.enable()
        self.addCleanup(self.override.disable)

    def test_submitted_chat_is_consumed_even_after_sqlite_lock_contention(self):
        response = self.client.post(f"/api/conversations/{self.conversation.id}/messages",
            json.dumps({"content": "Hello", "model": "fixture"}), content_type="application/json")
        self.assertEqual(response.status_code, 202)
        run_id = response.json()["run"]["id"]
        attempts = 0

        def claim():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise OperationalError("database is locked")
            return claim_next_run()

        def generate(*args, **kwargs):
            self.assertTrue(worker_status()["active"])
            yield {"message": {"role": "assistant", "content": "Actual fixture answer"}, "finish_reason": "stop"}

        with patch("core.management.commands.run_agent_worker.claim_next_run", side_effect=claim), \
             patch("core.management.commands.run_agent_worker.sleep"), \
             patch("core.local_llm.stream_structured_chat", side_effect=generate), \
             patch("core.local_llm.count_chat_tokens", return_value={"prompt_tokens": 20, "context_limit": 4096}), \
             patch("core.agent_loop.memory_context", return_value=""):
            call_command("run_agent_worker", once=True, stdout=StringIO(), stderr=StringIO())
        run = ChatRun.objects.get(pk=run_id)
        self.assertEqual(run.status, "completed", run.error)
        self.assertEqual(run.output, "Actual fixture answer")
        self.assertEqual(attempts, 2)
        self.assertFalse(worker_status()["active"])
        snapshot = self.client.get(f"/api/conversations/{self.conversation.id}/messages").json()
        self.assertEqual(snapshot["latestRun"]["id"], run.id)
        self.assertEqual(snapshot["messages"][-1]["content"], run.output)
        replay = self.client.get(f"/api/chat-runs/{run.id}/events?after={run.events[-2]['id']}")
        self.assertIn(b'event: completed', b''.join(replay.streaming_content))

    def test_worker_lease_is_exclusive_and_reusable_after_exit(self):
        first, second = WorkerLease(), WorkerLease()
        self.assertTrue(first.acquire())
        try:
            self.assertFalse(second.acquire())
            self.assertTrue(self.client.get('/api/health').json()["worker"]["active"])
        finally:
            first.close()
        self.assertTrue(second.acquire())
        second.close()
        self.assertFalse(worker_status()["active"])

    def test_demo_is_editable_and_seed_preserves_customized_versions(self):
        created = self.client.post(f"/api/projects/{self.project.id}/flows", json.dumps({"templateKey": "collaborative-agents"}), content_type="application/json")
        self.assertEqual(created.status_code, 201, created.content)
        graph = created.json()["flow"]["graph"]
        self.assertEqual({n["id"] for n in graph["nodes"]}, {"root", "analyst", "implementer", "reviewer"})
        node = graph["nodes"][0]
        node.update(backend="trtllm", model="trtllm/Qwen2.5-3B-Instruct", description="Edited", temperature=0,
                    maxTokens=256, tools=["read_resource"])
        saved = self.client.post(f"/api/flows/{created.json()['flow']['id']}/versions", json.dumps({"graph": graph}), content_type="application/json")
        self.assertEqual(saved.status_code, 201)
        self.assertEqual(saved.json()["version"]["graph"]["nodes"][0]["backend"], "trtllm")
        call_command("seed_demo_flow", stdout=StringIO())
        demo = Flow.objects.get(name="Collaborative agents", project__name="Exemplo multiagente")
        active = demo.versions.get(version=demo.active_version)
        active.graph["nodes"][0]["systemPrompt"] = "User customized this playbook"
        active.save()
        call_command("seed_demo_flow", stdout=StringIO())
        active.refresh_from_db()
        self.assertEqual(active.graph["nodes"][0]["systemPrompt"], "User customized this playbook")
