from copy import deepcopy

from django.test import TestCase

from .models import ChatRun, Flow, FlowVersion, Message, Project


class PlaybookSelectionTests(TestCase):
    def setUp(self):
        self.project = Project.objects.create(name="Playbook selection")
        self.conversation = self.project.conversations.create()
        self.flow = Flow.objects.create(project=self.project, name="Architect", active_version=1)
        self.graph = {"rootId": "root", "nodes": [
            {"id": "root", "name": "Architect", "model": "pytorch/root", "backend": "pytorch",
             "temperature": 0, "maxTokens": 128, "systemPrompt": "Coordinate.", "precisionRole": "planner", "tools": []},
            {"id": "specialist", "name": "Specialist", "model": "vllm/specialist", "backend": "vllm",
             "temperature": 0.1, "systemPrompt": "Calculate.", "tools": ["read_resource"]}],
            "edges": [{"id": "permission", "source": "root", "target": "specialist"}]}
        self.version = FlowVersion.objects.create(flow=self.flow, version=1, graph=self.graph)
        self.url = f"/api/conversations/{self.conversation.id}/messages"

    def submit(self, **kwargs):
        return self.client.post(self.url, {"content": "Evaluate.", **kwargs}, content_type="application/json")

    def test_missing_invalid_and_foreign_selections_create_no_messages(self):
        for payload in ({}, {"flow_id": self.flow.id}, {"flow_id": self.flow.id, "flow_version": 999}):
            self.assertEqual(self.submit(**payload).status_code, 400)
        foreign = Flow.objects.create(project=Project.objects.create(name="Other project"), name="Other")
        self.assertEqual(self.submit(flow_id=foreign.id, flow_version=1).status_code, 404)
        self.assertFalse(Message.objects.exists())
        self.assertFalse(ChatRun.objects.exists())

    def test_requested_saved_version_is_pinned_and_client_model_cannot_override_it(self):
        newer = deepcopy(self.graph)
        newer["nodes"][0]["model"] = "different-model"
        FlowVersion.objects.create(flow=self.flow, version=2, graph=newer)
        self.flow.active_version = 2
        self.flow.save()
        response = self.submit(flow_id=self.flow.id, flow_version=1, model="unrelated-client-model")
        self.assertEqual(response.status_code, 202)
        run = ChatRun.objects.get()
        self.assertEqual(run.flow_version_id, self.version.id)
        self.assertEqual(run.flow_version.graph, self.graph)
        self.assertEqual(run.model, "pytorch/root")
        self.assertEqual(response.json()["run"]["flowVersion"], 1)
        self.assertEqual(run.user_message.metadata["flowName"], "Architect")

    def test_import_persists_root_edges_and_all_agent_configuration(self):
        response = self.client.post(f"/api/projects/{self.project.id}/flows",
            {"name": "Imported", "graph": self.graph}, content_type="application/json")
        self.assertEqual(response.status_code, 201)
        saved = FlowVersion.objects.get(flow_id=response.json()["flow"]["id"], version=1).graph
        self.assertEqual(saved["rootId"], "root")
        self.assertEqual(saved["edges"], self.graph["edges"])
        for original, node in zip(self.graph["nodes"], saved["nodes"]):
            for key, value in original.items():
                self.assertEqual(node[key], value)
