import json
from unittest import TestCase

from .constrained import SchemaConstraint
from .structured import decision_schema, complete_decision, parse, StructuredOutputError


TOOLS = [{'type': 'function', 'function': {'name': 'call_agent', 'parameters': {
    'type': 'object', 'properties': {'agent_id': {'type': 'string', 'enum': ['reviewer']},
                                  'task': {'type': 'string'}},
    'required': ['agent_id', 'task'], 'additionalProperties': False}}}]


class CharacterTokenizer:
    all_special_ids = [128]
    eos_token_id = 128
    bos_token_id = 128
    def __len__(self): return 129
    def encode(self, text, **kwargs): return [ord(c) for c in text]
    def decode(self, tokens, **kwargs): return ''.join(chr(t) for t in tokens if t != 128)


class ConstrainedTests(TestCase):
    def accepted(self, text):
        tokenizer = CharacterTokenizer()
        constraint = SchemaConstraint(tokenizer, decision_schema(TOOLS))
        prefix = []
        for token in tokenizer.encode(text):
            if token not in constraint.allowed(prefix):
                return False
            prefix.append(token)
        return True

    def test_permissions_are_enforced_before_sampling(self):
        valid = '{"type":"tool_calls","tool_calls":[{"name":"call_agent","arguments":{"agent_id":"reviewer","task":"Check"}}]}'
        self.assertTrue(self.accepted(valid))
        self.assertFalse(self.accepted(valid.replace('reviewer', 'performance')))
        self.assertFalse(self.accepted(valid.replace('call_agent', 'performance_engineer')))
        self.assertFalse(self.accepted(valid.replace('"task":"Check"', '"task":5')))
        self.assertTrue(complete_decision(valid, TOOLS, 'auto'))
        self.assertEqual(parse(valid, 'stop', 'json_decision', TOOLS, 'auto')[1], 'tool_calls')

    def test_final_decisions_terminate_and_cannot_hide_tool_calls(self):
        valid = '{"type":"final","content":"The result is 5 seconds."}'
        self.assertTrue(self.accepted(valid))
        self.assertTrue(complete_decision(valid, TOOLS, 'auto'))
        hidden = json.dumps({'type': 'final', 'content': '{"name":"call_agent","arguments":{}}'})
        with self.assertRaises(StructuredOutputError):
            parse(hidden, 'stop', 'json_decision', TOOLS, 'auto')
        with self.assertRaises(StructuredOutputError):
            parse('{"arguments":{},"function":"call_agent"}', 'stop', 'text', [], 'none')
        self.assertEqual(parse('The result is 5 seconds.', 'stop', 'text', [], 'none')[1], 'stop')
