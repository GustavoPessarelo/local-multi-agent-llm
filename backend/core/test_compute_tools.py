from unittest.mock import patch

from django.test import TestCase

from .calculator import calculate
from .models import Project, ToolDefinition, ToolInvocation
from .tools import ensure_builtin_tools, execute


class ComputeToolTests(TestCase):
    def setUp(self):
        self.project = Project.objects.create(name='Compute test')
        ensure_builtin_tools()

    def test_calculator_math_and_unsafe_expressions(self):
        for expression, expected in [('17*23+19', 410), ('15% of 240', 36), ('2^8', 256),
                                     ('sqrt(81)+log10(100)', 11), ('round(pi, 2)', 3.14)]:
            self.assertAlmostEqual(calculate(expression)['value'], expected)
        for expression in ('__import__("os")', '(1).__class__', '[1][0]', '2**10000000', 'sqrt(-1)'):
            with self.assertRaises((ValueError, OverflowError)):
                calculate(expression)

    def test_calculator_persists_actual_result_without_approval(self):
        tool = ToolDefinition.objects.get(name='calculator')
        self.assertFalse(tool.requires_approval)
        response = self.client.post(f'/api/projects/{self.project.id}/tools/invocations',
            {'tool': 'calculator', 'arguments': {'expression': '17*23'}}, content_type='application/json')
        self.assertEqual(response.status_code, 201)
        invocation = ToolInvocation.objects.get()
        self.assertEqual(invocation.status, 'completed')
        self.assertEqual(invocation.result['value'], 391)
        self.assertIn('duration_ms', invocation.result)
        invalid = self.client.post(f'/api/projects/{self.project.id}/tools/invocations',
            {'tool': 'calculator', 'arguments': {'expression': '1 / 0'}}, content_type='application/json')
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(ToolInvocation.objects.latest('id').status, 'failed')

    def test_python_requires_approval_and_unavailable_isolation_fails_closed(self):
        tool = ToolDefinition.objects.get(name='python_execute')
        self.assertTrue(tool.requires_approval)
        invocation = ToolInvocation.objects.create(project=self.project, tool=tool, arguments={'code': 'result=1'})
        with patch('core.python_executor.execute_python') as launch:
            with self.assertRaises(PermissionError):
                execute(invocation)
            launch.assert_not_called()
        invocation.status = 'approved'
        invocation.save()
        with patch('core.python_executor.execute_python', side_effect=RuntimeError('Isolation unavailable; execution refused')):
            with self.assertRaises(RuntimeError):
                execute(invocation)
        invocation.refresh_from_db()
        self.assertEqual(invocation.status, 'failed')
        self.assertIn('refused', invocation.result['error'])
        self.assertIn('duration_ms', invocation.result)
