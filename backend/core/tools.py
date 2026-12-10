"""Ferramentas determinísticas, confinadas aos resources do projeto."""
from __future__ import annotations

from pathlib import Path
import re
from time import perf_counter

import duckdb
import pandas as pd
from django.conf import settings
from django.utils import timezone

from .contracts import ToolArguments
from .agent_tools import function_schema, validate_arguments
from .models import AuditEvent, Resource, ToolDefinition, ToolInvocation

BUILTIN_TOOLS = [
    ("read_resource", "Ler resource", "Lê texto de um arquivo enviado ao projeto.", {"resource_id": "integer"}),
    ("pandas_profile_csv", "Perfil Pandas", "Gera perfil seguro de um CSV resource.", {"resource_id": "integer"}),
    ("duckdb_query_csv", "Consulta DuckDB", "Executa uma consulta SELECT em um CSV resource.", {"resource_id": "integer", "query": "string"}),
]

COMPUTE_TOOLS = [
    ('calculator', 'Calculator', 'Safely calculate arithmetic, postfix percentages (15% of 240), powers (^ or **), sqrt, log, sin, cos, round and common math functions. Use actual numeric input.',
     {'type': 'object', 'properties': {'expression': {'type': 'string', 'minLength': 1, 'maxLength': 2048}}, 'required': ['expression'], 'additionalProperties': False}, False),
    ('python_execute', 'Python executor', 'Run Python standard-library code in an OS sandbox with no network and a private temporary filesystem. Assign result for the returned value. Approval required. Fails closed if isolation is unavailable.',
     {'type': 'object', 'properties': {'code': {'type': 'string', 'minLength': 1, 'maxLength': 16000},
      'timeout_seconds': {'type': 'integer', 'minimum': 1, 'maximum': 30}}, 'required': ['code'], 'additionalProperties': False}, True),
]


class ToolCancelledError(RuntimeError):
    pass


def _check_cancel(should_cancel) -> None:
    if should_cancel and should_cancel():
        raise ToolCancelledError("Execução da tool cancelada pelo usuário.")


def ensure_builtin_tools() -> None:
    for name, display_name, description, input_schema in BUILTIN_TOOLS:
        ToolDefinition.objects.get_or_create(
            name=name,
            defaults={"display_name": display_name, "description": description, "input_schema": input_schema, "requires_approval": True},
        )
    for name, display_name, description, schema, approval in COMPUTE_TOOLS:
        ToolDefinition.objects.get_or_create(name=name, defaults={'display_name': display_name,
            'description': description, 'input_schema': schema, 'requires_approval': approval})


def resource_path(resource: Resource) -> Path:
    root = (settings.DATA_ROOT / "projects" / str(resource.project_id)).resolve()
    path = (root / resource.relative_path).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError("Resource não está disponível no workspace do projeto.")
    return path


def _resource_result(invocation: ToolInvocation, should_cancel=None) -> dict:
    args = ToolArguments.model_validate(invocation.arguments)
    resource = Resource.objects.get(id=args.resource_id, project=invocation.project)
    path = resource_path(resource)

    if invocation.tool.name == "read_resource":
        result = {"resource": resource.name, "content": path.read_text(encoding="utf-8", errors="replace")[:30_000]}
        _check_cancel(should_cancel)
    elif invocation.tool.name == "pandas_profile_csv":
        frame = pd.read_csv(path, nrows=50_000)
        _check_cancel(should_cancel)
        result = {
            "resource": resource.name,
            "rows_sampled": len(frame),
            "columns": [{"name": str(column), "dtype": str(frame[column].dtype), "nulls": int(frame[column].isna().sum())} for column in frame.columns],
            "sample": frame.head(8).fillna("").to_dict(orient="records"),
        }
    elif invocation.tool.name == "duckdb_query_csv":
        query = (args.query or "").strip()
        if not re.match(r"^(select|with)\b", query, flags=re.IGNORECASE) or ";" in query:
            raise ValueError("A consulta DuckDB deve ser somente SELECT ou WITH, sem ponto e vírgula.")
        with duckdb.connect(":memory:") as connection:
            _check_cancel(should_cancel)
            connection.execute("CREATE VIEW source AS SELECT * FROM read_csv_auto(?)", [str(path)])
            rows = connection.execute(f"SELECT * FROM ({query}) AS safe_query LIMIT 200").fetchdf()
        _check_cancel(should_cancel)
        result = {"resource": resource.name, "rows": rows.fillna("").to_dict(orient="records"), "count": len(rows)}
    else:
        raise ValueError("Tool não reconhecida.")

    return result


def execute(invocation: ToolInvocation, should_cancel=None) -> dict:
    if invocation.status == 'completed':
        return invocation.result
    if invocation.status != 'approved':
        raise PermissionError('Tool execution requires an approved invocation.')
    started = perf_counter()
    failure = None
    try:
        _check_cancel(should_cancel)
        validate_arguments(invocation.arguments, function_schema(invocation.tool))
        if invocation.tool.name == 'calculator':
            from .calculator import calculate
            result = calculate(invocation.arguments['expression'])
        elif invocation.tool.name == 'python_execute':
            from .python_executor import execute_python
            result = execute_python(invocation.arguments['code'], invocation.arguments.get('timeout_seconds', 5), should_cancel)
            if result.get('cancelled'):
                raise ToolCancelledError(result['error'])
        else:
            result = _resource_result(invocation, should_cancel)
        _check_cancel(should_cancel)
        invocation.status = 'failed' if result.get('error') else 'completed'
    except Exception as exc:
        failure = exc
        invocation.status = 'cancelled' if isinstance(exc, ToolCancelledError) else 'failed'
        result = {'error': str(exc)}
    result['duration_ms'] = round((perf_counter() - started) * 1000, 2)
    invocation.result = result
    invocation.completed_at = timezone.now()
    invocation.save(update_fields=["status", "result", "completed_at"])
    AuditEvent.objects.create(project=invocation.project, event_type='tool_' + invocation.status, payload={"invocation_id": invocation.id, "tool": invocation.tool.name, 'duration_ms': result['duration_ms']})
    if failure:
        raise failure
    return result
