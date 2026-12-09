"""Small function registry. Execution permissions are supplied by the session."""
import json
from dataclasses import dataclass

from jsonschema import validators
from referencing import Registry


def parse_arguments(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate argument key: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"Invalid JSON number: {value}")

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def validate_arguments(arguments, schema):
    if not isinstance(arguments, dict):
        raise ValueError("Function arguments must be an object.")
    json.dumps(arguments, allow_nan=False)
    validator = validators.validator_for(schema)
    validator.check_schema(schema)
    validator(schema, registry=Registry()).validate(arguments)


def function_schema(definition):
    schema = definition.input_schema
    if "type" in schema or "properties" in schema or "$ref" in schema:
        return schema
    # Existing resource tools use the original name -> JSON type shorthand.
    return {"type": "object", "properties": {name: {"type": kind} for name, kind in schema.items()},
            "required": list(schema), "additionalProperties": False}


@dataclass
class Function:
    name: str
    description: str
    parameters: dict
    handler: object


class ToolRegistry:
    def __init__(self):
        self.functions = {}

    def register(self, name, description, parameters, handler):
        self.functions[name] = Function(name, description, parameters, handler)

    def definitions(self):
        return [{"type": "function", "function": {"name": f.name, "description": f.description,
                "parameters": f.parameters}} for f in self.functions.values()]

    def execute(self, name, arguments, call_id):
        if name not in self.functions:
            raise ValueError(f"Function {name!r} is not enabled for this agent.")
        function = self.functions[name]
        validate_arguments(arguments, function.parameters)
        return function.handler(arguments, call_id)
