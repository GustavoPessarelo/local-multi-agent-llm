"""Formatting and parsing only: this module never executes a function."""
import json
import re
from copy import deepcopy
from uuid import uuid4

from jsonschema import validators
from referencing import Registry


class StructuredOutputError(ValueError):
    pass


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


DECODER = json.JSONDecoder(object_pairs_hook=_unique_object, parse_constant=_invalid_constant)


def validate_arguments(arguments, schema):
    """Validate without fetching external schemas or executing any function."""
    try:
        json.dumps(arguments, allow_nan=False)
        validator = validators.validator_for(schema)
        validator.check_schema(schema)
        validator(schema, registry=Registry()).validate(arguments)
    except Exception as exc:
        raise ValueError(f"Function arguments failed JSON Schema validation: {exc}") from exc


def validate_request(messages, tools, choice):
    names = []
    for tool in tools:
        fn = tool.get("function", {})
        if not isinstance(fn, dict) or tool.get("type") != "function" or not isinstance(fn.get("name"), str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", fn["name"]):
            raise ValueError("Tools require a function with a valid name.")
        if not isinstance(fn.get("parameters", {}), dict):
            raise ValueError("Function parameters must be a JSON Schema object.")
        names.append(fn["name"])
    if len(set(names)) != len(names):
        raise ValueError("Function names must be unique.")
    if isinstance(choice, dict):
        if choice.get("type") != "function" or not isinstance(choice.get("function"), dict) or choice["function"].get("name") not in names:
            raise ValueError("tool_choice must select an available function.")
    elif choice not in ("auto", "none", "required"):
        raise ValueError("Unsupported tool_choice.")
    if not tools and choice not in ("auto", "none"):
        raise ValueError("tool_choice requires tools.")
    pending, seen = set(), set()
    for message in messages:
        role = message["role"]
        if role == "tool":
            if message.get("tool_calls"):
                raise ValueError("Tool result messages cannot contain tool_calls.")
            call_id = message.get("tool_call_id")
            if call_id not in pending or not isinstance(message.get("content"), str):
                raise ValueError("Tool results must match an unresolved tool_call_id and contain text.")
            pending.remove(call_id)
            continue
        if pending:
            raise ValueError("Return all tool results before continuing the conversation.")
        calls = message.get("tool_calls") or []
        if calls and role != "assistant":
            raise ValueError("Only assistant messages may contain tool_calls.")
        if message.get("tool_call_id"):
            raise ValueError("Only tool messages may contain tool_call_id.")
        if message.get("content") is None and not (role == "assistant" and calls):
            raise ValueError("Nullable content requires assistant tool_calls.")
        for call in calls:
            if not isinstance(call, dict):
                raise ValueError("Expected a function call object.")
            if (call.get("type") != "function" or not isinstance(call.get("function"), dict)
                    or not isinstance(call["function"].get("arguments"), str)):
                raise ValueError("Assistant tool_calls require function arguments as a JSON string.")
            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id or call_id in seen:
                raise ValueError("Tool call IDs must be nonempty and unique.")
            validate_call(call)
            pending.add(call_id)
            seen.add(call_id)
    if pending:
        raise ValueError("Missing tool results.")


def validate_call(call):
    if not isinstance(call, dict) or call.get("type", "function") != "function":
        raise ValueError("Expected a function call.")
    fn = call.get("function", call)
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
        raise ValueError("Function name is required.")
    args = fn.get("arguments")
    if isinstance(args, str):
        args = DECODER.decode(args)
    if not isinstance(args, dict):
        raise ValueError("Function arguments must be a complete JSON object.")
    return fn["name"], args


def tokenizer_for(target):
    return getattr(target, "tokenizer", None) or getattr(getattr(target, "entry", None), "tokenizer", None)


def mode_for(target):
    tokenizer = tokenizer_for(target)
    if tokenizer:
        try:
            template = tokenizer.get_chat_template(tools=[{"type": "function", "function": {"name": "probe"}}])
        except ValueError:
            return "json_envelope"
        if "<tool_call>" in template and "tools" in template:
            return "qwen_tool_call"
    return "json_envelope"


def encode(target, messages, tools, choice, constrained=False):
    mode = ('json_decision' if tools and choice != 'none' else 'text') if constrained else mode_for(target)
    messages = deepcopy(messages)
    for message in messages:
        if message["role"] == "developer":
            message["role"] = "system"
    instruction = ""
    if mode == "qwen_tool_call":
        for message in messages:
            for call in message.get("tool_calls", []):
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
    elif mode != 'text':
        instruction = ('Respond only with one JSON object: {"type":"tool_calls","tool_calls":'
                       '[{"name":"function_name","arguments":{}}]} or '
                       '{"type":"final","content":"your substantive answer"}. '
                       'After requesting tools, stop and wait for their actual results. Never invent tool results. '
                       'Available functions (JSON Schema): ' + json.dumps(tools) + '. ')
        for message in messages:
            if message["role"] == "tool":
                message["content"] = json.dumps({"tool_call_id": message["tool_call_id"], "result": message["content"]})
                message["role"] = "user"
            elif message.get("tool_calls"):
                message["content"] = json.dumps({"type": "tool_calls", "content": message.get("content"),
                                                  "tool_calls": message["tool_calls"]})
                message.pop('tool_calls', None)
    if mode == 'text':
        instruction = 'Tools are disabled. Answer the assigned task directly in ordinary text. Never output tool-call JSON or tool tags.'
        # The tokenizer's real template still renders historical tool pairs.
        if tokenizer_for(target):
            for message in messages:
                for call in message.get('tool_calls', []):
                    call['function']['arguments'] = json.loads(call['function']['arguments'])
    instruction += (('Do not call any function. Give your substantive final answer as ordinary assistant text using the actual tool results.'
                     if mode in ('qwen_tool_call', 'text') else 'Do not call any function. Return only {"type":"final","content":"your substantive answer using the actual tool results"}.') if choice == "none" else
                    "You must call " + choice["function"]["name"] + "." if isinstance(choice, dict) else
                    "You must call at least one available function." if choice == "required" else "")
    if instruction:
        if mode == 'json_decision':
            instruction += ' Keep the decision compact. Delegated tasks should be brief; original input is already shared. Use final only when you can answer or have exhausted useful authorized actions.'
        messages.insert(0, {"role": "system", "content": instruction})
    if mode == "qwen_tool_call":
        prompt = tokenizer_for(target).apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=True)
    else:
        prompt = target.encode(messages)
    return prompt, mode


def decision_schema(tools, choice='auto'):
    alternatives = []
    for tool in tools:
        function = tool['function']
        if isinstance(choice, dict) and function['name'] != choice['function']['name']:
            continue
        alternatives.append({'type': 'object', 'properties': {
            'name': {'type': 'string', 'enum': [function['name']]},
            'arguments': deepcopy(function.get('parameters', {'type': 'object'}))},
            'required': ['name', 'arguments'], 'additionalProperties': False})
    decisions = []
    if alternatives and choice != 'none':
        decisions.append({'type': 'object', 'properties': {'type': {'type': 'string', 'enum': ['tool_calls']},
            'tool_calls': {'type': 'array', 'minItems': 1, 'maxItems': 8,
                          'items': {'anyOf': alternatives}}},
            'required': ['type', 'tool_calls'], 'additionalProperties': False})
    if choice not in ('required',) and not isinstance(choice, dict):
        decisions.append({'type': 'object', 'properties': {'type': {'type': 'string', 'enum': ['final']},
            'content': {'type': 'string', 'minLength': 1, 'maxLength': 1024}},
            'required': ['type', 'content'], 'additionalProperties': False})
    if not decisions:
        raise ValueError('No structured decisions are available.')
    return {'anyOf': decisions}


def contains_tool_syntax(text):
    return bool(re.search(r'<\/?tool_call|"(?:tool_calls|tool_call_id)"\s*:|\bcall_agent\s*\(', text)
                or (re.search(r'"arguments"\s*:', text) and re.search(r'"(?:name|function)"\s*:', text)))


def parse(text, finish, mode, tools, choice):
    """Accept a complete fallback call envelope; discard any premature answer."""
    try:
        if finish not in {"stop", "length"}:
            raise ValueError(f"Structured generation ended with {finish}; no calls are executable.")
        content, calls = None, []
        if mode == 'text':
            if finish != 'stop' or not text.strip() or contains_tool_syntax(text):
                raise ValueError('Incomplete direct answer or textual tool call; no calls were executed.')
            return {'role': 'assistant', 'content': text.strip()}, 'stop'
        if mode == "qwen_tool_call":
            if "<tool_call" in text or "</tool_call" in text:
                parts = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
                remainder = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
                if not parts or "<tool_call" in remainder or "</tool_call" in remainder:
                    raise ValueError("Incomplete native tool call.")
                calls = [DECODER.decode(part) for part in parts]
                content = remainder or None
            else:
                if finish != "stop":
                    raise ValueError(f"Structured generation ended with {finish}; no calls are executable.")
                content = text.strip()
        else:
            # Some instruct models wrap a JSON response in a single code fence.
            # Accept only a fence enclosing the entire envelope, never prose extraction.
            fenced = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n```\s*", text, re.S)
            source = (fenced.group(1) if fenced else text).lstrip()
            # With tools explicitly disabled, ordinary assistant text is an
            # unambiguous final answer. Never reinterpret broken JSON or tool
            # syntax as text, and never allow a length-limited final answer.
            if (choice == "none" and finish == "stop" and source.strip()
                    and not contains_tool_syntax(source)
                    and not source.startswith(("{", "[", "`", "<"))
                    and not re.search(r'"(?:tool_calls|tool_call_id)"\s*:', source)
                    and "<tool_call" not in source and "</tool_call" not in source):
                return {"role": "assistant", "content": source.strip()}, "stop"
            envelope, end = DECODER.raw_decode(source)
            if mode == 'json_decision':
                validate_arguments(envelope, decision_schema(tools, choice))
            # Native non-streaming servers cannot be interrupted at a parsed
            # JSON boundary. Only a complete tool envelope may ignore its tail;
            # final answers still require exactly one complete response.
            is_call = isinstance(envelope, dict) and envelope.get("type") == "tool_calls"
            if not is_call and (source[end:].strip() or finish != "stop"):
                raise ValueError("Incomplete final answer or trailing structured output.")
            if envelope.get("type") == "final" and isinstance(envelope.get("content"), str):
                content = envelope["content"]
            elif envelope.get("type") == "tool_calls" and isinstance(envelope.get("tool_calls"), list):
                calls = envelope["tool_calls"]
                if not calls:
                    raise ValueError("Empty tool_calls.")
            else:
                raise ValueError("Expected final or tool_calls JSON envelope.")
        normalized = []
        for call in calls:
            name, args = validate_call(call)
            if name not in {t["function"]["name"] for t in tools} or choice == "none":
                raise ValueError(f"Model requested unavailable function {name!r}; available: {[t['function']['name'] for t in tools]}.")
            if isinstance(choice, dict) and name != choice["function"]["name"]:
                raise ValueError("Model did not honor the selected function.")
            definition = next(t["function"] for t in tools if t["function"]["name"] == name)
            validate_arguments(args, definition.get("parameters", {}))
            normalized.append({"id": "call_" + uuid4().hex, "type": "function", "function": {
                "name": name, "arguments": json.dumps(args, ensure_ascii=False, allow_nan=False)}})
        if not normalized and (choice == "required" or isinstance(choice, dict)):
            raise ValueError("Model did not produce the required function call.")
        if not normalized and not content:
            raise ValueError("Empty structured answer.")
        if not normalized and contains_tool_syntax(content):
            raise ValueError('Tool-call syntax cannot be published as a final textual answer.')
        message = {"role": "assistant", "content": content}
        if normalized:
            message["tool_calls"] = normalized
        return message, "tool_calls" if normalized else "stop"
    except (ValueError, TypeError, AttributeError, KeyError) as exc:
        raise StructuredOutputError(str(exc)) from exc


def complete_tool_output(text, mode, tools, choice):
    """Stop only at a complete, schema-valid tool boundary; retain its delimiter."""
    if mode == 'qwen_tool_call' and not text.rstrip().endswith('</tool_call>'):
        return False
    if mode == 'json_envelope' and not text.rstrip().endswith(('}', '```')):
        return False
    try:
        return parse(text, 'stop', mode, tools, choice)[1] == 'tool_calls'
    except StructuredOutputError:
        return False


def complete_decision(text, tools, choice):
    if not text.rstrip().endswith('}'):
        return False
    try:
        # Full schema validation catches unsupported keywords not enforced by
        # a particular grammar engine. Parsing remains the execution boundary.
        value, end = DECODER.raw_decode(text.lstrip())
        if text.lstrip()[end:].strip():
            return False
        validate_arguments(value, decision_schema(tools, choice))
        parse(text, 'stop', 'json_decision', tools, choice)
        return True
    except (ValueError, TypeError, KeyError):
        return False
