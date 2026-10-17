"""Experimental, pure request conversion; deliberately disconnected from HTTP.

This is preparation for a stateless text/function subset of Responses. It does
not implement Responses output/SSE, native template tool parsing or tool execution.
The normal Mac template must keep rejecting tools until that path is qualified.
Reference: https://developers.openai.com/api/docs/guides/migrate-to-responses
"""

from typing import Any

from api_requests import check_openai, items, need, obj, parse

type Record = dict[str, Any]
FIELDS = frozenset(
    ("input", "instructions", "model", "max_output_tokens", "temperature", "top_p", "stream", "store", "tools")
)


def only(fields: Record, accepted: set[str] | frozenset[str], label: str) -> None:
    unknown = set(fields) - accepted
    need(not unknown, f"{label}: unsupported fields {', '.join(sorted(map(str, unknown)))}")


def text(value: object, label: str) -> str:
    need(isinstance(value, str), f"{label} must be a string")
    return str(value)


def nonempty(value: object, label: str) -> str:
    result = text(value, label)
    need(bool(result.strip()), f"{label} must not be empty")
    return result


def content(value: object, role: str) -> str:
    if isinstance(value, str):
        return value
    parts = items(value, "input.content", required=True)
    result = []
    for part in parts:
        fields = obj(part, "input.content part")
        only(fields, {"type", "text"}, "input.content part")
        kind = fields.get("type")
        need(
            kind == "input_text" or role == "assistant" and kind == "output_text", "Only text input parts are prepared"
        )
        result.append(text(fields.get("text"), "input.content.text"))
    return "".join(result)


def message(fields: Record) -> Record:
    only(fields, {"type", "role", "content"}, "input message")
    role = fields.get("role")
    need(role in ("user", "assistant", "system", "developer"), "Unsupported input message role")
    return {"role": role, "content": content(fields.get("content"), str(role))}


def function_call(fields: Record, calls: set[str]) -> Record:
    only(fields, {"type", "call_id", "name", "arguments"}, "function_call")
    identity = nonempty(fields.get("call_id"), "function_call.call_id")
    need(len(identity) <= 64 and identity not in calls, "Duplicate or oversized function call_id")
    name = nonempty(fields.get("name"), "function_call.name")
    arguments = nonempty(fields.get("arguments"), "function_call.arguments")
    obj(parse(arguments.encode("utf-8")), "function_call.arguments JSON")
    calls.add(identity)
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": identity, "type": "function", "function": {"name": name, "arguments": arguments}}],
    }


def input_messages(value: object) -> list[Record]:
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    inputs = items(value, "input", required=True)
    need(bool(inputs), "input must not be empty")
    calls: set[str] = set()
    outputs: set[str] = set()
    messages = []
    for item in inputs:
        fields = obj(item, "input item")
        kind = fields.get("type", "message")
        if kind == "message":
            messages.append(message(fields))
        elif kind == "function_call":
            messages.append(function_call(fields, calls))
        elif kind == "function_call_output":
            only(fields, {"type", "call_id", "output"}, "function_call_output")
            identity = nonempty(fields.get("call_id"), "function_call_output.call_id")
            need(
                identity in calls and identity not in outputs, "Tool output needs one preceding matching function call"
            )
            outputs.add(identity)
            messages.append(
                {"role": "tool", "tool_call_id": identity, "content": text(fields.get("output"), "tool output")}
            )
        else:
            need(False, "Unsupported Responses input item type")
    return messages


def function_tools(value: object) -> list[Record]:
    result = []
    names: set[str] = set()
    for tool in items(value, "tools"):
        fields = obj(tool, "tool")
        only(fields, {"type", "name", "description", "parameters", "strict"}, "tool")
        need(fields.get("type") == "function", "Only custom function tools are prepared")
        need(fields.get("strict", False) is False, "Strict schema enforcement is not prepared")
        name = nonempty(fields.get("name"), "tool.name")
        need(name not in names, "Duplicate tool name")
        names.add(name)
        parameters = obj(fields.get("parameters", {}), "tool.parameters")
        function: Record = {"name": name, "parameters": parameters}
        if "description" in fields:
            function["description"] = text(fields["description"], "tool.description")
        result.append({"type": "function", "function": function})
    return result


def prepare_chat_request(value: object, *, experimental: bool = False) -> Record:
    need(experimental, "Responses request preparation is experimental and disabled by default")
    body = obj(value, "request")
    only(body, FIELDS, "Responses request")
    need(body.get("store", False) is False, "Stored Responses are not prepared; send store:false")
    messages = input_messages(body.get("input"))
    if body.get("instructions") is not None:
        messages.insert(0, {"role": "system", "content": text(body["instructions"], "instructions")})
    result: Record = {"messages": messages}
    for key in ("temperature", "top_p", "stream"):
        if key in body:
            result[key] = body[key]
    if "model" in body:
        result["model"] = nonempty(body["model"], "model")
    if "max_output_tokens" in body:
        limit = body["max_output_tokens"]
        need(type(limit) is int and limit > 0, "max_output_tokens must be a positive integer")
        result["max_tokens"] = limit
    if "tools" in body:
        result["tools"] = function_tools(body["tools"])
    check_openai(result)
    return result
