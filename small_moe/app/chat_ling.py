"""Ling 3.0 chat text, as the template inside the GGUF writes it, and its tool calls.

The functions have the names and the meaning of those in chat.py and tools.py, so
that the app can take the module that fits the model: chat_ling.render() like
chat.render(), chat_ling.tools.parse_calls() like chat.tools.parse_calls().
Not a word that the model reads or writes is added, removed or changed.
tests/test_chat_ling.py compares it with llama.cpp's /apply-template.
"""

import json
import re
import types

import chat
import tools as _tools
from chat import BadChat, arguments, check, finished, parts, thoughts

ROLE_END = "<|role_end|>"
CHANNEL, CHANNEL_NAME = "<think>", ""       # opens a thought; no name follows it
THOUGHT, THOUGHT_END = "<think>", "</think>"
PROMPT_OPENS_THOUGHT = True         # behind the answer's start a mark is only text
CALL, CALL_END = "<tool_call>", "</tool_call>"

_SYSTEM = "<role>SYSTEM</role>"
_ANSWER = "<role>ASSISTANT</role>"
_TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
_TOOLS_TAIL = (
    "\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks "
    "the parameters required by the function, also point it out.\nIf you need to use a function, "
    "for each function call, output the function name and arguments within the following XML "
    "format:\n<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}"
    "</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n"
    "</tool_call>\n")


def _json(v):
    """The template's tojson."""
    return json.dumps(v, ensure_ascii=False)


def _content(message):
    """llama.cpp puts the text parts of a message together with line ends."""
    return "\n".join(parts(message.get("content")))


def _is_system(message):
    return message["role"] in ("system", "developer")


def _declaration(tool):
    """One tool as llama.cpp hands it to the template: these three keys, in this order."""
    f = tool["function"]
    return _json({"type": "function", "function": {
        "name": f["name"], "description": f.get("description") or "",
        "parameters": f.get("parameters", {})}})


def _said(messages):
    """True if the program's own system text switches thinking on or off."""
    system = _content(messages[0]) if _is_system(messages[0]) else ""
    return "detailed thinking on" in system or "detailed thinking off" in system


def beginning(messages, tool_list, thinking=False):
    """System text and tools, without the line about thinking that follows them: this
    part stays the same when thinking is switched, so it is not read again."""
    out = [_SYSTEM]
    if _is_system(messages[0]):
        out.append(_content(messages[0]))
        if tool_list or not _said(messages):
            out.append("\n")
    if tool_list:
        out.append(_TOOLS_HEAD)
        out.extend("\n" + _declaration(t) for t in tool_list)
        out.append(_TOOLS_TAIL)
    return "".join(out)


def _earlier_answer(message):
    """An answer the model gave before, with its thought (the template keeps them all)."""
    content, thought = _content(message), thoughts(message)
    if not thought and THOUGHT_END in content:      # a program sent both in one text
        thought = content.split(THOUGHT_END)[0].rstrip("\n").split(THOUGHT)[-1].lstrip("\n")
        content = content.split(THOUGHT_END)[-1].lstrip("\n")
    if thought:
        text = "%s\n%s%s%s%s" % (_ANSWER, THOUGHT, thought.strip("\n"), THOUGHT_END, content.lstrip("\n"))
    else:
        text = "%s\n%s%s%s" % (_ANSWER, THOUGHT, THOUGHT_END, content)
    out = [text]
    for i, call in enumerate(message.get("tool_calls") or []):
        name, args = arguments(call)
        if i or content:
            out.append("\n")
        out.append("%s%s\n" % (CALL, name))
        for key, v in args.items():
            out.append("<arg_key>%s</arg_key>\n<arg_value>%s</arg_value>"
                       % (key, v if isinstance(v, str) else _json(v)))
        out.append("\n" + CALL_END)
    out.append(ROLE_END)
    return "".join(out)


@finished
def render(messages, tool_list, thinking):
    out = [beginning(messages, tool_list)]
    if not _said(messages):
        out.append("detailed thinking " + ("on" if thinking else "off"))
    out.append(ROLE_END)
    for i, m in enumerate(messages):
        role = m["role"]
        if role == "user":
            out.append("<role>HUMAN</role>" + _content(m) + ROLE_END)
        elif role == "assistant":
            out.append(_earlier_answer(m))
        elif role == "tool":
            if not i or messages[i - 1]["role"] != "tool":
                out.append("<role>OBSERVATION</role>")
            out.append("\n<tool_response>\n%s\n</tool_response>" % _content(m))
            if i + 1 == len(messages) or messages[i + 1]["role"] != "tool":
                out.append(ROLE_END)
        elif i:                                     # a later system text; the first is above
            out.append(_SYSTEM + _content(m) + ROLE_END)
    out.append("%s\n%s%s" % (_ANSWER, THOUGHT, "" if thinking else THOUGHT_END))
    return "".join(out)


# ---- forced calls ----

def _literal(v):
    return v if isinstance(v, str) else _json(v)


# A string is written as it is; in a list, as JSON so that the list can be read back.
_WRITTEN = _tools.Written("", _literal, "raw", _tools.Written('"', _json, "string"))


@_tools.not_too_deep
def _template(function):
    """One call as a template for the engine."""
    start = "%s%s\n" % (CALL, function["name"])
    schema = function.get("parameters")
    if not (isinstance(schema, dict) and schema.get("properties")):
        return [{"text": start + CALL_END}]
    close, end = "</arg_value>\n", "\n" + CALL_END
    out = _tools._object(schema, start, "</arg_value>" + end,
                         lambda k: "<arg_key>%s</arg_key>\n<arg_value>" % k,
                         _WRITTEN, function["name"], close)
    if not schema.get("required"):      # no field at all: no value to close
        last, jump = len(out) - 1, out[1]["jump"]
        out[last]["next"] = [last + 2]
        jump[jump.index(last)] = last + 1
        out.append({"text": CALL_END})
    return out


def choices_calls(tool_list):
    if len(tool_list) > _tools.TEMPLATES:
        raise _tools.TooComplex("Too many tools for the forced form.")
    return [_template(t["function"]) for t in tool_list]


# ---- reading calls ----

_HEAD = re.compile(r"<tool_call>([A-Za-z0-9_.-]+)\s*")
_ARG = re.compile(r"<arg_key>((?:(?!</?arg_).)*)</arg_key>\s*<arg_value>((?:(?!</arg_value>).)*)</arg_value>\s*",
                  re.DOTALL)
_JSON_TYPES = {bool: ("boolean",), int: ("integer", "number"), float: ("number",),
               list: ("array",), dict: ("object",), type(None): ("null",)}


def _types(schema, defs, depth=0):
    """The type names a schema allows; empty if it does not say. defs: what "$ref" names."""
    if not isinstance(schema, dict) or depth > 4:
        return set()
    ref = schema.get("$ref")
    if isinstance(ref, str):
        return _types(defs.get(ref.rsplit("/", 1)[-1]), defs, depth + 1)
    t = schema.get("type")
    out = {t} if isinstance(t, str) else {x for x in t if isinstance(x, str)} if isinstance(t, list) else set()
    for word in ("anyOf", "oneOf"):
        for form in schema.get(word) if isinstance(schema.get(word), list) else []:
            out |= _types(form, defs, depth + 1)
    if not out:
        values = schema.get("enum") or ([schema["const"]] if "const" in schema else [])
        if isinstance(values, list):
            out = {"string" if isinstance(v, str) else _JSON_TYPES.get(type(v), ("",))[0] for v in values}
    return out


def _value(text, schema, defs):
    """What the value between the marks means. What is no JSON stays the text it is."""
    types_ = _types(schema, defs)
    if types_ == {"string"}:
        return text

    def no_constant(word):
        raise ValueError(word)          # NaN and Infinity are no JSON

    try:
        v = json.loads(text, parse_constant=no_constant)
    except (ValueError, RecursionError):
        return text
    if "string" in types_ and not types_ & set(_JSON_TYPES.get(type(v), ())):
        return text
    return v


def _schemas(tool_list):
    """Per tool name: the schemas of its fields, and the ones they name by "$ref"."""
    out = {}
    for t in tool_list or ():
        f = t["function"]
        parameters = f.get("parameters") or {}
        found = [parameters.get(k) for k in ("properties", "$defs", "definitions")]
        properties, defs, older = [x if isinstance(x, dict) else {} for x in found]
        out[f["name"]] = properties, {**older, **defs}
    return out


def _call(text, at, schemas):
    """(name, arguments, end) of the call at text[at], None if it cannot be read."""
    m = _HEAD.match(text, at)
    if not m:
        return None
    name, end, args = m.group(1), m.end(), {}
    properties, defs = schemas.get(name, ({}, {}))
    while True:
        a = _ARG.match(text, end)
        if not a:
            break
        key = a.group(1)
        args[key] = _value(a.group(2), properties.get(key), defs)
        end = a.end()
    return (name, args, end + len(CALL_END)) if text.startswith(CALL_END, end) else None


def parse_calls(text, tool_list=None):
    """(plain text, [(name, arguments)]). What cannot be read stays text.

    tool_list: the tools of the request; their schemas say which values are strings.
    """
    schemas = _schemas(tool_list)
    plain, calls = _tools.find_calls(text, CALL, lambda s, at: _call(s, at, schemas))
    if calls:           # the line ends between and after calls are not an answer
        plain = [p for p in plain if p.strip()]
    return "".join(plain), calls


tools = types.SimpleNamespace(choices_calls=choices_calls, choices_json=_tools.choices_json,
                              parse_calls=parse_calls)
