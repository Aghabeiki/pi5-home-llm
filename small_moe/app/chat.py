"""Gemma 4 chat text, as the template inside the GGUF writes it, with thinking on or off.

Text messages, tool calls and tool answers. No images or sound.
tests/test_app.py compares it with llama.cpp's /apply-template.
"""

import json

import tools

ROLES = ("system", "developer", "user", "assistant", "tool")


class BadChat(ValueError):
    pass


def parts(content):
    """The text pieces of a message: a string, or a list of text parts."""
    if content is None:
        return []
    if isinstance(content, str):
        return [content]
    if isinstance(content, list) and all(
            isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
            for p in content):
        return [p["text"] for p in content]
    raise BadChat("Only text messages are supported.")


def strip_thinking(text):
    out = "".join(p.split("<|channel>")[0] for p in text.split("<channel|>"))
    return out.strip()


def arguments(call):
    """(name, arguments as an object) of an earlier call of the assistant."""
    f = call.get("function") if isinstance(call, dict) else None
    if not (isinstance(f, dict) and isinstance(f.get("name"), str)):
        raise BadChat("A tool call has no function name.")
    args = f.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except (ValueError, RecursionError):
            raise BadChat("The arguments of a tool call are not JSON.")
    if args is not None and not isinstance(args, dict):
        raise BadChat("The arguments of a tool call must be an object.")
    return f["name"], args or {}


def check(messages):
    if not isinstance(messages, list) or not messages:
        raise BadChat("messages is missing.")
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise BadChat("Only system, user, assistant and tool messages are supported.")
        calls = m.get("tool_calls")
        if calls:
            if m["role"] != "assistant" or not isinstance(calls, list):
                raise BadChat("Only the assistant can have tool calls.")
            for c in calls:
                arguments(c)
        parts(m.get("content"))     # only text


def response(name, body):
    return "<|tool_response>response:%s{value:%s}<tool_response|>" % (name, tools.value(body))


THOUGHT, THOUGHT_END = "<|channel>thought\n", "<channel|>"
CHANNEL, CHANNEL_NAME = "<|channel>", "thought\n"      # opens a thought, and the name after it
PROMPT_OPENS_THOUGHT = False        # the model may open one anywhere in its answer
CALL = tools.CALL


def thoughts(message):
    """What the model thought before this message, if the program sent it back."""
    text = message.get("reasoning") or message.get("reasoning_content")
    return text if isinstance(text, str) else ""


def beginning(messages, tool_list, thinking=False):
    """The part of the prompt before the first message of the chat: system text and tools."""
    out = ["<bos>"]
    system = messages[0]["role"] in ("system", "developer")
    if system or tool_list or thinking:
        out.append("<|turn>system\n")
        if thinking:
            out.append("<|think|>\n")
        if system:
            content = messages[0].get("content")
            if isinstance(content, str):
                out.append(content.strip())
            else:
                out.extend(t.strip() + " " for t in parts(content))
        out.extend(tools.declaration(t) for t in tool_list)
        out.append("<turn|>\n")
    return "".join(out)


def finished(build):
    """For a render(): what cannot be handed to the engine is a BadChat."""
    def render(messages, tool_list=(), thinking=False):
        """The whole prompt, ready for the model's next answer."""
        try:
            check(messages)
            text = build(messages, tool_list, thinking)
        except RecursionError:
            raise BadChat("A value is nested too deeply.")
        # the engine's text ends at a zero byte, wherever in the chat or the tools it was
        if "\0" in text:
            raise BadChat("The text has a zero byte.")
        return text
    return render


@finished
def render(messages, tool_list, thinking):
    out = [beginning(messages, tool_list, thinking)]
    rest = messages[1:] if messages[0]["role"] in ("system", "developer") else messages
    previous = None         # role of the last message that was not a tool answer
    open_call = None        # "call" or "response" after the last message
    asked = max((i for i, m in enumerate(rest) if m["role"] == "user"), default=-1)
    for i, m in enumerate(rest):
        if m["role"] == "tool":
            continue
        open_call = None
        model = m["role"] == "assistant"
        if not (model and previous == "assistant"):
            out.append("<|turn>%s\n" % ("model" if model else m["role"]))
        # of the running tool round and of earlier calls, not of finished answers
        if thoughts(m) and (i > asked or m.get("tool_calls")):
            out.append(THOUGHT + thoughts(m) + "\n" + THOUGHT_END)
        calls = [(c.get("id"),) + arguments(c) for c in m.get("tool_calls") or []]
        for _, name, args in calls:
            out.append("<|tool_call>call:%s{%s}<tool_call|>" % (name, ",".join(
                "%s:%s" % (k, tools.value(v)) for k, v in tools.pairs(args))))
        answered = False
        if calls:
            open_call = "call"
            for follow in rest[i + 1:]:
                if follow["role"] != "tool":
                    break
                name = follow.get("name") or "unknown"
                for ident, called, _ in calls:
                    if ident == follow.get("tool_call_id"):
                        name = called
                out.append(response(name, "".join(parts(follow.get("content")))
                                    if follow.get("content") is not None else None))
                answered, open_call = True, "response"
        clean = strip_thinking if model else str.strip
        content = "".join(clean(t) for t in parts(m.get("content")))
        out.append(content)
        following = next((x["role"] for x in rest[i + 1:] if x["role"] != "tool"), None)
        if calls and not answered:
            out.append("<|tool_response>")
        elif not (model and following == "assistant") and not (
                answered and not content.strip() and following is None):
            out.append("<turn|>\n")
            # Text behind the tool answers closed the turn, so a new one starts. With thinking
            # on llama.cpp opens the thought without one; then E2B Mobile often ends at once
            # (13 of 84 answers, with a new turn 0 of 80).
            if answered:
                open_call = None
        previous = m["role"]
    if open_call is None:
        out.append("<|turn>model\n")
    elif open_call == "response" and thinking:
        out.append(THOUGHT)
    return "".join(out)
