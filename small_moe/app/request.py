"""A request of the API or the chat box: checked, and written as the engine takes it."""
import catalog
import chat
import chat_ling
import engines
import tools

MAX_TOKENS = 1024
# what "reasoning_effort" means: the model can only think or not
EFFORTS = {"none": False, "minimal": False, "low": True, "medium": True, "high": True, "xhigh": True,
           "max": True}
TRY = {"cap": (0, 4), "read_cap": (0, 4), "tile_kb": (16, 512), "prefetch": (0, 4096), "guess": (-1, 4),
       "loaders": (1, 4), "exact": (0, 1)}
# the module that writes a model's chat text and reads its tool calls, by catalog "talk"
TALK = {"chat": chat, "chat_ling": chat_ling}


class Asked:
    """A checked request; `job` is set once it is handed to the engine."""

    def __init__(self, limit, fields, tool_list, inside=False, talk=chat, offered=(),
                 context=0):
        self.job, self.limit, self.fields = None, limit, fields
        self.context = context      # of the model that answers
        self.talk, self.tool_list = talk, offered       # the module the text was written with
        self.names = {t["function"]["name"] for t in tool_list}
        self.inside = inside        # the prompt ends inside a thought

    def full(self, done):
        """True if the answer ended because it may not be longer: the request's limit, or
        the engine's memory for a chat."""
        return done.get("n", 0) >= min(self.limit, self.context - done.get("prompt_n", 0))


def engine_try(value):
    """The API field "sme_try": engine knobs for measuring, checked like the engine does."""
    if not (isinstance(value, dict) and all(
            k in TRY and type(v) is int and TRY[k][0] <= v <= TRY[k][1] for k, v in value.items())):
        raise chat.BadChat("sme_try takes " + ", ".join("%s (%d to %d)" % (k, *r) for k, r in TRY.items())
                           + ", all whole numbers.")
    return value


def number_of(value, low, high, default, name, whole=False):
    if value is None:
        return default
    if type(value) not in ((int,) if whole else (int, float)) or not low <= value <= high:
        raise chat.BadChat("%s must be a number from %s to %s." % (name, low, high))
    return value


def thinking_of(body, setting):
    """(think, who decided) for a request: what it says wins over the model's switch."""
    said = wants_thinking(body, None)
    if said is None:
        return setting, "%s, setting" % ("on" if setting else "off")
    return said, "%s, asked" % ("on" if said else "off")


def wants_thinking(body, default):
    """What the request says about thinking; unknown values count as nothing said."""
    def effort(v):
        return EFFORTS.get(v) if isinstance(v, str) else None

    def switch(d, key):
        return d[key] if isinstance(d, dict) and type(d.get(key)) is bool else None

    reasoning = body.get("reasoning")
    for said in (effort(body.get("reasoning_effort")),
                 effort(reasoning.get("effort")) if isinstance(reasoning, dict) else None,
                 switch(reasoning, "enabled"),
                 switch(body.get("chat_template_kwargs"), "enable_thinking")):
        if said is not None:
            return said
    return default


def check(body, name, settings, context):
    """The request `body` for model `name`: (Asked, beginning, think).

    settings: Settings.get(). context: the longest chat. beginning: system text and tools if
    there are tools, else None. think: for the log. BadChat or BadTools if it cannot be taken.
    """
    model_spec, runtime = catalog.MODELS[name], engines.of(name)
    talk = TALK[model_spec["talk"]]       # kept until the answer is finished
    tool_list = tools.check(body.get("tools"))
    choice = body.get("tool_choice") or "auto"
    only = None
    if isinstance(choice, dict):
        f = choice.get("function")
        only = f.get("name") if isinstance(f, dict) else None
        if choice.get("type") != "function" or only not in [t["function"]["name"] for t in tool_list]:
            raise tools.BadTools("tool_choice names no tool of this request.")
    elif choice not in ("auto", "none", "required"):
        raise tools.BadTools("tool_choice must be auto, none, required or one function.")
    elif choice == "required" and not tool_list:
        raise tools.BadTools("tool_choice is required, but there are no tools.")
    if choice == "none":
        tool_list = []
    form = body.get("response_format") or {"type": "text"}
    if not isinstance(form, dict) or form.get("type") not in ("text", "json_schema"):
        raise tools.BadTools("response_format must be text or json_schema.")
    schema = None
    if form["type"] == "json_schema":
        if tool_list:
            raise tools.BadTools("Use tools or a json_schema, not both.")
        inner = form.get("json_schema")
        schema = inner.get("schema") if isinstance(inner, dict) else None
    thinking, think = thinking_of(body, settings["think"][name])
    text = talk.render(body.get("messages"), tool_list, thinking)
    usual = model_spec["sampling"]        # the maker's, when the request says nothing
    limit = body.get("max_completion_tokens")
    if limit is None:
        limit = body.get("max_tokens")
    default = MAX_TOKENS * 4 if thinking else MAX_TOKENS     # thoughts count too
    limit = min(number_of(limit, 1, 10 ** 6, default, "max_tokens", whole=True), context)
    stop = body.get("stop") or []
    stop = [stop] if isinstance(stop, str) else stop
    if not (isinstance(stop, list) and len(stop) <= 4
            and all(isinstance(t, str) and 0 < len(t) <= 100 for t in stop)):
        raise chat.BadChat("stop must be up to 4 short texts.")
    fields = {"text": text, "max": limit,
              "temp": number_of(body.get("temperature"), 0, 2, usual["temperature"], "temperature"),
              "top_k": number_of(body.get("top_k"), 0, 1000, usual["top_k"], "top_k", whole=True),
              "top_p": number_of(body.get("top_p"), 0, 1, usual["top_p"], "top_p"), "stop": stop}
    seed = number_of(body.get("seed"), 0, 2 ** 32 - 1, None, "seed", whole=True)
    if seed is not None:
        fields["seed"] = seed
    if "sme_try" in body:
        if not runtime.knobs:
            raise chat.BadChat("This model's engine does not take sme_try.")
        fields["try"] = engine_try(body["sme_try"])
    allowed = [t for t in tool_list if only in (None, t["function"]["name"])]
    # with "auto" the model writes freely; anything else holds it to a form
    if (form["type"] == "json_schema" or allowed and choice != "auto") and not runtime.forms:
        raise chat.BadChat("This model's engine cannot be held to a form (tool_choice, json_schema).")
    if form["type"] == "json_schema":
        fields["choices"] = talk.tools.choices_json(schema)
    elif allowed and choice != "auto":
        fields["choices"] = talk.tools.choices_calls(allowed)
    if thinking and "choices" in fields:
        # A form leaves no room for thoughts. The start stays as with thinking, so
        # that nothing is read again, and the thought is closed at once.
        fields["text"] += (talk.THOUGHT_END if text.endswith(talk.THOUGHT)
                           else talk.THOUGHT + talk.THOUGHT_END)
    head = talk.beginning(body["messages"], tool_list, thinking) if tool_list else None
    # the engine is told where system text and tools end: another chat with the same ones reads only its own words
    if tool_list or body["messages"][0]["role"] in ("system", "developer"):
        beginning = head or talk.beginning(body["messages"], tool_list, thinking)
        fields["mark"] = len(beginning.encode("utf-8", "replace"))
    asked = Asked(limit, fields, allowed, fields["text"].endswith(talk.THOUGHT), talk,
                  tool_list, context)
    return asked, head, think
