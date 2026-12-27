"""Tool calls and JSON answers in Gemma's chat format.

declaration() and value() write what the template inside the GGUF writes.
choices_*() turn schemas into the engine's "choices": a list of allowed
templates, one per tool, each a list of {"text"}, {"one_of"}, {"int"},
{"string"} and {"jump"} parts. A part goes on at the parts named in its "next"
(numbers inside the template, the number of parts is the end), else at the one
after it. The exact format is in ENGINE.md, "Round 3".
parse_calls() reads the model's calls back.
"""
import json
import re

Q = '<|"|>'                 # Gemma's quote sign, one special word
CALL, CALL_END = "<|tool_call>", "<tool_call|>"
NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
STRING_WORDS = 32           # longest free text value
BIG = 1000000               # range of a number without one
TEMPLATES = 256             # most templates in one request (the engine's limit)
PARTS = 1024                # most parts in a template (the engine's limit)
NAMES = 4096                # most names in a "one_of" (the engine's limit)
ENTRIES = 4                 # most entries of a list of allowed values
STANDARD = ("description", "type", "properties", "required", "nullable")


class BadTools(ValueError):
    pass


class TooComplex(BadTools):
    """A schema that cannot be written as choices."""


def pairs(d):
    """Sorted as the template sorts keys: without regard to case."""
    return sorted(d.items(), key=lambda kv: kv[0].lower())


def value(v, quote_keys=False):
    """format_argument of the template."""
    if v is None:
        return "null"
    if isinstance(v, str):
        return Q + v + Q
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, dict):
        return "{%s}" % ",".join("%s:%s" % (Q + k + Q if quote_keys else k, value(x, quote_keys))
                                 for k, x in pairs(v))
    if isinstance(v, list):
        return "[%s]" % ",".join(value(x, quote_keys) for x in v)
    return str(v)


def kind(schema):
    t = schema.get("type")
    return t.upper() if isinstance(t, str) else ""


def _parameters(properties, filtered=False):
    out = []
    for key, v in pairs(properties):
        if filtered and key in STANDARD:
            continue
        if not isinstance(v, dict):
            raise BadTools("A tool parameter is not an object.")
        inner = []
        if v.get("description"):
            inner.append("description:" + Q + str(v["description"]) + Q)
        if kind(v) == "STRING" and v.get("enum"):
            inner.append("enum:" + value(v["enum"], True))
        items = v.get("items")
        if kind(v) == "ARRAY" and isinstance(items, dict) and items:
            found = []
            for k, x in pairs(items):
                if x is None:
                    continue
                if k == "properties":
                    found.append("properties:{%s}" % (_parameters(x) if isinstance(x, dict) else ""))
                elif k == "required":
                    found.append("required:[%s]" % ",".join(Q + str(r) + Q for r in x))
                elif k == "type":
                    upper = x.upper() if isinstance(x, str) else [str(t).upper() for t in x]
                    found.append("type:" + value(upper, True))
                else:
                    found.append("%s:%s" % (k, value(x, True)))
            inner.append("items:{%s}" % ",".join(found))
        if v.get("nullable"):
            inner.append("nullable:true")
        if kind(v) == "OBJECT":
            sub = v.get("properties")
            if isinstance(sub, dict):
                inner.append("properties:{%s}" % _parameters(sub))
            else:
                inner.append("properties:{%s}" % _parameters(v, True))
            if v.get("required"):
                inner.append("required:[%s]" % ",".join(Q + str(r) + Q for r in v["required"]))
        inner.append("type:" + Q + kind(v) + Q)
        out.append("%s:{%s}" % (key, ",".join(inner)))
    return ",".join(out)


def declaration(tool):
    f = tool["function"]
    out = "declaration:%s{description:%s%s%s" % (f["name"], Q, f.get("description") or "", Q)
    p = f.get("parameters")
    if p:
        out += ",parameters:{"
        if p.get("properties"):
            out += "properties:{%s}," % _parameters(p["properties"])
        if p.get("required"):
            out += "required:[%s]," % ",".join(Q + str(r) + Q for r in p["required"])
        if p.get("type"):
            out += "type:%s%s%s}" % (Q, str(p["type"]).upper(), Q)
    return "<|tool>" + (out + "}").strip() + "<tool|>"


def check(tools):
    """The list of the request, checked; [] if there is none."""
    if not tools:
        return []
    if not isinstance(tools, list) or len(tools) > 128:
        raise BadTools("tools must be a list of at most 128.")
    for t in tools:
        f = t.get("function") if isinstance(t, dict) else None
        if not (isinstance(f, dict) and t.get("type") == "function"
                and isinstance(f.get("name"), str) and NAME.fullmatch(f["name"])):
            raise BadTools("Every tool needs type \"function\" and a simple name.")
        p = f.get("parameters")
        if p is not None and not (isinstance(p, dict) and isinstance(p.get("properties", {}), dict)
                                  and isinstance(p.get("required", []), list)):
            raise BadTools("The parameters of %s are not a schema." % f["name"])
    return tools


# ---- schemas -> choices ----

def _value_parts(schema, quote, literal, where):
    """Parts that produce one value. quote: the text around strings; literal(v): a fixed value.

    "next" and "jump" numbers count from the first of these parts.
    """
    if not isinstance(schema, dict):
        raise TooComplex("%s: not a schema." % where)
    for word in ("allOf", "$ref", "pattern"):
        if word in schema:
            raise TooComplex("%s: \"%s\" is not supported." % (where, word))
    for word in ("anyOf", "oneOf"):     # one of several forms: a jump to each
        if word in schema:
            return _either(schema[word], quote, literal, where)
    if "const" in schema:
        return [{"text": literal(schema["const"])}]
    if "enum" in schema:
        values = schema["enum"]
        if not (isinstance(values, list) and 0 < len(values) <= NAMES
                and all(isinstance(v, (str, int, float, bool)) for v in values)):
            raise TooComplex("%s: enum must list simple values." % where)
        return [{"one_of": [literal(v) for v in values]}]
    t = schema.get("type")
    if t == "string":
        most = schema.get("maxLength")
        words = max(1, min(STRING_WORDS, most)) if type(most) is int else STRING_WORDS
        return [{"text": quote}, {"string": words}, {"text": quote}]
    if t == "boolean":
        return [{"one_of": ["true", "false"]}]
    if t in ("integer", "number"):
        low, high = schema.get("minimum", -BIG), schema.get("maximum", BIG)
        if not all(type(v) in (int, float) and -10 ** 12 <= v <= 10 ** 12 for v in (low, high)):
            raise TooComplex("%s: wrong range." % where)
        low, high = -int(-low // 1), int(high // 1)     # inwards to whole numbers
        if low > high:
            raise TooComplex("%s: empty range." % where)
        parts = [{"int": [low, high]}]
        if t == "number":       # at most one decimal
            parts.append({"one_of": [""] + [".%d" % i for i in range(1, 10)]})
        return parts
    items = schema.get("items")
    if t == "array" and isinstance(items, dict) and items.get("type") != "array":
        if "enum" in items and not {"anyOf", "oneOf", "const"} & set(items):
            return _list_parts(schema, _value_parts(items, quote, literal, where)[0], where)
        # any other list: exactly one entry
        return [{"text": "["}] + _shift(_value_parts(items, quote, literal, where), 1) + [{"text": "]"}]
    raise TooComplex("%s: type %s is not supported." % (where, json.dumps(t)))


def _either(forms, quote, literal, where):
    if not (isinstance(forms, list) and 0 < len(forms) <= 8):
        raise TooComplex("%s: anyOf must list up to 8 forms." % where)
    forms = [_value_parts(f, quote, literal, where) for f in forms]
    total = 1 + sum(len(f) for f in forms)
    starts, out = [], []
    for form in forms:
        base, end = 1 + len(out), len(form)
        starts.append(base)
        for i, p in enumerate(_shift(form, base)):
            for key in ("next", "jump"):        # its end is the end of all forms
                if key in p:
                    p[key] = [total if n == base + end else n for n in p[key]]
            if i == end - 1 and base + end != total:
                p.setdefault("next", [total])
            out.append(p)
    return [{"jump": starts}] + out


def _shift(parts, by):
    """A copy of the parts, moved "by" places."""
    out = [dict(p) for p in parts]
    for p in out:
        for key in ("next", "jump"):
            if key in p:
                p[key] = [by + n for n in p[key]]
    return out


def _list_parts(schema, entry, where):
    """A list of 1 to ENTRIES allowed values: [v,v,v]."""
    low, high = schema.get("minItems", 1), schema.get("maxItems", ENTRIES)
    most = max(1, min(ENTRIES, high)) if type(high) is int else ENTRIES
    least = max(1, low) if type(low) is int else 1
    if least > most:
        raise TooComplex("%s: at most %d entries are supported." % (where, most))
    parts, close = [{"text": "["}], 2 * most
    for n in range(1, most + 1):
        value = dict(entry)         # at part 2n - 1
        if least <= n < most:
            value["next"] = [2 * n, close]
        elif n == most:
            value["next"] = [close]
        parts.append(value)
        if n < most:
            parts.append({"text": ","})
    return parts + [{"text": "]"}]


def _join(parts):
    """Put fixed texts that follow each other together (only without numbers to keep)."""
    if any("next" in p or "jump" in p for p in parts):
        return parts
    out = []
    for p in parts:
        if "text" in p and out and "text" in out[-1]:
            out[-1] = {"text": out[-1]["text"] + p["text"]}
        else:
            out.append(p)
    return out


def _object(schema, start, end, field, quote, literal, where, comma=",", order=pairs):
    """The one template of an object: every optional field may be left out.

    There are two chains of fields: "nothing written yet" and, after it, "one
    written" (with a comma first). After a field comes any later one up to the
    next required field, or the end if none is required any more.
    """
    if schema and (not isinstance(schema, dict) or schema.get("type", "object") != "object"):
        raise TooComplex("%s: must be an object." % where)
    properties = (schema or {}).get("properties") or {}
    required = (schema or {}).get("required") or []
    if not isinstance(properties, dict) or not all(isinstance(r, str) and r in properties for r in required):
        raise TooComplex("%s: a required field has no schema." % where)
    if not properties:
        return [{"text": start + end}]
    fields = []
    for key, sub in order(properties):
        value = _value_parts(sub, quote, literal, "%s.%s" % (where, key))
        fields.append((key in required, _join([{"text": field(key)}] + value)))       # [0] is the name
    count = len(fields)
    needed = [i for i, (must, _) in enumerate(fields) if must]
    first = needed[0] if needed else count - 1
    # (chain, field): all of chain 0, then all of chain 1, so every step goes forward
    places = [(0, i) for i in range(first + 1)] + [(1, i) for i in range(1, count)]
    at, position = {}, 2            # 0: start text, 1: jump
    for chain, i in places:
        at[chain, i] = position
        position += len(fields[i][1])
    last = position                 # the closing text

    def follow(i):
        """The fields that may come after field i (-1: at the start)."""
        later = [j for j in needed if j > i]
        chain = 0 if i < 0 else 1
        out = [at[chain, j] for j in range(i + 1, later[0] + 1 if later else count)]
        return out if later else out + [last]

    parts = [{"text": start}, {"jump": follow(-1)}]
    for chain, i in places:
        base = at[chain, i]
        segment = fields[i][1]          # the name, then the value's parts
        segment = [dict(segment[0])] + _shift(segment[1:], base + 1)
        if chain:
            segment[0] = {"text": comma + segment[0]["text"]}
        targets = follow(i)
        end_of_field = base + len(segment)
        if targets != [end_of_field]:
            for p in segment[:-1]:      # an "anyOf" form that ends before the others
                if end_of_field in p.get("next", ()):
                    p["next"] = sorted(set(p["next"]) - {end_of_field} | set(targets))
            segment[-1]["next"] = targets
        parts += segment
    parts.append({"text": end})
    if parts[1]["jump"] == [2] and not any("next" in p for p in parts):
        del parts[1]                # nothing to choose: no numbers to keep right
        parts = _join(parts)
    if len(parts) > PARTS:
        raise TooComplex("%s: too many fields." % where)
    return parts


def choices_calls(tools):
    if len(tools) > TEMPLATES:
        raise TooComplex("Too many tools for the forced form.")
    out = []
    for t in tools:
        f = t["function"]
        out.append(_object(f.get("parameters"), "%scall:%s{" % (CALL, f["name"]), "}" + CALL_END,
                           lambda k: k + ":", Q, value, f["name"]))
    return out


def choices_json(schema):
    def literal(v):
        return json.dumps(v, ensure_ascii=False)

    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise TooComplex("response_format: the schema must be an object.")
    # Spaced as JSON is usually written, and in the schema's own order: that is
    # what the model expects (without the space it wrote wrong numbers).
    return [_object(schema, "{", "}", lambda k: literal(k) + ": ", '"', literal, "response_format",
                    ", ", dict.items)]


# ---- checking a call the model wrote freely ----

def fits(v, schema, depth=0):
    """True if the value fits the simple parts of the schema."""
    if not isinstance(schema, dict) or depth > 8:
        return True
    for word in ("anyOf", "oneOf"):
        if isinstance(schema.get(word), list):
            return any(fits(v, s, depth + 1) for s in schema[word])
    if "const" in schema:
        return v == schema["const"]
    if isinstance(schema.get("enum"), list):
        return v in schema["enum"]
    t = schema.get("type")
    if t in ("integer", "number"):
        if type(v) not in ((int,) if t == "integer" else (int, float)):
            return False
        low, high = schema.get("minimum", v), schema.get("maximum", v)
        return not all(type(x) in (int, float) for x in (low, high)) or low <= v <= high
    if t == "string":
        return isinstance(v, str)
    if t == "boolean":
        return isinstance(v, bool)
    if t == "array":
        return isinstance(v, list) and all(fits(x, schema.get("items"), depth + 1) for x in v)
    if t == "object":
        properties = schema.get("properties")
        if not isinstance(v, dict):
            return False
        if not isinstance(properties, dict):
            return True
        return (all(k in v for k in schema.get("required") or []) and
                all(k in properties and fits(x, properties[k], depth + 1) for k, x in v.items()))
    return True


def valid(name, arguments, tools):
    for t in tools:
        f = t["function"]
        if f["name"] == name:
            schema = f.get("parameters")
            return fits(arguments, dict(schema, type="object")) if schema else not arguments
    return False


def mend(name, arguments, tools):
    """The arguments if they fit the tool, with what can safely be left out left out, else None.

    Only optional lists (Home Assistant's "domain", "device_class") lose their
    wrong entries. A list that would become empty is left out only if the call
    has a "name", or if its entries only repeated the "domain", so that an
    action never gets wider than what the model wrote.
    """
    if valid(name, arguments, tools):
        return arguments
    schema = next((t["function"].get("parameters") for t in tools if t["function"]["name"] == name), None)
    if not isinstance(schema, dict):
        return None
    properties, out = schema.get("properties") or {}, dict(arguments)
    emptied = []                    # the entries of the lists that are left out
    for key, v in arguments.items():
        s = properties.get(key)
        if (isinstance(s, dict) and s.get("type") == "array" and isinstance(v, list)
                and key not in (schema.get("required") or [])):
            kept = [x for x in v if fits(x, s.get("items"))]
            if kept:
                out[key] = kept
            else:
                del out[key]
                emptied += v
    domain = out.get("domain")
    if emptied and not (out.get("name") or isinstance(domain, list) and all(x in domain for x in emptied)):
        return None
    return out if valid(name, out, tools) else None


# ---- reading calls ----

_WORD = re.compile(r"[^,:{}\[\]<]+")
_NUMBER = re.compile(r"-?\d+(\.\d+)?([eE][+-]?\d+)?")
_SPACE = re.compile(r"\s*")
_JSON = json.JSONDecoder(strict=False)


def _json_text(s, i):
    """A string in normal quotes at s[i], as (text, end), or None. In long chats
    the model sometimes writes JSON's quotes instead of its own quote sign."""
    try:
        text, end = _JSON.raw_decode(s, i)
    except ValueError:
        return None
    end = _SPACE.match(s, end).end()
    return (text, end) if s[end:end + 1] in tuple(":,}]") else None


def _parse(s, i, escaped, depth=0):
    """One value at s[i]; returns (value, end). ValueError if there is none.

    escaped: strings were written in the engine's forced form, as JSON strings.
    """
    if depth > 8:
        raise ValueError("too deep")
    at = _SPACE.match(s, i).end()
    if s.startswith((Q, "{", "[", '"'), at):
        i = at
    if s.startswith('"', i):
        quoted = _json_text(s, i)
        if quoted:
            return quoted
    if s.startswith(Q, i):
        end = s.index(Q, i + len(Q))
        text = s[i + len(Q):end]
        if escaped:
            try:
                text = json.loads('"%s"' % text, strict=False)
            except ValueError:
                pass
        return text, end + len(Q)
    if s.startswith("{", i):
        out, i = {}, i + 1
        while not s.startswith("}", i):
            at = _SPACE.match(s, i).end()
            quoted = _json_text(s, at) if s.startswith('"', at) else None
            if s.startswith(Q, i):
                key, i = _parse(s, i, escaped)
            elif quoted:
                key, i = quoted
            else:
                m = _WORD.match(s, i)
                if not m:
                    raise ValueError("key")
                key, i = m.group().strip(), m.end()
            if not s.startswith(":", i):
                raise ValueError("colon")
            out[key], i = _parse(s, i + 1, escaped, depth + 1)
            if s.startswith(",", i):
                i += 1
            elif not s.startswith("}", i):
                raise ValueError("object")
        return out, i + 1
    if s.startswith("[", i):
        out, i = [], i + 1
        while not s.startswith("]", i):
            v, i = _parse(s, i, escaped, depth + 1)
            out.append(v)
            if s.startswith(",", i):
                i += 1
            elif not s.startswith("]", i):
                raise ValueError("list")
        return out, i + 1
    m = _WORD.match(s, i)
    if not m:
        raise ValueError("value")
    word = m.group().strip()
    if word in ("true", "false", "null"):
        return {"true": True, "false": False, "null": None}[word], m.end()
    if _NUMBER.fullmatch(word):
        return json.loads(word), m.end()
    return word, m.end()


def parse_calls(text, names, escaped=False):
    """(plain text, [(name, arguments)]). What cannot be read stays text."""
    plain, calls, i = [], [], 0
    while True:
        at = text.find(CALL, i)
        if at < 0:
            break
        m = re.compile(r"call:([A-Za-z0-9_.-]+)").match(text, at + len(CALL))
        try:
            if not m or m.group(1) not in names or not text.startswith("{", m.end()):
                raise ValueError("no call")
            arguments, end = _parse(text, m.end(), escaped)
            if not text.startswith(CALL_END, end):
                raise ValueError("not ended")
        except (ValueError, RecursionError):
            break
        plain.append(text[i:at])
        calls.append((m.group(1), arguments))
        i = end + len(CALL_END)
    plain.append(text[i:])
    return "".join(plain), calls
