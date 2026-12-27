"""Tool calls and JSON answers in Gemma's chat format.

declaration() and value() write what the template inside the GGUF writes.
choices_*() turn schemas into the engine's "choices": a list of allowed
templates, one per tool, each a list of {"text"}, {"one_of"}, {"int"},
{"string"}, {"raw"} and {"jump"} parts. A part goes on at the parts named in its "next"
(numbers inside the template, the number of parts is the end), else at the one
after it. The exact format is in ENGINE.md, "Round 3".
parse_calls() reads the model's calls back.
"""
import collections
import json
import math
import re

Q = '<|"|>'                 # Gemma's quote sign, one special word
CALL, CALL_END = "<|tool_call>", "<tool_call|>"
NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
MOST_LETTERS = 60000        # the engine's largest limit of a free text
BIG = 10 ** 12              # range of a number without one, the engine's limit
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
    if isinstance(t, list):                 # as the template writes a list of types
        return str([str(x).upper() for x in t])
    return t.upper() if isinstance(t, str) else ""


def _parameters(properties, filtered=False):
    out = []
    for key, v in pairs(properties):
        if filtered and key in STANDARD:
            continue
        if not isinstance(v, dict):         # "title": "x" in a free object: the template
            v = {}                          # writes it as a parameter without a type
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
        if p is not None and not (isinstance(p, dict) and isinstance(p.get("properties") or {}, dict)
                                  and isinstance(p.get("required") or [], list)):     # null: none
            raise BadTools("The parameters of %s are not a schema." % f["name"])
    return tools


# ---- schemas -> choices ----

# How a form writes values. quote: the text around a string; literal(v): a fixed value;
# string: the part for a free text ("raw": as it is, "string": inside a JSON string);
# inside: how entries of a list are written, None for the same way.
Written = collections.namedtuple("Written", "quote literal string inside", defaults=(None,))


def _value_parts(schema, written, where):
    """Parts that produce one value. "next" and "jump" numbers count from the first of them."""
    if not isinstance(schema, dict):
        raise TooComplex("%s: not a schema." % where)
    for word in ("allOf", "$ref", "pattern"):
        if word in schema:
            raise TooComplex("%s: \"%s\" is not supported." % (where, word))
    for word in ("anyOf", "oneOf"):     # one of several forms: a jump to each
        if word in schema:
            return _either(schema[word], written, where)
    quote, literal = written.quote, written.literal
    if "const" in schema:
        return [{"text": literal(schema["const"])}]
    if "enum" in schema:
        values = schema["enum"]
        if not (isinstance(values, list) and 0 < len(values) <= NAMES
                and all(v is None or isinstance(v, (str, int, float, bool)) for v in values)):
            raise TooComplex("%s: enum must list simple values." % where)
        return [{"one_of": [literal(v) for v in values]}]
    t = schema.get("type")
    if isinstance(t, list):             # ["string", "null"]: one of these types
        return _either([dict(schema, type=x) for x in t], written, where)
    if t == "null":
        return [{"text": literal(None)}]
    if t == "string":
        # no limit of our own: the request's "max" ends an endless text
        most = schema.get("maxLength")
        letters = max(0, min(MOST_LETTERS, most)) if type(most) is int else -1
        return [{"text": quote}, {written.string: letters}, {"text": quote}]
    if t == "boolean":
        return [{"one_of": ["true", "false"]}]
    if t in ("integer", "number"):
        return _number(schema, t == "integer", where)
    items = schema.get("items")
    if t == "array" and isinstance(items, dict) and items.get("type") != "array":
        inside = written.inside or written
        if "enum" in items and not {"anyOf", "oneOf", "const"} & set(items):
            return _list_parts(schema, _value_parts(items, inside, where)[0], where)
        # any other list: exactly one entry
        return [{"text": "["}] + _shift(_value_parts(items, inside, where), 1) + [{"text": "]"}]
    raise TooComplex("%s: type %s is not supported." % (where, json.dumps(t)))


def _number(schema, whole, where):
    """A whole number, or one with at most one decimal, inside the limits."""
    low, high = schema.get("minimum", -BIG), schema.get("maximum", BIG)
    if not all(type(v) in (int, float) and -BIG <= v <= BIG for v in (low, high)):
        raise TooComplex("%s: wrong range." % where)
    first, last = math.ceil(low), math.floor(high)      # the whole numbers inside
    forms = [[{"int": [first, last]}]] if first <= last else []
    if not whole:
        forms += _decimals(math.ceil(round(low * 10, 4)), math.floor(round(high * 10, 4)))
    if not forms:
        raise TooComplex("%s: empty range." % where)
    return forms[0] if len(forms) == 1 else _choice(forms)


def _decimals(low, high):
    """The forms of the numbers with one decimal from low to high, both given in tenths."""
    # The whole parts that may take every digit (w.0 to w.9, or -w.9 to -w.0). "int"
    # writes no "-0", so below zero they end at -1 or go on from 0 upwards.
    first = (low + 9) // 10 if low >= 0 else min(0, -((-low - 9) // 10))
    last = (high - 9) // 10 if high >= 0 else -((-high + 9) // 10)
    forms = []
    if first <= last:
        forms.append([{"int": [first, last]}, {"one_of": [".%d" % i for i in range(10)]}])
    # the rest lies next to a limit, or is -0.x
    rest = []
    for edge in (low, high, 0):
        for n in range(max(low, edge - 20), min(high, edge + 20) + 1):
            w = abs(n) // 10
            inside = first <= (-w if n < 0 else w) <= last and not (n < 0 and not w)
            text = "%s%d.%d" % ("-" if n < 0 else "", w, abs(n) % 10)
            if n % 10 and not inside and text not in rest:
                rest.append(text)
    return forms + ([[{"one_of": rest}]] if rest else [])


def _either(forms, written, where):
    if not (isinstance(forms, list) and 0 < len(forms) <= 8):
        raise TooComplex("%s: anyOf must list up to 8 forms." % where)
    return _choice([_value_parts(f, written, where) for f in forms])


def _choice(forms):
    """One of these lists of parts: a jump to each."""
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


def _object(schema, start, end, field, written, where, comma=",", order=pairs):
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
        value = _value_parts(sub, written, "%s.%s" % (where, key))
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
    if parts[1]["jump"] == [2] and not any("next" in p or "jump" in p for p in parts[2:]):
        del parts[1]                # nothing to choose: no numbers to keep right
        parts = _join(parts)
    if len(parts) > PARTS:
        raise TooComplex("%s: too many fields." % where)
    return parts


def not_too_deep(build):
    def built(*args):
        try:
            return build(*args)
        except RecursionError:
            raise TooComplex("A schema is nested too deeply.")
    return built


@not_too_deep
def choices_calls(tools):
    if len(tools) > TEMPLATES:
        raise TooComplex("Too many tools for the forced form.")
    written = Written(Q, value, "raw")
    out = []
    for t in tools:
        f = t["function"]
        out.append(_object(f.get("parameters"), "%scall:%s{" % (CALL, f["name"]), "}" + CALL_END,
                           lambda k: k + ":", written, f["name"]))
    return out


@not_too_deep
def choices_json(schema):
    def literal(v):
        return json.dumps(v, ensure_ascii=False)

    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise TooComplex("response_format: the schema must be an object.")
    # Spaced as JSON is usually written, and in the schema's own order: that is
    # what the model expects (without the space it wrote wrong numbers).
    return [_object(schema, "{", "}", lambda k: literal(k) + ": ", Written('"', literal, "string"),
                    "response_format", ", ", dict.items)]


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


def _skip(s, i):
    return _SPACE.match(s, i).end()


def _parse(s, i, depth=0):
    """One value at s[i]; returns (value, end of it and of the spaces behind it).
    ValueError if there is none."""
    if depth > 8:
        raise ValueError("too deep")
    at = _skip(s, i)
    if s.startswith((Q, "{", "[", '"'), at):
        i = at
    if s.startswith('"', i):
        quoted = _json_text(s, i)
        if quoted:
            return quoted
    if s.startswith(Q, i):          # the text is written as it is, up to the next quote sign
        end = s.index(Q, i + len(Q))
        return s[i + len(Q):end], _skip(s, end + len(Q))
    if s.startswith("{", i):
        out, i = {}, _skip(s, i + 1)
        while not s.startswith("}", i):
            quoted = _json_text(s, i) if s.startswith('"', i) else None
            if s.startswith(Q, i):
                key, i = _parse(s, i)
            elif quoted:
                key, i = quoted
            else:
                m = _WORD.match(s, i)
                if not m:
                    raise ValueError("key")
                key, i = m.group().strip(), m.end()
            if not s.startswith(":", i):
                raise ValueError("colon")
            out[key], i = _parse(s, i + 1, depth + 1)
            if s.startswith(",", i):
                i = _skip(s, i + 1)
            elif not s.startswith("}", i):
                raise ValueError("object")
        return out, _skip(s, i + 1)
    if s.startswith("[", i):
        out, i = [], _skip(s, i + 1)
        while not s.startswith("]", i):
            v, i = _parse(s, i, depth + 1)
            out.append(v)
            if s.startswith(",", i):
                i = _skip(s, i + 1)
            elif not s.startswith("]", i):
                raise ValueError("list")
        return out, _skip(s, i + 1)
    m = _WORD.match(s, i)
    if not m:
        raise ValueError("value")
    word = m.group().strip()
    if word in ("true", "false", "null"):
        return {"true": True, "false": False, "null": None}[word], m.end()
    if _NUMBER.fullmatch(word):
        try:
            return json.loads(word), m.end()
        except ValueError:
            pass                    # "05" is no JSON number: it stays the word it is
    return word, m.end()


_CALL_HEAD = re.compile(r"<\|tool_call>call:([A-Za-z0-9_.-]+)")


def _call(text, at):
    """(name, arguments, end) of the call at text[at], None if it cannot be read."""
    m = _CALL_HEAD.match(text, at)
    if not m or not text.startswith("{", m.end()):
        return None
    try:
        arguments, end = _parse(text, m.end())
    except (ValueError, RecursionError):
        return None
    return (m.group(1), arguments, end + len(CALL_END)) if text.startswith(CALL_END, end) else None


def find_calls(text, mark, read_call):
    """(the text between the calls, [(name, arguments)]). What cannot be read stays text,
    and the reading goes on behind it."""
    plain, calls, done, at = [], [], 0, text.find(mark)
    while at >= 0:
        call = read_call(text, at)
        if call:
            plain.append(text[done:at])
            calls.append(call[:2])
            done = call[2]
        at = text.find(mark, done if call else at + len(mark))
    plain.append(text[done:])
    return plain, calls


def parse_calls(text, tool_list=None):
    """(plain text, [(name, arguments)]). tool_list: only the other chat format needs it."""
    plain, calls = find_calls(text, CALL, _call)
    return "".join(plain), calls
