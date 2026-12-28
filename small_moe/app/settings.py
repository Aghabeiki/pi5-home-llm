"""The settings: from the configuration page of Home Assistant, overridden by the dashboard."""
import json
import os
import threading

import catalog
import cost
import wordlists

RANGES = {"idle_minutes": (1, 240, 10), "reserve_mb": (300, 3000, 700),
          "read_cores": (0, 4, 0), "write_cores": (0, 4, 0), "expert_mb": (0, 7000, 0),
          "context": (1024, max(m["context"] for m in catalog.MODELS.values()), 8192)}
SHORT = 100             # letters of the short answer after a home command


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def clean_think(values):
    """Which models think when a request does not say: {model: True or False}."""
    values = values if isinstance(values, dict) else {}
    return {m: v for m, v in values.items() if m in catalog.MODELS and type(v) is bool}


def clean_settings(values):
    """Only known keys with good values: whole numbers inside their range, the
    numbers for the cost inside theirs (with decimals), and the currency."""
    out = {}
    for key, (low, high, _) in RANGES.items():
        v = values.get(key)
        if type(v) is int and low <= v <= high:
            out[key] = v
    for key, (low, high, _) in cost.LIMITS.items():
        v = values.get(key)
        if type(v) in (int, float) and low <= v <= high:    # not true/false, NaN or text
            out[key] = v
    if cost.good_currency(values.get("currency")):
        out["currency"] = values["currency"]
    v = values.get("short_answer")
    if isinstance(v, str) and len(v) <= SHORT and v.isprintable():
        out["short_answer"] = v.strip()
    return out


# what the page needs to check a number before it sends it: lowest, highest, whole number
LIMITS = dict({k: (low, high, True) for k, (low, high, _) in RANGES.items()},
              **{k: (low, high, False) for k, (low, high, _) in cost.LIMITS.items()})
DEFAULTS = dict({k: r[2] for k, r in list(RANGES.items()) + list(cost.LIMITS.items())},
                currency=cost.CURRENCY, model=catalog.DEFAULT, short_answer="Done.")


class Settings:
    """Options from Home Assistant, overridden by the dashboard form.

    For each setting the latest change counts: one on the configuration page wins
    over an older dashboard value of that setting. The word list, and which models
    think, are chosen on the dashboard only.
    """

    def __init__(self, data_dir):
        self.options_file = os.path.join(data_dir, "options.json")
        self.saved_file = os.path.join(data_dir, "settings.json")
        self.lock = threading.Lock()

    def _options(self):
        o = load_json(self.options_file)
        o = dict(o) if isinstance(o, dict) else {}
        if "short_answer" not in o and o.get("confirm_actions") is False:
            o["short_answer"] = ""      # the switch of 0.2.2 that turned "Done." off
        if isinstance(o.get("context"), str) and o["context"].isdecimal():
            o["context"] = int(o["context"])        # Home Assistant gives a choice from a list as text
        return clean_settings(o)

    def _saved(self):
        saved = load_json(self.saved_file)
        return saved if isinstance(saved, dict) else {}

    def take_over(self):
        """What older versions saved, once."""
        self._take_over_thinking()
        self._take_over_threads()

    def _take_over_thinking(self):
        """One switch for all models (up to 0.7) becomes the switch of each."""
        saved = self._saved()
        values = saved.get("values")
        on = values.get("thinking") if isinstance(values, dict) else None
        if type(on) is bool:
            options = saved.get("options")
            self._write(clean_settings(options if isinstance(options, dict) else {}), clean_settings(values),
                        saved.get("word_list") or wordlists.ALL, think={m: on for m in catalog.MODELS})

    def _take_over_threads(self):
        """"threads" (up to 0.2.1) becomes both core settings."""
        def old(d):
            t = d.get("threads") if isinstance(d, dict) else None
            return t if type(t) is int and 1 <= t <= 4 else None

        saved = self._saved()
        values = saved.get("values") if isinstance(saved.get("values"), dict) else {}
        if "read_cores" in values:
            return
        options = load_json(self.options_file)
        t = old(values) or old(saved.get("options")) or old(options)
        if not t:
            return
        now = self._options()
        # keep the other dashboard values only if the configuration page is unchanged
        before = saved.get("options") if isinstance(saved.get("options"), dict) else {}
        same = all(before.get(k) == now.get(k) for k in ("idle_minutes", "reserve_mb", "context"))
        kept = clean_settings(values) if same else {}
        kept.update(read_cores=t, write_cores=t)
        self._write(now, kept, saved.get("word_list") or wordlists.ALL)

    def _write(self, options, values, word_list, chosen=None, think=None):
        """chosen: (model, the configuration page's model at that time); None keeps it.
        think: the switches of these models; the others keep theirs."""
        saved = self._saved()
        model_name, option = chosen or (saved.get("model"), saved.get("model_option"))
        data = {"options": options, "values": values, "word_list": word_list,
                "think": {**clean_think(saved.get("think")), **(think or {})}}
        if model_name in catalog.MODELS:
            data.update(model=model_name, model_option=option)
        with open(self.saved_file + ".tmp", "w") as f:
            json.dump(data, f)
        os.replace(self.saved_file + ".tmp", self.saved_file)

    def _model_option(self):
        raw = load_json(self.options_file)
        name = raw.get("model") if isinstance(raw, dict) else None
        return name if name in catalog.MODELS else catalog.DEFAULT

    def get(self):
        values = dict(DEFAULTS)
        options = self._options()
        values.update(options)
        raw = load_json(self.options_file)      # set on the configuration page only
        values["debug_log"] = isinstance(raw, dict) and raw.get("debug_log") is True
        values["keep_tool_list"] = not (isinstance(raw, dict) and raw.get("keep_tool_list") is False)
        saved = self._saved()
        before = saved.get("options")
        # A setting that an older version did not have counts as its default.
        if isinstance(before, dict) and isinstance(saved.get("values"), dict):
            then, now = dict(DEFAULTS, **before), dict(DEFAULTS, **options)
            values.update({k: v for k, v in clean_settings(saved["values"]).items() if then[k] == now[k]})
        name = saved.get("word_list")
        values["word_list"] = name if isinstance(name, str) else wordlists.ALL
        values["think"] = {**{m: True for m in catalog.MODELS}, **clean_think(saved.get("think"))}
        # The dashboard's model stays until the model on the configuration page changes
        # (other changes there must not switch the model back).
        option = self._model_option()
        chosen = saved.get("model") if saved.get("model_option") == option else None
        values["model"] = chosen if chosen in catalog.MODELS else option
        return values

    def set(self, new):
        new = dict(new)
        name = new.pop("word_list", None)
        wanted = new.pop("model", None)
        think = new.pop("think", None)
        if think is not None and (not think or clean_think(think) != think):
            raise ValueError("Thinking is on or off for a known model.")
        if wanted is not None and wanted not in catalog.MODELS:
            raise ValueError("Unknown model.")
        if name is not None and not (isinstance(name, str) and wordlists.NAME.fullmatch(name)):
            raise ValueError("Unknown word list.")
        if (not new and name is None and wanted is None and think is None) or len(clean_settings(new)) != len(new):
            if "short_answer" in new:
                raise ValueError("The short answer is one line of at most %d letters." % SHORT)
            if "currency" in new and not cost.good_currency(new["currency"]):
                raise ValueError("The currency is 1 to 3 letters or currency signs.")
            if any(k in new for k in cost.LIMITS):
                raise ValueError("Please enter numbers inside the shown limits.")
            raise ValueError("Please enter whole numbers inside the shown limits.")
        with self.lock:
            values = self.get()
            values.update(new)
            chosen = values.pop("word_list") if name is None else name
            values.pop("word_list", None)
            values.pop("keep_tool_list")
            values.pop("debug_log")             # has its own switch (debuglog.Debug)
            values.pop("model")
            values.pop("think")
            self._write(self._options(), values, chosen,
                        None if wanted is None else (wanted, self._model_option()), think)
