"""What the answers cost: the time the engine works x (electricity + wear).

Pure functions. Money is calculated when it is shown, so a changed price counts
for all the time counted since the start.
"""
import decimal
import math
import unicodedata

import catalog

YEAR_S = 365.25 * 24 * 3600
READ_MIN = 50           # words; shorter readings say little about the speed
USUAL = (140, 10)       # words a second reading and writing on a Pi 5, until measured
# lowest, highest, default
LIMITS = {"power_price": (0, 5, 0),            # price of 1 kWh; 0 = not filled in
          "power_watts": (0, 50, 5),           # extra watts while the model works
          "device_price": (0, 5000, 0),        # Pi, card and power supply
          "device_years": (0.5, 30, 5)}        # how long they should last
CURRENCY = "€"          # only shown, never converted


def good_currency(text):
    """1 to 3 letters or currency signs."""
    return (isinstance(text, str) and 0 < len(text) <= 3
            and all(c.isalpha() or unicodedata.category(c) == "Sc" for c in text))


def number(v):
    """v, or 0 if it is not a number from 0 up."""
    return v if type(v) in (int, float) and 0 <= v < math.inf else 0


def filled(s):
    """True if there is a price to calculate with."""
    return s["power_price"] > 0 or s["device_price"] > 0


def per_second(s):
    """(electricity, wear) of one second of work."""
    return (s["power_watts"] / 1000 / 3600 * s["power_price"],
            s["device_price"] / (s["device_years"] * YEAR_S))


def money(s, seconds):
    power, wear = per_second(s)
    return {"power": power * seconds, "wear": wear * seconds, "both": (power + wear) * seconds}


def seconds_of(entry):
    return number(entry.get("read_s")) + number(entry.get("write_s"))


def of_model(log, name):
    """The answers of one model. Those from before there was a choice are the default's."""
    return [e for e in log if e.get("model", catalog.DEFAULT) == name]


def speeds(log):
    """(words a second reading, writing) of the logged answers; None if not measured."""
    out = []
    for words, seconds, least in (("read", "read_s", READ_MIN), ("written", "write_s", 1)):
        used = [e for e in log if number(e.get(words)) >= least and number(e.get(seconds)) > 0]
        total = sum(e[seconds] for e in used)
        out.append(sum(e[words] for e in used) / total if used else None)
    return tuple(out)


def word_price(s, rate):
    """Price of one word at this speed; 0 without a price or a measurement."""
    return sum(per_second(s)) / rate if rate and filled(s) else 0


def plain(value):
    """A price as a decimal text without an exponent."""
    return format(decimal.Decimal("%.6g" % value), "f") if value > 0 else "0"


# ---- totals ----

def new_total(since):
    return {"read_s": 0, "write_s": 0, "words": 0, "answers": 0, "since": int(since)}


def add(total, entry):
    return {"read_s": round(total["read_s"] + number(entry.get("read_s")), 4),
            "write_s": round(total["write_s"] + number(entry.get("write_s")), 4),
            "words": total["words"] + number(entry.get("read")) + number(entry.get("written")),
            "answers": total["answers"] + 1, "since": total["since"]}


def load(saved, now):
    """(logged answers, totals) from the content of the request file.

    Up to 0.2.1 the file was a plain list; its answers are counted."""
    entries = saved if isinstance(saved, list) else saved.get("log") if isinstance(saved, dict) else None
    entries = [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []
    total = saved.get("total") if isinstance(saved, dict) else None
    if isinstance(total, dict) and all(type(total.get(k)) in (int, float) and number(total[k]) == total[k]
                                       for k in new_total(0)):
        return entries, {k: total[k] for k in new_total(0)}
    total = new_total((entries and number(entries[0].get("t"))) or now)
    for e in entries:
        total = add(total, e)
    return entries, total


# ---- the dashboard ----

def summary(s, log, total, model=catalog.DEFAULT):
    """model: the one in use; only its answers give the speeds."""
    out = {"filled": filled(s), "currency": s["currency"], "since": total["since"],
           "answers": total["answers"], "hours": (total["read_s"] + total["write_s"]) / 3600}
    if out["filled"]:
        for key, rate in zip(("read", "write"), speeds(of_model(log, model))):
            out[key] = money(s, 10 ** 6 / rate) if rate else None
        out["last"] = money(s, seconds_of(log[-1])) if log else None
        out["total"] = money(s, total["read_s"] + total["write_s"])
    return out
