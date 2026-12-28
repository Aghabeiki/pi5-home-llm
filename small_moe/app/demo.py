"""Made-up data for the dashboard's demo."""
import time

import catalog
import coretest
import cost
import engines
import memory


class Demo:
    """Made-up data, clearly marked on the page. Nothing is measured here."""

    TOTAL = 7944 << 20
    ANSWER = "This is demo data. No model is running, so this text is not an answer."
    THOUGHT = "A made-up thought, to show where the model's thoughts would be."
    # one of each: in use (asked for by a program), ready, downloading, not downloaded
    IN_USE, READY, COMING = "gemma-4-e4b", "gemma-4-e2b", "gemma-4-e2b-mobile"

    def __init__(self, step):
        """step: seconds between two points of the history."""
        self.step, self.asked = step, int(time.time()) - 600

    def state(self, settings):
        if not cost.filled(settings):       # made-up prices, so that there is something to see
            settings = dict(settings, power_price=0.3, device_price=150)
        now = int(time.time())
        history = [{"t": now - (119 - i) * self.step, "room": int(2.2e9 + 3e8 * ((i // 20) % 2)),
                    "model_resident": 14 * 10 ** 8, "temp_c": 52.0 + (i % 17) / 3} for i in range(120)]
        room = history[-1]["room"]
        name = self.IN_USE
        steps = catalog.MODELS[name]["layers"]
        ram = catalog.MODELS[name]["ram"]
        for point in history:
            point["model_resident"] = ram
        requests = [{"t": now - 60 * i, "from": "chat" if i % 2 else "api", "model": name,
                     "read": 120 + 7 * i, "cached": 300,
                     "written": 40 + 11 * i, "thought": 25 * i if i % 2 == 0 else 0,
                     "think": "on, asked" if i % 2 == 0 else "off, setting",
                     "read_s": 1.5, "write_s": 4.0 + i, "draft_n": 30, "draft_ok": 18}
                    for i in range(1, 5)]
        total = {"read_s": 2900, "write_s": 9800, "words": 512000, "answers": 640, "since": now - 30 * 86400}
        return {"settings": settings, "cost": cost.summary(settings, requests, total, name),
                "api_host": "demo-small-moe",
                "pi": {"model": "Raspberry Pi 5 (demo)", "cores": 4, "temp_c": history[-1]["temp_c"],
                       "mhz": 2400, "load": 0.8, "throttled": 0},
                "experts": None,
                "memory": {"total": self.TOTAL, "available": room + ram,
                           "model_resident": ram, "experts": 0, "engine_own": 2 * 10 ** 8, "room": room,
                           "reserve": 7 * 10 ** 8, "psi_some10": 0.4, "state": "working"},
                "engine": {"state": "ready", "error": "", "waiting": 0, "reading": None},
                "models": demo_models(settings, self.asked),
                "layers": [1.0] * (steps * 5 // 7) + [0.5] * 4 + [0.0] * (steps - steps * 5 // 7 - 4),
                "history": history, "requests": requests,
                "debug": {"on": False, "left_s": 0},
                "cores": {"running": False, "progress": "", "problem": "", "result": coretest.summary(
                    {(kind, c): [v, v * (1.2 if (kind, c) == ("write", 4) else 1.02)]
                     for kind, values in (("read", (40, 74, 96, 108)), ("write", (9, 15, 13, 11, 14.8)))
                     for c, v in zip((1, 2, 3, 4, 0), values)})},
                "wordlists": {"lists": [{"name": "latin", "words": 170000}], "building": False,
                              "error": "", "total": 262144, "extra": "", "scanning": False,
                              "scripts": [{"id": i, "name": n, "words": w} for i, n, w in (
                                  ("latin", "Latin", 160000), ("han", "Han", 20000),
                                  ("cyrillic", "Cyrillic", 16000), ("arabic", "Arabic", 9000),
                                  ("other", "Other", 800))]},
                "tests": {"running": False, "progress": "", "results": demo_results()}}


def demo_models(settings, asked):
    out = {"start": Demo.READY, "in_use": Demo.IN_USE, "by": "program", "why": "", "at": asked,
           "default": catalog.DEFAULT, "free": 41 * 10 ** 9, "problem": "", "all": {}}
    for name, m in catalog.MODELS.items():
        runtime = engines.of(name)
        size = m["size"] + (m["helper"][2] if m["helper"] else 0)
        here, coming = name in (Demo.IN_USE, Demo.READY), name == Demo.COMING
        have = size if here else size * 34 // 100 if coming else 0
        context = min(settings["context"], m["context"])
        out["all"][name] = {
            "name": m["name"], "engine": runtime.label, "knobs": runtime.knobs,
            "word_list": runtime.takes_words(name), "download": size, "card": size + m["prepared_size"], "ram": m["ram"],
            "context": context, "contexts": catalog.contexts(name), "note": m["note"],
            "link": m["link"], "licence": m["licence"], "thinks": settings["think"][name],
            "warnings": memory.memory_warnings(name, context, Demo.TOTAL, settings["reserve_mb"] * 10 ** 6,
                                        settings["expert_mb"]),
            "experts": bool(m["experts"]), "ready": here, "downloaded": here, "missing": size - have,
            "short": 0, "on_card": size + m["prepared_size"] if here else have, "preparing": False,
            "downloading": coming, "state": "done" if here else "downloading" if coming else "idle",
            "have": have, "speed": 11 * 10 ** 6 if coming else 0,
            "eta_s": (size - have) // (11 * 10 ** 6) if coming else None, "problem": "",
            "prepare_failed": False,
            "next": Demo.READY if name != Demo.READY else Demo.IN_USE}
    return out


def demo_results():
    out = [{"test": "ram_read", "threads": t, "gbs": v} for t, v in zip((1, 2, 3, 4), (13.5, 12.6, 11.4, 10.4))]
    for t, v in zip((1, 2, 3, 4), (5.1, 8.9, 9.6, 9.8)):
        out.append({"test": "write_q4", "threads": t, "gbs": v, "gmacs": round(2 * v, 1)})
    for t in (1, 4):
        for kb, v in zip((32, 64, 96, 128, 160, 224, 320, 448, 640), (22, 24, 27, 28, 28, 27, 24, 20, 18)):
            out.append({"test": "tile_q4", "kb": kb, "threads": t, "gmacs": v * t})
    for n, v in zip((0, 256, 512, 1024, 2048), (7.9, 8.3, 8.8, 8.9, 8.6)):
        out.append({"test": "prefetch", "bytes": n, "gbs": v})
    out.append({"test": "sd_read", "kb": 448, "mbs": 88.0, "ms": 5.2, "direct": True, "source": "model file"})
    return out
