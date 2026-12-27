# Saves llama.cpp's answers. Start llama-server on port 8094 first (see check_gemma.py).
import json, urllib.request, os, sys
URL = "http://127.0.0.1:8094"
def post(path, body):
    r = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))
long_text = " ".join("Room %d of the hotel has %d chairs, a %s lamp and a window that faces the %s." %
    (i, 2 + i % 5, ["red", "blue", "green", "white", "black", "yellow", "small"][i % 7],
     ["garden", "street", "river", "church"][i % 4]) for i in range(1, 41))
PROMPTS = {
    "en1": "Explain in a short paragraph why the sky is blue.",
    "en2": "Write a Python function that returns the n-th Fibonacci number, and explain it.",
    "en3": long_text + "\n\nWhat colour is the lamp in room 3, and what does its window face? Then describe the hotel in a few sentences.",
    "nl1": "Geef me een eenvoudig recept voor tomatensoep.",
    "nl2": "Waarom heeft Nederland zoveel fietspaden? Leg het kort uit.",
    "fa1": "در چند جمله توضیح بده که چرا آسمان آبی است.",
    "fa2": "یک دستور ساده برای پختن برنج ایرانی بده.",
    "fa3": "سه نکته برای خواب بهتر بگو.",
}
# longer than the ring of the sliding layers (2560 words)
PROMPTS["long1"] = " ".join("Note %d: shelf %d holds %d jars of %s jam." %
    (i, i % 17, 3 + i % 7, ["plum", "fig", "pear", "quince", "cherry"][i % 5]) for i in range(1, 171)) + \
    "\n\nWhich jam is on the shelf in note 170, and how many jars are there?"
out = os.path.dirname(os.path.abspath(__file__))
for name, text in PROMPTS.items():
    if len(sys.argv) > 1 and name not in sys.argv[1:]:
        continue
    prompt = post("/apply-template", {"messages": [{"role": "user", "content": text}],
                  "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    tokens = post("/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"]
    r = post("/completion", {"prompt": tokens, "n_predict": 100, "temperature": 0, "top_k": 1,
             "n_probs": 10, "cache_prompt": False, "return_tokens": True})
    probs = r["completion_probabilities"]
    ref = {"name": name, "text": text, "prompt": tokens, "tokens": r["tokens"], "content": r["content"],
           "first_top": [[t["id"], t["logprob"]] for t in probs[0]["top_logprobs"]],
           "top2": [[t["id"] for t in p["top_logprobs"][:2]] for p in probs],
           "margin": [round(p["top_logprobs"][0]["logprob"] - p["top_logprobs"][1]["logprob"], 4) for p in probs]}
    json.dump(ref, open(os.path.join(out, name + ".json"), "w"), ensure_ascii=False, separators=(",", ":"))
    print(name, len(tokens), len(r["tokens"]), r["content"][:90].replace("\n", " "))
