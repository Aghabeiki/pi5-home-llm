"""The models the app knows. A model that the engine can run is one new entry.

The page, the downloads, the preparing and "Remove from the card" are built
from this table. The names of the setting `model` are its keys; config.yaml
lists them too.
"""

# The small helper models that guess words: (repository, file, size).
# Models that name the same one share the file on the card.
HELPER_E2B = ("ggml-org/gemma-4-E2B-it-GGUF", "mtp-gemma-4-E2B-it-Q4_0.gguf", 59235872)
HELPER_E4B = ("ggml-org/gemma-4-E4B-it-GGUF", "mtp-gemma-4-E4B-it-Q4_0.gguf", 59678240)

# Sizes are bytes. The real size and the checksum of a download come from the
# server; "size" is what is shown before. "prepared_size" is the file made from
# it on the Pi, "ram" how much of memory it takes when it is read.
# "context" is the longest chat the model was made for, in words (tokens).
# "chat_ram" is what the engine needs for it: bytes at once, and for each word.
# "layers" is the number of steps of the model, "note" helps to choose.
MODELS = {
    "gemma-4-e2b": {
        "name": "Gemma 4 E2B (4-bit)",
        "repo": "google/gemma-4-E2B-it-qat-q4_0-gguf",
        "file": "gemma-4-E2B_q4_0-it.gguf",             # on the server
        "stored": "gemma-4-E2B_q4_0-it.gguf",           # on the card
        "prepared": "gemma.sme",
        "size": 3349516256,
        "prepared_size": 16 * 10 ** 8,
        "ram": 16 * 10 ** 8,
        "context": 131072,
        "chat_ram": (24 * 10 ** 6, 5660),
        "helper": HELPER_E2B,
        "layers": 35,
        "note": "The best start: small, and good with tools when it thinks first.",
        "link": "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf",
        "licence": "Apache 2.0",
    },
    "gemma-4-e2b-mobile": {
        "name": "Gemma 4 E2B Mobile (2/4-bit)",
        "repo": "google/gemma-4-E2B-it-qat-mobile-transformers",
        "file": "model.safetensors",
        "stored": "gemma-4-e2b-mobile.safetensors",
        "prepared": "gemma-4-e2b-mobile.sme",
        "size": 2458111846,
        "prepared_size": 9 * 10 ** 8,
        "ram": 9 * 10 ** 8,
        "context": 131072,
        "chat_ram": (24 * 10 ** 6, 5660),
        "helper": HELPER_E2B,
        "layers": 35,
        "note": "The smallest.",
        "link": "https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers",
        "licence": "Apache 2.0",
    },
    "gemma-4-e4b": {
        "name": "Gemma 4 E4B (4-bit)",
        "repo": "google/gemma-4-E4B-it-qat-q4_0-gguf",
        "file": "gemma-4-E4B_q4_0-it.gguf",
        "stored": "gemma-4-E4B_q4_0-it.gguf",
        "prepared": "gemma-4-e4b.sme",
        "size": 5154941280,
        "prepared_size": 31 * 10 ** 8,
        "ram": 31 * 10 ** 8,
        "context": 131072,
        "chat_ram": (80 * 10 ** 6, 13380),
        "helper": HELPER_E4B,
        "layers": 42,
        "note": "A little better than E2B, about half as fast; needs much more memory and room.",
        "link": "https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf",
        "licence": "Apache 2.0",
    },
}
DEFAULT = "gemma-4-e2b"

# Lengths of a chat to choose from; config.yaml lists them too.
CONTEXTS = (2048, 4096, 8192, 16384, 32768, 65536, 131072)


def files(name):
    """What has to be downloaded for a model: (repository, stored name, size, name on the server)."""
    m = MODELS[name]
    return ((m["repo"], m["stored"], m["size"], m["file"]), m["helper"])


def spare(name):
    """Room that stays free at a download: the prepared file and about 1 GB to spare."""
    return MODELS[name]["prepared_size"] + 9 * 10 ** 8


def contexts(name):
    """The lengths of a chat a model can take: [words, bytes of memory when the chat is full]."""
    m = MODELS[name]
    return [[n, m["chat_ram"][0] + n * m["chat_ram"][1]] for n in CONTEXTS if n <= m["context"]]
