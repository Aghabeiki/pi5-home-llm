"""The models the app knows. A model that the engine can run is one new entry.

The page, the downloads, the preparing and "Remove from the card" are built
from this table. The names of the setting `model` are its keys; config.yaml
lists them too.
"""

# The small helper model that guesses words. All models share it.
# (repository, file, size)
HELPER = ("ggml-org/gemma-4-E2B-it-GGUF", "mtp-gemma-4-E2B-it-Q4_0.gguf", 59235872)

# Sizes are bytes. The real size and the checksum of a download come from the
# server; "size" is what is shown before. "prepared_size" is the file made from
# it on the Pi, "ram" how much of memory it takes when it is read.
# "context" is the longest chat the model was made for, in words (tokens).
# "chat_ram" is what the engine needs for it: bytes at once, and for each word.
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
        "link": "https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers",
        "licence": "Apache 2.0",
    },
}
DEFAULT = "gemma-4-e2b"

# Lengths of a chat to choose from; config.yaml lists them too.
CONTEXTS = (2048, 4096, 8192, 16384, 32768, 65536, 131072)


def files(name):
    """What has to be downloaded for a model: (repository, stored name, size, name on the server)."""
    m = MODELS[name]
    return ((m["repo"], m["stored"], m["size"], m["file"]), (HELPER[0], HELPER[1], HELPER[2]))


def contexts(name):
    """The lengths of a chat a model can take: [words, bytes of memory when the chat is full]."""
    m = MODELS[name]
    return [[n, m["chat_ram"][0] + n * m["chat_ram"][1]] for n in CONTEXTS if n <= m["context"]]
