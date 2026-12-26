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
        "link": "https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers",
        "licence": "Apache 2.0",
    },
}
DEFAULT = "gemma-4-e2b"


def files(name):
    """What has to be downloaded for a model: (repository, stored name, size, name on the server)."""
    m = MODELS[name]
    return ((m["repo"], m["stored"], m["size"], m["file"]), (HELPER[0], HELPER[1], HELPER[2]))
