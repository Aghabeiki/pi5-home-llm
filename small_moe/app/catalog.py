"""The models the app knows. A model that an engine can run is one new entry.

The page, the downloads, the preparing and deleting are built
from this table. The names of the setting `model` are its keys; config.yaml
lists them too.
"""

# The small helper models that guess words: (repository, file, size).
# Models that name the same one share the file on the card.
HELPER_E2B = ("ggml-org/gemma-4-E2B-it-GGUF", "mtp-gemma-4-E2B-it-Q4_0.gguf", 59235872)
HELPER_E4B = ("ggml-org/gemma-4-E4B-it-GGUF", "mtp-gemma-4-E4B-it-Q4_0.gguf", 59678240)

GEMMA_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}

# Sizes are bytes. The real size and the checksum of a download come from the
# server; "size" is what is shown before. "prepared_size" is the file made from
# it on the Pi, "ram" how much of memory it takes when it is read.
# "context" is the longest chat the model was made for, in words (tokens).
# "chat_ram" is what the engine needs for chats: bytes at once, for each word, and the words
# it may hold in a second chat (see chat_bytes).
# "engine" is the program that runs it, see engines.py.
# "layers" is the number of steps of the model, "note" helps to choose.
# "talk" is the module that writes the chat text. "sampling" is what the maker
# sets when the request says nothing. "back" is how many words the engine can go
# back from the end of what it holds.
# "experts": None, or the model has many small parts ("experts") of "bytes" each,
# of which only the most used stay in memory; at least "least" of them.
# "helper": None if the model has no helper that guesses words.
SECOND_CHAT = 2560      # words of our own engine's second chat
MODELS = {
    "gemma-4-e2b": {
        "name": "Gemma 4 E2B (4-bit)",
        "engine": "own",
        "repo": "google/gemma-4-E2B-it-qat-q4_0-gguf",
        "file": "gemma-4-E2B_q4_0-it.gguf",             # on the server
        "stored": "gemma-4-E2B_q4_0-it.gguf",           # on the card
        "prepared": "gemma.sme",
        "size": 3349516256,
        "prepared_size": 16 * 10 ** 8,
        "ram": 16 * 10 ** 8,
        "context": 131072,
        "chat_ram": (48 * 10 ** 6, 5660, SECOND_CHAT),
        "helper": HELPER_E2B,
        "layers": 35,
        "note": "The best start: small, and good with tools when it thinks first.",
        "link": "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf",
        "licence": "Apache 2.0",
        "talk": "chat",
        "experts": None,
        "sampling": GEMMA_SAMPLING,
        "back": 2048,
    },
    "gemma-4-e2b-mobile": {
        "name": "Gemma 4 E2B Mobile (2/4-bit)",
        "engine": "own",
        "repo": "google/gemma-4-E2B-it-qat-mobile-transformers",
        "file": "model.safetensors",
        "stored": "gemma-4-e2b-mobile.safetensors",
        "prepared": "gemma-4-e2b-mobile.sme",
        "size": 2458111846,
        "prepared_size": 9 * 10 ** 8,
        "ram": 9 * 10 ** 8,
        "context": 131072,
        "chat_ram": (48 * 10 ** 6, 5660, SECOND_CHAT),
        "helper": HELPER_E2B,
        "layers": 35,
        "note": "The smallest.",
        "link": "https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers",
        "licence": "Apache 2.0",
        "talk": "chat",
        "experts": None,
        "sampling": GEMMA_SAMPLING,
        "back": 2048,
    },
    "gemma-4-e4b": {
        "name": "Gemma 4 E4B (4-bit)",
        "engine": "own",
        "repo": "google/gemma-4-E4B-it-qat-q4_0-gguf",
        "file": "gemma-4-E4B_q4_0-it.gguf",
        "stored": "gemma-4-E4B_q4_0-it.gguf",
        "prepared": "gemma-4-e4b.sme",
        "size": 5154941280,
        "prepared_size": 31 * 10 ** 8,
        "ram": 31 * 10 ** 8,
        "context": 131072,
        "chat_ram": (160 * 10 ** 6, 13380, SECOND_CHAT),
        "helper": HELPER_E4B,
        "layers": 42,
        "note": "A little better than E2B, about half as fast; needs much more memory and room.",
        "link": "https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf",
        "licence": "Apache 2.0",
        "talk": "chat",
        "experts": None,
        "sampling": GEMMA_SAMPLING,
        "back": 2048,
    },
    "ling-3-tiny": {
        "name": "Ling 3.0 Tiny (4-bit)",
        "engine": "own",
        "repo": "bartowski/Ling-3.0-tiny-GGUF",
        "file": "Ling-3.0-tiny-Q4_0.gguf",
        "stored": "Ling-3.0-tiny-Q4_0.gguf",            # the experts are read from it
        "prepared": "ling-3-tiny.sme",
        "size": 4623917248,
        "prepared_size": 7 * 10 ** 8,
        "ram": 7 * 10 ** 8,                             # without the experts
        "context": 131072,
        "chat_ram": (142 * 10 ** 6, 3600, SECOND_CHAT),
        "helper": None,
        "layers": 24,
        "note": "Good with tools even without thinking; it is faster that way. Needs 3 GB of memory "
                "or more, less is slower; it reads parts from the card while it works.",
        "link": "https://huggingface.co/inclusionAI/Ling-3.0-tiny",
        "licence": "MIT",
        "talk": "chat_ling",
        "experts": {"bytes": 1327104, "count": 2944, "least": 64},
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        "back": 0,
    },
    "gemma-4-e2b-google": {
        "name": "Gemma 4 E2B Mobile (Google engine)",
        "engine": "google",
        "repo": "litert-community/gemma-4-E2B-it-litert-lm",
        "file": "gemma-4-E2B-it.litertlm",
        "stored": "gemma-4-E2B-it.litertlm",            # the engine reads it as it is
        "prepared": "gemma-4-E2B-it.litertlm.cache",    # a folder
        "size": 2481831936,
        "prepared_size": 8 * 10 ** 8,
        "ram": 10 ** 9,
        "context": 32768,
        "chat_ram": (3 * 10 ** 8, 48000, 0),            # measured with two chats held
        "helper": None,
        "layers": 35,
        "note": "Google's own engine, to compare. Slower in long chats, and it needs more memory there.",
        "link": "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm",
        "licence": "Apache 2.0",
        "talk": "chat",
        "experts": None,
        "sampling": GEMMA_SAMPLING,
        "back": 0,
    },
}
DEFAULT = "gemma-4-e2b"

# Lengths of a chat to choose from; config.yaml lists them too.
CONTEXTS = (2048, 4096, 8192, 16384, 32768, 65536, 131072)


def files(name):
    """What has to be downloaded for a model: (repository, stored name, size, name on the server)."""
    m = MODELS[name]
    return ((m["repo"], m["stored"], m["size"], m["file"]),) + ((m["helper"],) if m["helper"] else ())


def spare(name):
    """Room that stays free at a download: the prepared file and about 1 GB to spare."""
    return MODELS[name]["prepared_size"] + 9 * 10 ** 8


def chat_bytes(name, context):
    """Bytes of memory for the chats when they are full. The engine holds two, which may
    have `context` words and those of the second chat between them."""
    fixed, per_word, second = MODELS[name]["chat_ram"]
    return fixed + (context + second) * per_word


def contexts(name):
    """The lengths of a chat a model can take: [words, bytes of memory when the chat is full]."""
    m = MODELS[name]
    return [[n, chat_bytes(name, n)] for n in CONTEXTS if n <= m["context"]]
