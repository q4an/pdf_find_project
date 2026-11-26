"""The embedding model: EMPTY ON PURPOSE. We will build our own local model and fill this file in.

Everything model-related lives here; index.py and search.py only call these two functions.

Contract (what the rest of the code expects):
    embed_passages(texts) -> array of shape (len(texts), dim), rows L2-normalised
    embed_query(text)     -> array of shape (dim,), L2-normalised
NAME identifies the model. If you change it, index.py re-embeds all books automatically.
"""

NAME = ""  # e.g. "my-local-model-v1" once the model exists


def embed_passages(texts):
    raise NotImplementedError("No embedding model yet: fill in embedder.py")


def embed_query(text):
    raise NotImplementedError("No embedding model yet: fill in embedder.py")
