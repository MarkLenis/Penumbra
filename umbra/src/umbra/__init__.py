"""Umbra: a checkpoint for latent messages between LLM agents.

The package is the offline core of version 0.1. It works on saved tensors only: messages with their place in a
chain, readers that try to read a secret from them, and the statistics that turn scores into numbers with their
denominators. Nothing here loads a model. See ``umbra/README.md`` for what Umbra is and what it must not promise.
"""

__version__ = "0.1.0.dev0"
