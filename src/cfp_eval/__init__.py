"""Scoring LLM recommenders on the Conv-FinRe+ evaluation sets.

Separate from `conv_finre_plus`, which builds the conversations and the
datasets. This package only consumes what that one produces: it reads a
condition's jsonl, asks a model for a ranking at each decision point, and
writes the answers where the analysis layer already knows how to read them.

No metric is computed here. The raw response is recorded and scored downstream,
so a change to how uNDCG is defined never requires the models to be run again.
"""
