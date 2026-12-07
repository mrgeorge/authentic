"""Localhost `/score` server for the ambient-labelling extension (stub and real v1 backends).

uv run python -m authentic.server                         # stub backend on 127.0.0.1:8787
uv run python -m authentic.server --backend v1 --run v1-c # the real model (refuses while the GPU is busy)
"""
