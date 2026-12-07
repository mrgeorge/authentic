"""The viewer's bulk scoring, under a name that other jobs' GPU checks (which look for `authentic.eval`) can see.

Start it with `python -m authentic.viewer.scoring ...`, which waits for the GPU and then runs this; see
`authentic.viewer.scoring`.
"""

from authentic.viewer.scoring import run_bulk

if __name__ == "__main__":
    run_bulk()
