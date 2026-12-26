"""Draw Figs. 4-14 of the paper from the data of this record, and write the numbers quoted with them.

    python postprocessing/draw_figures.py                     # every figure -> postprocessing/figures/
    python postprocessing/draw_figures.py latent factorial    # a subset (names: see analysis/make_figures.py)

The script sets the data root to the folder data/ of the record, unless the environment variable CAE_QESN_DATA names
another folder, and executes analysis/make_figures.py.
"""
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("CAE_QESN_DATA", str(HERE.parent / "data"))
sys.path.insert(0, str(HERE / "analysis"))
sys.argv = [str(HERE / "analysis" / "make_figures.py"), *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name="__main__")
