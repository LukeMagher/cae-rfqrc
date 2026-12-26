"""Input-scale table (Fig. 8a,b): experiment scale_leak, validation-selected leak and lambda per task, mean over seeds.

    python analysis/input_scale_table.py    -> data/analysis/input_scale_table.csv

Columns: L, q, s (input scale; angles in [0, s]), vpt (test VPT), vse (s.e. over seeds), lam (mean selected log10
lambda), pr (centred feature participation ratio), PASS (share of readouts passing all gates), n (seeds).

Selection (Appendix A of the paper, test S): each row of the gated report is the readout of one leak rate, whose
lambda the pipeline selected on validation with the stability screen (if no candidate passed, the highest-ranked one
is kept and flagged ``screen_failed``). For each task, the leak rate with the largest mean validation VPT is selected
among all the leak rates, flagged or not; ``common.selected`` makes the same selection from the task records.
"""
import numpy as np
import pandas as pd

from common import EXP, out_path

SCALE = {3140: 0.25, 3100: 0.5, 140: 1.0, 3143: 1.25, 3141: 1.5, 3142: 2.0, 3144: 2.5}


def selection():
    """The selected readout of every quantum task of test S (one row per latent dimension, input scale, number of
    qubits and seed), with the input scale in column ``s``."""
    r = pd.read_csv(EXP / "scale_leak/summary/gated/readouts.csv")
    r = r[r.circuit.isin(SCALE)]
    s = r.loc[r.groupby(["L", "circuit", "q", "seed"]).val_vpt_mean.idxmax()].copy()
    s["s"] = s.circuit.map(SCALE)
    return s


def main():
    s = selection()
    s["loglam"] = np.log10(s["lambda"])
    g = s.groupby(["L", "q", "s"]).agg(vpt=("test_vpt_latent_mean", "mean"), vse=("test_vpt_latent_mean", "sem"),
                                       lam=("loglam", "mean"), pr=("pr_centred", "mean"), PASS=("PASS", "mean"),
                                       n=("seed", "count")).reset_index()
    f = out_path("input_scale_table.csv")
    g.round(3).to_csv(f, index=False)
    print(g.round(2).to_string())


if __name__ == "__main__":
    main()
