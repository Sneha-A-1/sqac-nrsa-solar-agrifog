#!/usr/bin/env python3
"""Reproduce every table, figure and quoted number of the paper (about 2-4 min)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import check_paper
import experiments
import figures
import tables

if __name__ == "__main__":
    print("[1/5] link-budget sweep (Fig. 2) ...")
    experiments.sweep()
    print("[2/5] three noise levels x 10 seeds (Tables 1-3, Figs. 4-5) ...")
    experiments.run()
    print("[3/5] SQAC ablation and beta sensitivity (Fig. 3) ...")
    experiments.ablation_and_beta()
    print("[4/5] tables and figures ...")
    tables.all_tables()
    figures.all_figures()
    print("[5/5] comparison with the numbers printed in the paper ...\n")
    sys.exit(1 if check_paper.main() else 0)
