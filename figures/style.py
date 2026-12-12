"""Shared look and output location of the figure scripts (no computation here).

    use_paper_style()  matplotlib settings of the paper's figures (serif, 8 pt, no top/right spines)
    output_path(name)  output/<name>, the directory created if needed
    COLORS             the colors that carry a meaning across figures
"""
import os

import matplotlib.pyplot as plt

OUTPUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")    # repository root/output

COLORS = {
    "forward": "#1f5fa8",        # forward pass, network, outputs
    "backward": "#c0392b",       # back-propagated readouts w_k, backward path, teacher poles
    "meeting": "#7a3e9d",        # where an input meets a readout
    "ink": "0.2",
}


def use_paper_style() -> None:
    """Matplotlib settings shared by the paper's figures."""
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "legend.frameon": False, "legend.fontsize": 6})


def output_path(name: str) -> str:
    """output/<name>, creating the directory."""
    os.makedirs(OUTPUT, exist_ok=True)
    return os.path.join(OUTPUT, name)
