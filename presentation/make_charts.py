"""Draw the slide charts from the tables in PLAN.md (numbers copied by hand)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "charts")
TYPES = ["Multiple choice", "Read value", "Write line", "Completion", "Overall"]


def bars(name, title, series, labels=TYPES, ylim=1.08):
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    w = 0.8 / len(series)
    x = np.arange(len(labels))
    for i, (lab, vals) in enumerate(series.items()):
        b = ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=lab)
        ax.bar_label(b, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, ylim)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


os.makedirs(OUT, exist_ok=True)
bars("baseline.png", "Plain vs fine-tuned GPT-2 (course evaluate.py, 500 reference questions)",
     {"Plain GPT-2": [0.000, 0.000, 0.000, 0.099, 0.025],
      "Fine-tuned, 2 epochs": [0.224, 0.560, 0.936, 0.400, 0.530]})
bars("epochs.png", "Epochs ablation on our 41 held-out decks (1,461 questions)",
     {"Plain": [0.211, 0.000, 0.000, 0.025, 0.059],
      "1 epoch": [0.362, 0.493, 0.912, 0.304, 0.518],
      "2 epochs": [0.392, 0.514, 0.987, 0.341, 0.559],
      "3 epochs": [0.383, 0.609, 0.977, 0.407, 0.594]})
bars("mc_pickers.png", "Multiple-choice pickers (all 486 reference MC questions)",
     {"Letter, greedy": [0.249, 0.192, 0.295, 0.229],
      "Option text, total log-prob (shipped)": [0.428, 0.471, 0.314, 0.537],
      "Option text, mean per token": [0.377, 0.298, 0.396, 0.400]},
     labels=["All MC", "mc_element", "mc_stage", "mc_value"], ylim=0.7)
bars("router.png", "Model only vs model + rule router (held-out decks, same weights)",
     {"Model only": [0.398, 0.540, 0.993, 0.414, 0.586],
      "Model + rules": [1.000, 1.000, 0.993, 0.414, 0.852]})
