"""Validation mAP@50 and loss figures of the paper, from the results.csv files of the training runs.

Writes figures/training_curves.tex and figures/loss_curves.tex (pgfplots). Standard library only."""
import csv
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/t3-tower-yolo-train/results/runs"
OUT = ROOT / "figures"
SEEDS = (0, 1, 2)
EPOCHS = 100
MODELS = (  # run name, name in the paper, colour, line style
    ("YOLOv5s", "YOLOv5su", "black!75", "densely dotted, very thick"),
    ("YOLOv8s", "YOLOv8s", "blue!85!black", "densely dashed, thick"),
    ("YOLO26s", "YOLO26s", "orange!95!black", "thick"),
    ("YOLO26s-lr0.005", "YOLO26s, tuned", "violet!90!black", "very thick"),
)
AXIS = r"""\begin{tikzpicture}
\begin{axis}[width=0.84\columnwidth, height=%s, scale only axis, xlabel={Epoch}, ylabel={%s}, xmin=0, xmax=100, ymin=%s, ymax=%s,
xtick={0,20,...,100}, ytick={%s}, grid=major, grid style={gray!20}, tick label style={font=\footnotesize}, label style={font=\footnotesize},
legend style={font=\scriptsize, at={%s}, anchor=%s}, legend cell align=left, no markers]
"""


def read(run: str) -> list[list[dict]]:
    tables = []
    for seed in SEEDS:
        path, = RUNS.glob(f"{run}_s{seed}_*/results.csv")
        with path.open(newline="") as file:
            tables.append([{key.strip(): float(value) for key, value in row.items()} for row in csv.DictReader(file)])
        assert len(tables[-1]) == EPOCHS, path
    return tables


def figure(axis: str, curves, digits: int) -> str:
    """curves: name, colour, style, and per epoch the values of the three seeds."""
    def points(pairs):
        return " ".join(f"({epoch},{value:.{digits}f})" for epoch, value in pairs)

    areas, lines = "", ""
    for name, color, style, values in curves:
        middle, spread = [mean(seeds) for seeds in values], [stdev(seeds) for seeds in values]
        edge = [(i + 1, middle[i] + spread[i]) for i in range(EPOCHS)]
        edge += [(i + 1, middle[i] - spread[i]) for i in reversed(range(EPOCHS))]
        areas += f"\\addplot[draw=none, fill={color}, fill opacity=0.2, forget plot] coordinates {{{points(edge)}}} -- cycle;\n"
        lines += f"\\addplot[{color}, {style}] coordinates {{{points(enumerate(middle, 1))}}};\n\\addlegendentry{{{name}}}\n"
    return axis + areas + lines + (
        "\\addlegendimage{area legend, draw=none, fill=gray, fill opacity=0.35}\n\\addlegendentry{$\\pm$ 1 standard deviation}\n"
        "\\end{axis}\n\\end{tikzpicture}\n"
    )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    scores = []
    for run, name, color, style in MODELS:
        tables = read(run)
        scores.append((name, color, style, [[100 * table[i]["metrics/mAP50(B)"] for table in tables] for i in range(EPOCHS)]))
    axis = AXIS % ("4.6cm", r"Validation mAP@50 (\%)", 10, 85, "20,40,60,80", "(0.97,0.04)", "south east")
    (OUT / "training_curves.tex").write_text(figure(axis, scores, 1))

    tables = read("YOLO26s-lr0.005")
    losses = [
        (name, color, style, [[table[i][f"{part}/box_loss"] + table[i][f"{part}/cls_loss"] for table in tables] for i in range(EPOCHS)])
        for part, name, color, style in (
            ("train", "Training", "black!75", "densely dashed, thick"), ("val", "Validation", "violet!90!black", "thick"),
        )
    ]
    axis = AXIS % ("3.3cm", "Loss", 0, 5, "0,1,...,5", "(0.97,0.96)", "north east")
    (OUT / "loss_curves.tex").write_text(figure(axis, losses, 3))
    print("written:", *sorted(path.name for path in OUT.glob("*_curves.tex")))


if __name__ == "__main__":
    main()
