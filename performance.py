"""Render the saved evaluation artifacts. No TensorFlow or training imports."""
import base64
import csv
import json
from pathlib import Path


def confusion_table(matrix):
    header = "".join(f'<th scope="col">{d}</th>' for d in range(10))
    rows = []
    for d, row in enumerate(matrix):
        cells = []
        for p, count in enumerate(row):
            style = "hit" if d == p else ("miss" if count else "")
            cells.append(f'<td class="{style}" title="True {d}, predicted {p} · {count}">{count}</td>')
        rows.append(f'<tr><th scope="row">{d}</th>{"".join(cells)}</tr>')
    return f"""
    <article class="panel report">
      <h2>Confusion matrix</h2>
      <p>Rows show true digits. Columns show predictions.</p>
      <div class="overflow"><table class="matrix" aria-label="Confusion matrix">
        <thead><tr><th></th>{header}</tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table></div>
    </article>"""


def class_table(report):
    rows = []
    for digit in range(10):
        item = report[str(digit)]
        rows.append(f"""
          <tr><th scope="row">{digit}</th><td>{item['precision']:.2%}</td>
          <td>{item['recall']:.2%}</td><td>{item['f1-score']:.2%}</td>
          <td>{int(item['support']):,}</td></tr>""")
    return f"""
    <article class="panel report">
      <h2>Per-digit scores</h2>
      <p>Precision, recall and F1 on the MNIST test split.</p>
      <div class="overflow"><table class="classes" aria-label="Classification report">
        <thead><tr><th>Digit</th><th>Precision</th><th>Recall</th><th>F1</th><th>Count</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table></div>
    </article>"""


def render_performance(folder: Path) -> str:
    # Each section can still load if a different artifact has been moved.
    parts = []
    try:
        m = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        stats = [
            ("Test accuracy", f"{m['test_accuracy']:.2%}"),
            ("Correct predictions", f"{m['test_correct']:,} / {m['test_total']:,}"),
            ("Macro F1", f"{m['macro_f1']:.5f}"),
            ("Test loss", f"{m['test_loss']:.5f}"),
        ]
        tiles = "".join(f'<div class="panel metric">{key}<b>{val}</b></div>' for key, val in stats)
        parts.append(f'<div class="metrics">{tiles}</div>')
        report = class_table(m["classification_report"])
    except (OSError, ValueError, KeyError, TypeError):
        report = '<p>Could not read evaluation/metrics.json.</p>'

    try:
        with (folder / "confusion_matrix.csv").open(newline="") as source:
            counts = [[int(n) for n in row] for row in csv.reader(source) if row]
        if len(counts) != 10 or any(len(row) != 10 for row in counts):
            raise ValueError("Expected 10 × 10 counts")
        matrix = confusion_table(counts)
    except (OSError, ValueError, csv.Error):
        matrix = '<p>Could not read evaluation/confusion_matrix.csv.</p>'
    parts.append(f'<div class="reports">{matrix}{report}</div>')

    try:
        with (folder / "history.csv").open(newline="") as source:
            history = list(csv.DictReader(source))
        best = min(history, key=lambda row: float(row["val_loss"]))
        curves = base64.b64encode((folder / "training_curves.png").read_bytes()).decode("ascii")
        parts.append(f"""
        <article class="panel report history">
          <h2>Training history</h2>
          <p>The lowest validation loss was {float(best['val_loss']):.5f}
          at epoch {int(best['epoch']) + 1} of {len(history)}.</p>
          <div class="overflow"><img alt="Saved training and validation accuracy and loss curves"
            src="data:image/png;base64,{curves}"></div>
        </article>""")
    except (OSError, KeyError, ValueError, TypeError, csv.Error):
        parts.append("<p>Check history.csv and training_curves.png in evaluation/.</p>")
    return "".join(parts)
