"""Render the four paper tables after independent checks of the event records.

For Tables 2 and 4 take a median within each run, then a median across the
three runs of a network and dataset. Table 3 gives the median of 27 differences
between control and observed run medians, in percentage points.
"""

from io import StringIO
from pathlib import Path

from relu_jump import WIDTHS

from . import verify as check

DATASETS = {"digits": "digits", "fashion_mnist": "Fashion-MNIST", "kmnist": "KMNIST"}


def reproduce(output: Path | None = None):
    """Verify the records, then print tables or create a new unprotected directory."""
    cells, controls = check.verify()
    text = render(cells, controls)
    if output is None:
        print(text, end="")

        return
    protected = (check.DATA, check.DATA.parent / "data")
    if any(output.resolve().is_relative_to(p) for p in protected):
        raise ValueError("Choose a directory outside the reference data")
    output.mkdir(parents=True, exist_ok=False)

    with (output / "tables.txt").open("x", encoding="utf-8") as f:
        f.write(text)


def render(cells, controls) -> str:
    """Format validated summaries without changing their precision or order."""
    stream = StringIO()

    def line(*values):
        """Append a tab-separated publication row to the in-memory text stream."""
        print(*values, sep="\t", file=stream)

    line(
        "Таблица 1. Сеть, ширины скрытых слоёв, число параметров второго слоя, прямая связь"
    )
    for net, (m, n) in WIDTHS.items():
        line(net, m, n, n * (m + 1), "есть" if net == "C" else "нет")

    line("\nТаблица 2. Сеть, набор данных, η (%), R (%)")
    for dataset, title in DATASETS.items():
        for net in WIDTHS:
            eta, response, _ = cells[f"{net}/{dataset}"]
            line(net, title, eta, response)

    line(
        "\nТаблица 3. Где R шага меньше контрольной медианы: сравнение, направлений, событий из 324, запусков из 27 (по медианам), разность (п. п.)"
    )
    for kind, (size, events, runs, gap) in controls.items():
        digits = 3 if kind == "row" else 2

        line(kind, size, events, runs, f"{gap:+.{digits}f}")

    line("\nТаблица 4. Доля действия остатка f (%)")
    line("Сеть", *DATASETS.values())
    for net in WIDTHS:
        line(net, *(cells[f"{net}/{ds}"][2] for ds in DATASETS))

    return stream.getvalue()
