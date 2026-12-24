"""Render validated run summaries with explicit units and aggregation scopes.

CSV retains machine-readable fields and fractions; TeX selects display columns
and scales only the eta table to percentages. Spectral deviations are absolute.
"""

import csv
import io
import json

DATASETS = {"digits": "digits", "fashion_mnist": "Fashion-MNIST", "kmnist": "KMNIST"}


def csv_bytes(rows):
    """Encode UTF-8 CSV with first-seen column order and deterministic newlines."""
    fields = list(dict.fromkeys(k for row in rows for k in row))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()

    for row in rows:
        values = {k: _csv_value(v) for k, v in row.items()}
        writer.writerow(values)

    return stream.getvalue().encode()


def _csv_value(value):
    """Serialize nested count dictionaries as compact sorted JSON cells."""
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))

    return value


def table(head, rows):
    """Render a tabular with one left-aligned and remaining right-aligned axes."""
    end = r" \\" + "\n"
    columns = r"\begin{tabular}{@{}l" + "r" * (len(head) - 1) + r"@{}}" + "\n"
    rule = r"\hline" + "\n"
    heading = columns + rule + " & ".join(head) + end + rule

    body = "".join(" & ".join(map(str, row)) + end for row in rows)
    return (heading + body + rule + r"\end{tabular}" + "\n").encode()


def name(cell):
    """Render an architecture/dataset cell using the publication's dataset label."""
    architecture, dataset = cell.split("/")
    return architecture + "/" + DATASETS[dataset]


def pair(r, a, b):
    """Display two named counts separated by a slash."""
    return f"{r[a]}/{r[b]}"


def pct(x):
    """Display a dimensionless ratio as percent with two decimal places."""
    return f"{100 * x:.2f}"


def _diagnostic_row(row):
    """Render diagnostic populations and pass/fail/unresolved spectral counts."""
    counts = [row[k] for k in ("scanned", "eligible", "selected", "measured")]
    states = ("pass", "fail", "unresolved")
    laws = ["/".join(str(row[k + "_" + s]) for s in states) for k in ("t1", "t2")]
    return [DATASETS[row["dataset"]], *counts, *laws]


def _h1_row(row):
    """Display the number of defined medians and the threshold denominator."""
    counts = [pair(row, "defined", "seeds"), row["missing"]]
    counts.append(pair(row, "above", "defined"))
    verdict = row["verdict"].replace("_", r"\_")
    return [DATASETS[row["dataset"]], *counts, row["threshold"], verdict]


def _emit_diagnostic(emit, cohorts):
    """Export diagnostic coverage and run-median threshold decisions separately."""
    en = (
        "Diagnostic panel: events passing, failing or lacking a numerical result "
        "for each spectral property."
    )

    ru = (
        "Диагностическая выборка. Для каждого свойства спектра указано число "
        "подтверждений, нарушений и случаев без численного решения."
    )

    head = ["Dataset", "Scanned", "Eligible", "Selected", "Measured", "T1", "T2"]
    emit("c5", en, ru, cohorts, head, [_diagnostic_row(r) for r in cohorts])

    fields: tuple[str, ...] = ("dataset", "seeds")
    fields += ("eta_resolved", "eta_unresolved", "eta_undefined")
    fields += ("defined", "missing", "above", "threshold", "verdict")
    rows = [{k: r[k] for k in fields} for r in cohorts]

    en = (
        "Count of run medians above the threshold. Only defined medians "
        "enter the denominator."
    )

    ru = (
        "Число медиан запусков выше порога. В знаменатель включены только "
        "запуски с определённой медианой."
    )

    head = ["Dataset", "Defined/seeds", "Missing", "Above/defined"]
    head += ["Threshold", "Verdict"]
    emit("h1", en, ru, rows, head, [_h1_row(r) for r in cohorts])


def _coverage_row(row):
    """Render event coverage alongside the number of runs passing their own gate."""
    fields: tuple[str, ...] = ("batch", "scanned", "eligible", "selected")
    fields += ("resolved", "direct", "fallback")

    return [
        name(row["cell"]),
        *[row[k] for k in fields],
        pair(row, "passed_seeds", "seeds"),
    ]


def _emit_coverage(emit, cells):
    """Export calibration populations and matched full/compact resolution counts."""
    en = (
        "Event selection and measurement coverage. The final column counts "
        "runs meeting the criterion for their series."
    )

    ru = (
        "Отбор событий и число проверенных измерений. Последний столбец "
        "показывает, сколько запусков удовлетворяют критерию своей серии."
    )

    head = ["Cell", "Batch", "Scanned", "Eligible", "Sel.", "ETA", "AD", "CE", "Gate"]
    emit("cells", en, ru, cells, head, [_coverage_row(r) for r in cells])

    movement: tuple[str, ...] = ("cell", "selected")
    movement += ("full_resolved", "resolved", "both")
    movement += ("compact_only", "full_only", "neither")
    old = [{k: r[k] for k in movement} for r in cells if r["batch"] == "CAL2"]

    en = "Full and compact estimates of η for the same events."
    ru = "Число оценок η в полных и сокращённых координатах для одних и тех же событий."
    head = ["Cell", "Selected", "Full", "Compact", "Both", "Compact only", "Full only"]
    head += ["Neither"]

    tex = [[name(r["cell"]), *[r[k] for k in movement[1:]]] for r in old]
    emit("paired", en, ru, old, head, tex)


def _spectrum_row(row):
    """Display k extrema and absolute, unnormalized spectral error maxima."""
    k_range = f"{row['k_min']}--{row['k_max']}"
    counts = [row["t1_checked"], row["t2_nonvacuous"], k_range]
    errors = ("signed_error_max", "sv_error_max", "t2_error_max")
    return [name(row["cell"]), *counts, *[f"{row[k]:.2e}" for k in errors]]


def _emit_spectra(emit, cells):
    """Export run-first eta percentages and separately scoped absolute spectra."""
    fields: tuple[str, ...] = ("cell", "batch", "seeds")
    fields += ("median_eta", "median_min", "median_max")
    en = "Median and range of run medians of η. Percentages in TeX, fractions in CSV and JSON."
    ru = "Медиана и диапазон медиан η по запускам. В TeX указаны проценты, в CSV и JSON — доли."

    head = ["Cell", "Batch", r"$\eta$ (\%)", r"Min (\%)", r"Max (\%)"]
    tex = [
        [name(r["cell"]), r["batch"], *[pct(r[k]) for k in fields[-3:]]] for r in cells
    ]
    emit("eta", en, ru, [{k: r[k] for k in fields} for r in cells], head, tex)

    fields = ("cell", "batch", "spectrum_scope")
    fields += ("t1_checked", "t1_pass", "t2_nonvacuous")
    fields += ("k_min", "k_max", "signed_error_max", "sv_error_max", "t2_error_max")
    rows = [{k: r[k] for k in fields} for r in cells]

    en = (
        "Spectra of directly verified matrices: absolute maxima of the signed "
        "residual discrepancy in Frobenius norm (δE), residual singular-value "
        "deviations (T1), and active-slice multiplicity deviations (T2, k > 2)."
    )

    en += " The latter uses the k−2 nearest singular values to |α|."

    en += (
        " TeX combines the k range and omits the CSV batch, spectrum_scope and "
        "t1_pass fields. Absolute errors use the units of the corresponding "
        "matrices. Series 2 spectra were computed retrospectively."
    )

    ru = (
        "Максимальное расхождение матриц остатка в норме Фробениуса (δE) и "
        "максимальные отклонения сингулярных чисел: для остатка (T1) и "
        "для активной подматрицы (T2, k > 2)."
    )

    ru += (
        " В T2 учитываются k−2 ближайших к |α| сингулярных числа. "
        "Абсолютные отклонения приведены в единицах соответствующих матриц. "
        "Для серии 2 спектры вычислены после завершения эксперимента."
    )

    ru += (
        " В TeX границы диапазона k объединены в одном столбце. "
        "Поля batch, spectrum_scope и t1_pass приведены только в CSV."
    )

    head = ["Cell", "T1 checks", "T2 nonvac.", r"$k$"]

    head += [
        r"$\max\|\delta E\|_F$",
        r"$\max\delta\sigma_{T1}$",
        r"$\max\delta\sigma_{T2}$",
    ]

    emit("spectra", en, ru, rows, head, [_spectrum_row(r) for r in cells])


def _fallback_row(row):
    """Display fallback identity, relative tolerance, and absolute eta discrepancy."""
    fields: tuple[str, ...] = ("relative_signed_error", "rtol", "abs_eta_difference")
    identity = [name(row["cell"]), row["seed"], row["rank"], row["k"]]
    return [*identity, *[f"{row[k]:.2e}" for k in fields]]


def _direction_row(row):
    """Show directional run medians in fractions of one."""
    fields: tuple[str, ...] = ("all_fraction_median_of3", "direct_fraction_median_of3")
    fields += ("slot_fraction_min", "slot_fraction_max")
    counts = [row["n_direct"], row["n_fallback"]]
    return [name(row["cell"]), *counts, *[f"{row[k]:.5f}" for k in fields]]


def _emit_directions(emit, fall, directional):
    """Export fallback exclusions and all-event/direct-only directional summaries."""
    en = (
        "The residual exceeded the relative Frobenius tolerance. Interval bounds "
        "on η remain available; the spectra are excluded."
    )

    ru = (
        "Расхождение для остатка превысило относительный допуск в норме Фробениуса. "
        "Интервальная оценка η сохранена, спектры исключены из проверки."
    )

    head = ["Cell", "Seed", "Rank", r"$k$"]
    head += ["Rel. error", "Rel. tol.", r"$|\delta\eta|$"]
    emit("fallback", en, ru, fall, head, [_fallback_row(r) for r in fall])

    en = (
        "Normalized bilinear projection f, in fractions in CSV and TeX: median "
        "of three run medians over all selected events and, separately, over "
        "directly verified matrices."
    )

    en += " Min and Max are the extremes of the three all-event run medians."
    en += " CSV additionally retains batch, slot and event counts and sign counts."

    ru = (
        "Нормированная проекция f в долях. Для всех отобранных событий и для "
        "событий с проверенными матрицами отдельно приведена медиана трёх "
        "медиан запусков. Min и Max — крайние из трёх медиан по всем событиям."
    )

    ru += (
        " В CSV дополнительно указаны серия, число запусков, число событий "
        "и распределение знаков проекции до взятия модуля."
    )

    head = ["Cell", "AD", "CE", "All", "AD only", "Min", "Max"]
    emit(
        "direction", en, ru, directional, head, [_direction_row(r) for r in directional]
    )
