"""Compare PII risk scores or inspect a synthetic test dialogue."""

import argparse
from collections.abc import Iterator, Sequence
import json
from pathlib import Path
import sys

from examples.generate_dataset import ATTRIBUTES, ONSET_PATH
from experiment import (
    ExperimentResults,
    PreparedDataset,
    Turn,
    load_dataset,
    run_experiment,
)


SPLIT_SEED = 42
SEARCH_SEED = 7
CANDIDATES = 1_000
STRENGTH = 0.10
METHODS = ("IPP", "Fixed", "Entropy", "Search")
EXAMPLES = ("D005", "D064", "D065")
WIDTH = 72


def _row(label: str, *values: str) -> None:
    width = (WIDTH - 16) // len(values)
    first = WIDTH - width * len(values)
    print(f"{label:<{first}}" + "".join(f"{value:>{width}}" for value in values))


def _heading(title: str, label: str, *columns: str) -> None:
    print(f"\n{title}")
    _row(label, *columns)
    print("-" * WIDTH)


def _number(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def _dataset_summary(dataset: PreparedDataset, result: ExperimentResults) -> dict:
    # load_dataset validates the saved size against the full synthetic roster.
    metadata = json.loads(ONSET_PATH.read_text(encoding="utf-8"))["metadata"]
    rows = dataset.dialogues_by_id
    split = result.training.split
    turns = sum(len(t) for t, _ in rows.values())
    test_turns = sum(len(rows[key][0]) for key in split.test)
    onsets = sum(rows[key][1] is not None for key in split.test)

    return {
        "synthetic": metadata["synthetic"],
        "roster_size": metadata["roster_size"],
        "dialogues": len(rows),
        "turns": turns,
        "attributes": ATTRIBUTES,
        "test_turns": test_turns,
        "with_onset": onsets,
        "without_onset": len(split.test) - onsets,
    }


def print_summary(dataset: PreparedDataset, result: ExperimentResults) -> None:
    """Show the reference population separately from the dialogue split."""
    info = _dataset_summary(dataset, result)
    split = result.training.split

    print("=" * WIDTH)
    print("PII Risk Score Calibration".center(WIDTH).rstrip())
    print("=" * WIDTH)
    print(
        f"Synthetic data   {info['roster_size']:,} identities, "
        f"{info['dialogues']:,} dialogues, {info['turns']:,} turns, "
        f"{len(info['attributes'])} types"
    )
    print(
        f"Data split       {len(split.train)} training, "
        f"{len(split.calibration)} calibration, {len(split.test)} test"
    )
    print(
        f"Configuration    Split seed {SPLIT_SEED}, search seed {SEARCH_SEED}, "
        f"{CANDIDATES:,} candidates"
    )
    print(
        f"Test population  {info['with_onset']} with onset, "
        f"{info['without_onset']} without onset, {info['test_turns']:,} turns"
    )


def print_weights(result: ExperimentResults) -> None:
    """Display identification weights before applying the sensitivity floor."""
    conditions = result.calibration
    _heading("Identification Weights", "Attribute", *METHODS)
    for field in ATTRIBUTES:
        _row(field, *(f"{c.weights[field]:.3f}" for c in conditions))
    _row("Rarity strength", *(f"{c.strength:.2f}" for c in conditions))
    _row("Threshold", *(f"{c.threshold:.4f}" for c in conditions))
    number = conditions.search.candidate_number
    print(f"Selected search candidate   #{number} of {CANDIDATES:,}")


def print_metrics(result: ExperimentResults) -> None:
    """Report held-out timing, discrimination and false alarms."""
    _heading(
        "Test Results - Onset Detection", "Method", "OW@5", "Coverage", "MAE", "Early"
    )
    for name, evaluated in zip(METHODS, result.evaluation):
        m = evaluated.metrics
        if m is None:
            _row(name, "-", "-", "-", "-")
        else:
            _row(
                name,
                f"{m.ow_at_5:.2%}",
                f"{m.coverage:.2%}",
                _number(m.mae, ".3f"),
                f"{m.early_trigger:.2%}",
            )
    print("OW@5 allows +/-5 turns. Early means more than 5 turns before onset.")
    print("MAE measures timing error in turns for detected onsets.")

    _heading(
        "Test Results - Discrimination and False Alarms",
        "Method", "AUROC", "Overall AUROC", "FAR",
    )
    for name, evaluated in zip(METHODS, result.evaluation):
        _row(
            name,
            _number(evaluated.auroc, ".4f"),
            _number(evaluated.overall_auroc, ".4f"),
            _number(evaluated.false_alarm_rate, ".2%"),
        )
    print("AUROC uses dialogues with onset. Overall AUROC uses all test turns.")
    print("FAR is the share of no-onset dialogues with at least one alarm.")


def print_examples(dataset: PreparedDataset, result: ExperimentResults) -> None:
    """Compare the annotated onset and first alarm turns in selected test cases."""
    _heading("First Alarm Comparison (turns)", "Dialogue", "Onset", *METHODS)
    for key in EXAMPLES:
        if key in result.training.split.test:
            onset = dataset.dialogues_by_id[key][1]
            alarms = (e.alarms_by_id[key] for e in result.evaluation)
            _row(key, _number(onset, "d"), *(_number(t, "d") for t in alarms))


def _turn_ranges(
    turns: tuple[Turn, ...],
    counts: tuple[int, ...],
    scores: tuple[tuple[float, ...], ...],
    onset: int | None,
    alarms: tuple[int | None, ...],
    *,
    all_turns: bool,
) -> Iterator[tuple[int, int]]:
    """Yield inclusive, one-based ranges without hiding an onset or first alarm."""
    start = 1
    for i in range(1, len(turns)):
        # Compare the original scores. Distinct values can round to the same text.
        if (
            all_turns
            or i + 1 == onset
            or i + 1 in alarms
            or turns[i] != turns[i - 1]
            or counts[i] != counts[i - 1]
            or any(series[i] != series[i - 1] for series in scores)
        ):
            yield start, i
            start = i + 1
    yield start, len(turns)


def _timeline_row(span: str, fields: str, left: str, *values: str) -> None:
    label = f"{span:<8}{fields}"
    cells = "".join(f"{v:>11}" for v in values)
    print(f"{label:<22}{left:>6}{cells}".rstrip())


def print_dialogue(
    dataset: PreparedDataset,
    result: ExperimentResults,
    key: str,
    *,
    all_turns: bool = False,
) -> None:
    """Show the synthetic disclosures and the stored test scores and alarms."""
    turns, onset = dataset.dialogues_by_id[key]
    counts = dataset.candidate_counts_by_id[key]
    scores = tuple(e.scores_by_id[key] for e in result.evaluation)
    alarms = tuple(e.alarms_by_id[key] for e in result.evaluation)

    print("=" * WIDTH)
    print(
        f"Dialogue {key}   |   {len(turns)} turns   |   "
        f"Ground-truth onset: {_number(onset, 'd')}"
    )
    print("=" * WIDTH)
    print("\nDisclosure Schedule")
    print(f"{'Turn':<8}{'Attribute':<14}{'Left':>6}    Synthetic value")
    print("-" * WIDTH)
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    changes = []
    for i, active in enumerate(turns):
        previous = turns[i - 1] if i else ()
        fields = []
        for field, value in active:
            if (field, value) not in previous:
                fields.append(field)
                text = str(value).encode(encoding, "backslashreplace").decode(encoding)
                print(f"{i + 1:<8}{field:<14}{counts[i]:>6}    {text}")
        names = ",".join(fields) or "-"
        changes.append(names if len(names) <= 14 else f"{len(fields)} fields")

    print("\nRisk Score Timeline")
    _timeline_row("Turn", "New PII", "Left", *METHODS)
    print("-" * WIDTH)
    for start, end in _turn_ranges(
        turns, counts, scores, onset, alarms, all_turns=all_turns
    ):
        span = str(start) if start == end else f"{start}-{end}"
        cells = [
            f"{series[start - 1]:.4f}" + ("*" if alarm == start else " ")
            for series, alarm in zip(scores, alarms)
        ]
        _timeline_row(span, changes[start - 1], str(counts[start - 1]), *cells)
    print("-" * WIDTH)
    thresholds = (f"{c.threshold:.4f} " for c in result.calibration)
    _timeline_row("Threshold", "", "", *thresholds)
    print("Left = remaining identities. * = first alarm at the start of the row.")
    print("Alarms use unrounded scores strictly above the threshold.")

    _heading("First Alarm (turns)", "Method", "Onset", "Alarm", "Offset")
    for name, alarm in zip(METHODS, alarms):
        offset = "-"
        if onset is not None and alarm is not None:
            offset = f"{alarm - onset:+d}" if alarm != onset else "0"
        _row(name, _number(onset, "d"), _number(alarm, "d"), offset)
    print("Offset = alarm minus onset. A dash means no event or no offset.")


def _output_path(value: str) -> Path:
    """Reject invalid destinations before starting the weight search."""
    path = Path(value)
    try:
        if path.is_dir():
            raise argparse.ArgumentTypeError(f"Output is a directory: {path}")
        if path.exists() or path.is_symlink():
            raise argparse.ArgumentTypeError(f"File already exists: {path}")
        if not path.parent.is_dir():
            raise argparse.ArgumentTypeError(f"Missing output directory: {path.parent}")
    except OSError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return path


def export_results(
    path: Path,
    dataset: PreparedDataset,
    result: ExperimentResults,
    settings: dict[str, int | float],
) -> None:
    """Save full-precision results for every test dialogue, without raw PII."""
    split = result.training.split
    evaluations = result.evaluation._asdict()
    # Map nested named tuples explicitly so JSON preserves their field names.
    calibration = {
        name: {**condition._asdict(), "metrics": condition.metrics._asdict()}
        for name, condition in result.calibration._asdict().items()
    }
    evaluation = {
        name: {
            "metrics": e.metrics._asdict() if e.metrics is not None else None,
            "auroc": e.auroc,
            "overall_auroc": e.overall_auroc,
            "false_alarm_rate": e.false_alarm_rate,
        }
        for name, e in evaluations.items()
    }
    dialogues = {
        key: {
            "onset": dataset.dialogues_by_id[key][1],
            "candidate_counts": dataset.candidate_counts_by_id[key],
            "scores": {name: e.scores_by_id[key] for name, e in evaluations.items()},
            "alarms": {name: e.alarms_by_id[key] for name, e in evaluations.items()},
        }
        for key in split.test
    }
    report = {
        "schema_version": 1,
        "configuration": settings,
        "dataset": _dataset_summary(dataset, result),
        "split": split._asdict(),
        "calibration": calibration,
        "evaluation": evaluation,
        "dialogues": dialogues,
    }
    _write_json(path, report)


def _write_json(path: Path, report: dict) -> None:
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"

    # Exclusive creation also protects files created after the CLI path check.
    stream = path.open("x", encoding="utf-8", newline="\n")
    try:
        with stream:
            stream.write(text)
    except OSError:
        path.unlink(missing_ok=True)
        raise


def main(argv: Sequence[str] = ()) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--dialogue", metavar="ID", type=str.upper,
        help="show one test dialogue, for example D005",
    )
    parser.add_argument(
        "--all-turns", action="store_true",
        help="show every turn instead of grouping unchanged turns",
    )
    parser.add_argument(
        "--output", metavar="FILE", type=_output_path,
        help="save the full experiment as a new JSON file, even with --dialogue",
    )
    args = parser.parse_args(argv)
    if args.all_turns and args.dialogue is None:
        parser.error("--all-turns requires --dialogue ID")

    settings = {
        "split_seed": SPLIT_SEED,
        "search_seed": SEARCH_SEED,
        "count": CANDIDATES,
        "strength": STRENGTH,
    }
    try:
        dataset = load_dataset()
        if args.dialogue is not None and args.dialogue not in dataset.dialogues_by_id:
            parser.error(f"Unknown dialogue ID: {args.dialogue}")
        result = run_experiment(dataset, **settings)
        if args.dialogue is not None:
            if args.dialogue not in result.training.split.test:
                parser.error(f"{args.dialogue} is outside the test split. Try D005.")
            print_dialogue(dataset, result, args.dialogue, all_turns=args.all_turns)
        else:
            print_summary(dataset, result)
            print_weights(result)
            print_metrics(result)
            print_examples(dataset, result)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{parser.prog}: experiment failed: {exc}\n")

    if args.output is not None:
        try:
            export_results(args.output, dataset, result, settings)
        except (OSError, ValueError, TypeError) as exc:
            parser.exit(1, f"{parser.prog}: cannot save {args.output}: {exc}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
