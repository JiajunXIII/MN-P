"""Print a manual Tables 1–3 recipe. No models, command execution or job submission."""

from __future__ import annotations

import argparse
import re
import shlex
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from .protocol import B2_NAME, BASELINE_SYSTEMS, MAIN_SYSTEMS, SEEDS, SMALL_SYSTEMS


@dataclass(frozen=True)
class Step:
    title: str
    args: tuple[str, ...]
    seed: int | None = None


def step(title: str, module: str, *args: Path | int | str, seed: int | None = None) -> Step:
    return Step(title, ("python", "-m", f"mnp.{module}", *map(str, args)), seed)


def prepare(args: argparse.Namespace) -> Iterator[Step]:
    if args.start != "matrices":
        fixed = ("--fixed-only",) if args.start == "fixed" else ()
        yield step(
            "Prepare the roster",
            "build_runtime",
            "--asvspoof-la",
            args.asvspoof_la,
            "--codecfake",
            args.codecfake,
            "--audio",
            args.audio,
            *fixed,
            "--output",
            args.runtime,
        )
        save = () if args.no_vocals else ("--save-no-vocals", args.stems, "--small-stems-only")
        sources = (
            "--runtime",
            args.runtime,
            "--audio",
            args.audio,
            "--output",
            args.features,
            "--demucs",
            args.demucs,
            "--xlsr",
            args.xlsr,
            "--encodec",
            args.encodec,
            *save,
        )
        yield step(
            "Check the feature inputs", "features", *sources, "--device", "cpu", "--check-only"
        )
        precision = "fp16" if args.device == "cuda" else "fp32"
        yield step(
            "Extract all 12 matrices and fit B6 on pre-filter train rows",
            "features",
            *sources,
            "--device",
            args.device,
            "--b6-precision",
            precision,
            seed=SEEDS[0],
        )
    yield step(
        "Build Table 2 inputs",
        "splits",
        "--runtime",
        args.runtime,
        "--features",
        args.b2,
        "--output",
        args.manifest,
    )
    yield step(
        "Build all Table 3 inputs",
        "small",
        "build",
        "--runtime",
        args.runtime,
        "--features",
        args.b2,
        "--output",
        args.small,
    )
    yield step(
        "Check all three small splits and residuals",
        "small",
        "verify",
        "--inputs",
        args.small,
        "--audio",
        args.audio,
        "--no-vocals",
        args.stems,
    )
    yield step(
        "Verify all twelve matrices and the selected B2 rows",
        "audit",
        "--runtime",
        args.runtime,
        "--features",
        args.features,
        "--inputs",
        args.manifest.parent,
        "--small",
        args.small,
        *(("--recomputed",) if args.recomputed else ()),
    )


def detectors(args: argparse.Namespace, group: str) -> Iterator[Step]:
    common = ("--audio", args.audio, "--xlsr", args.xlsr, "--device", args.device)
    manifest = ("--manifest", args.manifest)
    recomputed = ("--recomputed",) if args.recomputed else ()
    pooled = ("--inputs", args.manifest.parent, *recomputed)
    small = ("--inputs", args.small)
    residual = ("--no-vocals", args.stems)
    folder = args.runs / ("table3" if group == "small" else "table2")
    if group == "small":
        systems, fit, score, source = (
            SMALL_SYSTEMS,
            ("small", "train"),
            ("small", "evaluate"),
            (*small, *residual),
        )
    elif group == "baselines":
        systems, fit, score, source = (
            BASELINE_SYSTEMS,
            ("baselines", "train"),
            ("baselines", "evaluate"),
            manifest,
        )
    else:
        systems, fit, score, source = MAIN_SYSTEMS, ("train",), ("evaluate",), pooled
    weights = []
    for system in systems:
        inputs = source
        if group == "small" and system != "mn-s":
            inputs = small
        if group == "main" and system.startswith("m0-"):
            inputs = manifest
        if group == "baselines":
            inputs = (*manifest, "--workers", 4)
        for seed in SEEDS:
            name = f"{system}-{seed}"
            target = folder / name
            weights.append(target / "best.safetensors")
            yield step(
                f"{folder.name} · {name}",
                *fit,
                "--system",
                system,
                "--seed",
                seed,
                *inputs,
                *common,
                "--output",
                target,
                seed=seed,
            )
    destination = folder / ("eval" if group == "small" else group)
    yield step(
        f"Evaluate {folder.name} · {group}",
        *score,
        *source,
        *common,
        "--weights",
        *weights,
        "--output",
        destination,
    )


def steps(args: argparse.Namespace) -> Iterator[Step]:
    yield from prepare(args)
    yield step(
        "Table 1 · train one binary head and one source probe per candidate",
        "fit_screening",
        "--runtime",
        args.runtime,
        "--features",
        args.features,
        "--output",
        args.runs / "table1",
        "--device",
        args.device,
        seed=SEEDS[0],
    )
    for group in ("main", "baselines", "small"):
        yield from detectors(args, group)
    yield step(
        "Collect all three tables",
        "collect",
        "--table1",
        args.runs / "table1/table1.csv",
        "--table2",
        args.runs / "table2/main/metrics.json",
        args.runs / "table2/baselines/metrics.json",
        "--table3",
        args.runs / "table3/eval/metrics.json",
        "--output",
        args.runs / "tables",
    )


def _powershell(arg: str) -> str:
    if re.fullmatch(r"[a-zA-Z0-9_./:\\-]+", arg):
        return arg
    return "'" + arg.replace("'", "''") + "'"


def render(args: argparse.Namespace) -> str:
    """Use one Markdown block per command to keep experiment starts explicit."""
    lines = [
        "# MN-P · Tables 1–3",
        "",
        f"Start from **{args.start}**. Target device **{args.device}**.",
        "This is a manual checklist. No commands were run. Use a fresh output tree,",
        "check each result before continuing and keep the same working directory.",
        "The full feature pass fits PCA. The readout and detector commands train models.",
        "Training uses pretrained encoders and newly initialized heads.",
        "",
    ]
    for i, item in enumerate(steps(args), 1):
        if any(any(c in arg for c in ("\r", "\n", "\0", "```")) for arg in item.args):
            raise ValueError("Unsafe control character or code fence in a command argument")
        lines.extend([f"## {i}. {item.title}", "", f"```{args.shell}"])
        if args.shell == "powershell":
            if item.seed is not None:
                lines.append(f"$env:PYTHONHASHSEED = '{item.seed}'")
            lines.append(" ".join(map(_powershell, item.args)))
        else:
            env = "" if item.seed is None else f"PYTHONHASHSEED={item.seed} "
            lines.append(env + shlex.join(item.args))
        lines.extend(["```", ""])
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", choices=("raw", "fixed", "matrices"), default="fixed")
    parser.add_argument(
        "--recomputed",
        action="store_true",
        help="Use your own regenerated matrices with --start matrices",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--shell",
        choices=("powershell", "bash"),
        default="powershell" if sys.platform == "win32" else "bash",
    )
    parser.add_argument("--output", type=Path, help="New .md file. The default is stdout.")
    parser.add_argument("--data", type=Path, default=Path("data"), help="Generated data root")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--asvspoof-la", type=Path, default=Path("raw/LA"))
    parser.add_argument("--codecfake", type=Path, default=Path("raw/Codecfake"))
    parser.add_argument("--audio", type=Path, help="Fixed WAV directory")
    parser.add_argument("--runtime", type=Path, help="Roster input for matrices, output otherwise")
    parser.add_argument("--features", type=Path, help="Matrix input for matrices, output otherwise")
    parser.add_argument("--b2", type=Path, help="Archived B2-NV matrix when stored in a subfolder")
    parser.add_argument("--no-vocals", type=Path, help="Reuse the 14,434 Table 3 residuals here")
    parser.add_argument("--xlsr", type=Path, default=Path("models/xlsr"))
    parser.add_argument("--demucs", type=Path, default=Path("models/demucs"))
    parser.add_argument(
        "--encodec", type=Path, default=Path("models/encodec/encodec_24khz-d7cc33bc.th")
    )
    args = parser.parse_args(argv)
    if args.output and args.output.suffix.lower() != ".md":
        parser.error("--output must name a new Markdown file")
    if args.b2 and args.start != "matrices":
        parser.error("--b2 is only used for archived matrices")
    cached = args.start == "matrices"
    args.recomputed = args.recomputed or not cached
    default_roster = (
        Path("assets/splits/runtime.csv") if cached else args.data / "splits/runtime.csv"
    )
    args.runtime = args.runtime or default_roster
    args.audio = args.audio or args.data / "fixed_4s_16k"
    args.stems = args.no_vocals or args.data / "no_vocals"
    args.features = args.features or args.data / "features"
    args.b2 = args.b2 or args.features / f"{B2_NAME}.npy"
    args.manifest = args.data / "inputs/manifest.csv"
    args.small = args.data / "small"
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    document = render(args)
    if args.output is None:
        sys.stdout.write(document)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(document)


if __name__ == "__main__":
    main()
