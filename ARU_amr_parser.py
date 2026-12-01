import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from tqdm import tqdm

DEFAULT_BATCH_SIZE = 64


def generate_initial_amr_graphs(
    input_path: Path,
    output_path: Path,
    model_dir: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output must be different files.")

    with input_path.open(encoding="utf-8-sig") as source:
        reviews = [line.strip().split("####", 1)[0] for line in source if line.strip()]
    if not reviews or not all(reviews):
        raise ValueError("Input must contain nonempty reviews.")
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found at {model_dir}.")

    import amrlib

    print("Loading SPRING model...", flush=True)
    model = amrlib.load_stog_model(model_dir=str(model_dir))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as directory:
        staged_output = Path(directory) / output_path.name
        with staged_output.open("w", encoding="utf-8", newline="\n") as target, tqdm(
            total=len(reviews), desc="AMR parsing", unit="review"
        ) as progress:
            for start in range(0, len(reviews), batch_size):
                batch = reviews[start:start + batch_size]
                graphs = [str(graph).strip() if graph is not None else ""
                          for graph in model.parse_sents(batch)]
                if len(graphs) != len(batch) or not all(graphs):
                    raise RuntimeError(f"Invalid AMR output in the batch starting at review {start + 1}.")
                for review, graph in zip(batch, graphs):
                    encoded = " [NEWLINE] ".join(graph.splitlines())
                    target.write(f"{review}####{encoded}\n")
                progress.update(len(batch))
        staged_output.replace(output_path)

    return len(reviews)


def main(argv=None) -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="UTF-8 review file.")
    cli.add_argument("--output", type=Path, required=True, help="Destination AMR file.")
    cli.add_argument("--model-dir", type=Path, required=True, help="Local SPRING model directory.")
    cli.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                     help="Reviews per batch (default %(default)s).")
    args = cli.parse_args(argv)

    try:
        count = generate_initial_amr_graphs(args.input, args.output, args.model_dir, args.batch_size)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        cli.exit(1, f"{cli.prog}: {exc}\n")
    print(f"Saved {count} AMR graphs to {args.output}.")


if __name__ == "__main__":
    main()
