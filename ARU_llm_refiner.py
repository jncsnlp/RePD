import argparse
import re
from pathlib import Path
from time import sleep

from tqdm import tqdm

from llm_config import DEFAULT_MODEL, LLMConfigError, make_request

NEWLINE = " [NEWLINE] "
MAX_REFINE_ATTEMPTS = 7

AUDIT_PROMPT = """Role: You are a professional linguistic auditor specializing in user-generated reviews.
Task: Check the review for spelling errors, informal language or slang, non-standard abbreviations, and grammar issues such as subject-verb disagreement or sentence fragments.
Answer Yes if the review is standard and No otherwise. Provide a brief one-sentence explanation.
Return exactly these two lines:
Answer: Yes or No
Analysis: your explanation

Review: {review}
"""

REFINE_PROMPT = """Role Definition: You are a linguistics expert in the field of Abstract Meaning Representation (AMR), specializing in generating and analyzing AMR graphs for user-generated restaurant reviews.
Task: Analyze the provided AMR graph and determine whether it accurately represents the semantics of the original restaurant review text. If the AMR graph is incorrect, revise it to be correct; otherwise, return the original AMR graph.
Validation Criteria:
Structural Logic: Does the root node and its arguments (ARG0, ARG1, etc.) reflect the actual semantic roles of the sentence?
Modifier Alignment: Are adjectives and adverbs attached to the correct concepts?
Typos Policy: Retained typos are acceptable. However, the graph is incorrect if a typo leads to semantic misinterpretation or structural errors.

Note: Per task requirements, the final AMR graph MUST preserve the spelling errors from the user's original review
Provide a brief one-sentence analysis under Analysis.

output format:
Correct AMR:
Analysis:

Given Sentence: {review} 
AMR Graph: {amr}
Output:"""


def read_rows(path):
    rows = []
    with path.open(encoding="utf-8-sig") as source:
        for index, line in enumerate(source, start=1):
            if not line.strip():
                continue
            review, separator, content = line.strip().partition("####")
            if not separator or not review.strip() or not content.strip():
                raise ValueError(f"Invalid review or content at line {index} in {path}.")
            rows.append((review, content))
    return rows


def read_completed(path, rows):
    completed = read_rows(path) if path.exists() else []
    if [review for review, _ in completed] != [review for review, _ in rows[:len(completed)]]:
        raise ValueError(f"Reviews in {path} do not match the input order.")
    return [content for _, content in completed]


def append_row(path, review, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = NEWLINE.join(content.strip().splitlines())
    with path.open("a", encoding="utf-8") as output:
        output.write(f"{review}####{encoded}\n")


def parse_audit(response, index):
    text = (response or "").replace(NEWLINE, "\n").strip()
    match = re.fullmatch(
        r"Answer:[^\S\n]*(Yes|No)\.?[^\S\n]*\n\s*Analysis:\s*(\S.*)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match is None:
        raise ValueError(f"Invalid audit for review {index}. Expected Answer: Yes/No and Analysis.")
    return match[1].title(), match[2].strip()


def audit_reviews(rows, path, ask):
    completed = read_completed(path, rows)
    statuses = [parse_audit(content, index)[0] for index, content in enumerate(completed, 1)]
    with tqdm(
        total=len(rows), initial=len(completed), desc="Text audit", unit="review"
    ) as progress:
        for index, (review, _) in enumerate(rows[len(completed):], start=len(completed) + 1):
            status, analysis = parse_audit(ask(AUDIT_PROMPT.format(review=review)), index)
            append_row(path, review, f"Answer: {status}\nAnalysis: {analysis}")
            statuses.append(status)
            progress.update(1)
    print(f"Text audit complete for {len(rows)} reviews. Results saved to {path}.")
    return statuses


def refine_graph(review, amr, index, ask):
    prompt = REFINE_PROMPT.format(review=review, amr=amr.replace(NEWLINE, "\n"))
    for attempt in range(1, MAX_REFINE_ATTEMPTS + 1):
        try:
            response = ask(prompt)
            if not response or not response.strip():
                raise ValueError("Empty AMR response.")
            return response
        except LLMConfigError:
            raise
        except (RuntimeError, ValueError) as error:
            if attempt == MAX_REFINE_ATTEMPTS:
                raise RuntimeError(f"AMR refinement failed for review {index}.") from error
            tqdm.write(f"Retrying AMR refinement for review {index} ({attempt}/{MAX_REFINE_ATTEMPTS}).")
            sleep(10)


def refine_reviews(rows, statuses, path, ask):
    completed = read_completed(path, rows)
    for index, (saved, (_, initial), status) in enumerate(zip(completed, rows, statuses), 1):
        if status == "Yes" and saved.strip() != initial.strip():
            raise ValueError(f"Saved AMR differs for passed review {index}. Use a new output file.")

    with tqdm(
        total=len(rows), initial=len(completed), desc="AMR refinement", unit="review"
    ) as progress:
        for index in range(len(completed), len(rows)):
            review, amr = rows[index]
            if statuses[index] == "No":
                amr = refine_graph(review, amr, index + 1, ask)
            append_row(path, review, amr)
            progress.update(1)
    print(f"AMR refinement complete. Results saved to {path}.")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="Initial AMR file.")
    cli.add_argument("--spell-output", type=Path, help="Audit output (default spell_analysis.txt).")
    cli.add_argument("--output", type=Path, help="Refined AMR output (default amr-llm.txt).")
    cli.add_argument("--model", default=DEFAULT_MODEL, help="Model name (default %(default)s).")
    args = cli.parse_args(argv)

    spell_path = args.spell_output or args.input.with_name("spell_analysis.txt")
    refined_path = args.output or args.input.with_name("amr-llm.txt")
    if len({path.resolve() for path in (args.input, spell_path, refined_path)}) != 3:
        cli.error("The input and the two output paths must be different.")

    ask = make_request(args.model)

    try:
        rows = read_rows(args.input)
        if not rows:
            raise ValueError(f"No reviews found in {args.input}.")
        statuses = audit_reviews(rows, spell_path, ask)
        refine_reviews(rows, statuses, refined_path, ask)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        cli.exit(1, f"{cli.prog}: {error}\n")


if __name__ == "__main__":
    main()
