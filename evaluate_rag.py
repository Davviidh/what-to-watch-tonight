"""Evaluate story recommendations on either catalogue. Live requests are opt-in."""
import argparse
import json
import os
import time
from email.utils import parsedate_to_datetime
from pathlib import Path

from openai import APIError, RateLimitError

from semantic_search import DATA_DIR, build_prompt, retrieve, select_films, use_catalogue


def select_with_retry(prompt, matches):
    for attempt in range(3):
        try:
            return select_films(prompt, matches)
        except RateLimitError as error:
            hint = error.response.headers.get("retry-after")
            delay = 10 * 2**attempt
            if hint:
                try:
                    delay = int(hint)
                except ValueError:
                    try:
                        delay = parsedate_to_datetime(hint).timestamp() - time.time()
                    except (TypeError, ValueError, OverflowError):
                        pass
            print(f"HTTP 429. Retry-After: {hint or 'not supplied'}", flush=True)
            if attempt == 2 or delay > 60:
                raise
            delay = max(1, delay)
            print(f"Retrying selection in {delay:.0f}s ({attempt + 1}/2).", flush=True)
            time.sleep(delay)


def evaluate(case, method, live):
    query, limit = case["query"], case["time_limit"]
    expected = case["references"]
    matches = retrieve(query, limit, 10, method=method)
    candidates = {film["imdb_id"]: film["title"] for _, film in matches}
    result = dict(query=query, expected=expected, candidates=candidates,
                  retrieved=bool(expected.keys() & candidates.keys()), selected=None)
    if not live:
        result["outcome"] = "retrieval only"
        return result
    if not matches:
        result["outcome"] = "retrieval miss" if expected else "empty pool"
        return result

    try:
        ranks = select_with_retry(build_prompt(query, limit, matches), matches)
    except (APIError, ValueError) as error:
        result.update(outcome="error", error=type(error).__name__)
        if isinstance(error, RateLimitError):
            result["retry_after"] = error.response.headers.get("retry-after")
        return result

    selected = [matches[rank - 1][1]["imdb_id"] for rank in ranks]
    result["selected"] = selected
    if not expected:
        result["outcome"] = "false recommendation" if selected else "correct refusal"
    elif not result["retrieved"]:
        result["outcome"] = "retrieval miss"
    elif any(key in expected for key in selected):
        result["outcome"] = "hit"
    else:
        result["outcome"] = "selection miss"
    return result


def report(rows, live):
    positive = [r for r in rows if r["expected"]]
    retrieved = [r for r in positive if r["retrieved"]]
    negative = [r for r in rows if not r["expected"]]

    def metric(label, count, total):
        rate = f"{count / total:.1%}" if total else "n/a"
        print(f"{label}: {count}/{total} ({rate})")

    metric("Retrieval Hit@10", len(retrieved), len(positive))
    if not live:
        return
    hits = sum(r["outcome"] == "hit" for r in positive)
    metric("Final Hit@3", hits, len(positive))
    metric("Final hit given retrieval hit", hits, len(retrieved))
    metric("Correct model refusals", sum(r["outcome"] == "correct refusal" for r in negative),
           len(negative))
    for outcome in ["false recommendation", "empty pool", "error"]:
        print(f"{outcome}: {sum(r['outcome'] == outcome for r in rows)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--method", choices=["multi", "hybrid"], default="hybrid")
    parser.add_argument("--live", action="store_true", help="Call Groq via OpenRouter.")
    parser.add_argument("--resume", action="store_true", help="Reuse completed cases and retry errors.")
    parser.add_argument("--catalogue", choices=["cmu", "expanded"], default="cmu")
    args = parser.parse_args()
    use_catalogue(f"films_{args.catalogue}.json")
    if not args.live and args.method == "multi":
        parser.error("Use --live for multi-query or --method hybrid for local retrieval only.")
    if args.live and not os.getenv("OPENROUTER_API_KEY"):
        parser.error("Set OPENROUTER_API_KEY in this terminal first.")
    cases = json.loads((DATA_DIR / "evaluation_cases.json").read_text(encoding="utf-8"))
    cases = [c for c in cases if args.split == "all" or c["split"] == args.split]
    mode = "live" if args.live else "retrieval"
    prefix = "rag_expanded" if args.catalogue == "expanded" else "rag"
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    path = results / f"{prefix}_{args.split}_{args.method}_{mode}.jsonl"
    print(f"{args.method}, {mode}, {len(cases)} cases. Saving results to {path}")
    rows = {}
    if args.resume and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            rows[row["query"]] = row
    for i, case in enumerate(cases, 1):
        query = case["query"]
        previous = rows.get(query)
        if (previous and previous["outcome"] != "error"
                and previous["expected"] == case["references"]
                and previous.get("time_limit") == case["time_limit"]):
            continue
        print(f"\n{i}/{len(cases)} {query}", flush=True)
        row = evaluate(case, args.method, args.live)
        row["time_limit"] = case["time_limit"]
        rows[query] = row
        # Replace the checkpoint only once the entire file is written.
        temporary = path.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as output:
            for item in cases:
                if item["query"] in rows:
                    print(json.dumps(rows[item["query"]], ensure_ascii=False), file=output)
        temporary.replace(path)
        print(row["outcome"], row.get("error", ""), [row["candidates"][k] for k in row["selected"] or []])
        if row.get("error") in {"AuthenticationError", "PermissionDeniedError", "RateLimitError"}:
            raise SystemExit("Partial results saved. Run again with --resume after the provider issue clears.")
    report([rows[c["query"]] for c in cases], args.live)


if __name__ == "__main__":
    main()
