"""Compare retrieval methods or evaluate the RAG pipeline. Live requests are opt-in."""
import argparse
import json
import os
import time
from email.utils import parsedate_to_datetime
from pathlib import Path

from openai import APIError, RateLimitError

from main import build_prompt, retrieve, rewrite_story, select_films
from retrieval import DATA_DIR, load_index, rank_stories, reciprocal_rank_fusion, use_catalogue


def compare_retrieval(args, cases):
    from sklearn.feature_extraction.text import TfidfVectorizer

    print(f"Split: {args.split} ({len(cases)} queries)")
    print("Rewrite source:", "Groq" if args.live else "fixed paraphrases")
    path = DATA_DIR / f"films_{args.catalogue}.json"
    films = json.loads(path.read_text(encoding="utf-8"))
    print(f"Catalogue: {path.name} ({len(films)} films)")
    plots = [film["plot"] for film in films]
    genres = [{g.casefold() for g in film.get("genres", [])} for film in films]
    known_genres = set().union(*genres)

    tfidf = TfidfVectorizer(stop_words="english")
    sparse = tfidf.fit_transform(plots)
    model, dense = load_index(path, plots)

    methods = ["TF-IDF", "Semantic", "Hybrid RRF", "Multi-query RRF"]
    hits = {name: {3: 0, 10: 0} for name in methods}
    fallbacks = 0
    for case in cases:
        query = case["query"]
        limit = case["time_limit"]
        expected = case["references"]
        reason = case["reason"]
        prefix, separator, description = query.casefold().partition(" movie with ")
        genre = prefix.strip() if separator and prefix.strip() in known_genres else None
        story = description.strip() if genre else query
        eligible = [i for i, film in enumerate(films)
                    if film["runtime_minutes"] < limit and (not genre or genre in genres[i])]
        eligible_ids = {films[i]["imdb_id"] for i in eligible}
        missing = set(expected) - eligible_ids
        if missing:
            print(f"Catalogue coverage for {query!r}: missing {sorted(missing)}")
            # Keep these queries in the denominator to expose coverage losses.

        print(f"\n{query} (under {limit} min, {len(eligible)} eligible)")
        print(f"  Known picks: {', '.join(expected.values()) or 'none'}. {reason}")
        # Both encodings are L2-normalized, so a dot product is cosine similarity.
        scores = {
            "TF-IDF": (sparse @ tfidf.transform([story]).T).toarray().ravel(),
            "Semantic": dense @ model.encode(story, normalize_embeddings=True),
        }
        rankings = {}
        for name, values in scores.items():
            ranked = sorted(eligible, key=lambda i: values[i], reverse=True)
            if name == "TF-IDF":
                ranked = [i for i in ranked if values[i] > 0]
            rankings[name] = ranked

        # Each retriever contributes its first 20 eligible results.
        fused = reciprocal_rank_fusion(ranked[:20] for ranked in rankings.values())
        rankings["Hybrid RRF"] = sorted(fused, key=fused.get, reverse=True)
        scores["Hybrid RRF"] = fused
        rewrites = rewrite_story(story) if args.live else case["rewrites"]
        if not rewrites:
            fallbacks += 1
        print("  Rewrites:", rewrites or "original query only")
        multi = rank_stories(model, dense, eligible, story, rewrites, top_k=10)
        rankings["Multi-query RRF"] = [index for score, index in multi]
        scores["Multi-query RRF"] = {index: score for score, index in multi}
        for name, ranked in rankings.items():
            values = scores[name]
            top = ranked[:3]
            first = next((position for position, index in enumerate(ranked[:10], 1)
                          if films[index]["imdb_id"] in expected), None)
            outcome = "unscored"
            if expected:
                outcome = f"rank {first}" if first else "outside top 10"
                for cutoff in hits[name]:
                    if first and first <= cutoff:
                        hits[name][cutoff] += 1
            picks = [f"{films[i]['title']} ({values[i]:.4f})" for i in top]
            print(f"  {name} [{outcome}]: {' | '.join(picks) or 'empty shortlist'}")
            if not expected:
                for i in top:
                    print(f"    {films[i]['title']}: {plots[i]}")

    total = sum(bool(case["references"]) for case in cases)
    print(f"\nRewrite fallbacks: {fallbacks}/{len(cases)}")
    for name, counts in hits.items():
        for cutoff, count in counts.items():
            print(f"{name} Hit@{cutoff}: {count}/{total} ({count / total:.0%})")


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


def evaluate_rag(args, cases):
    use_catalogue(f"films_{args.catalogue}.json")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["retrieval", "rag"])
    parser.add_argument("--catalogue", choices=["cmu", "expanded"], default="expanded")
    parser.add_argument("--split", choices=["dev", "test", "all"])
    parser.add_argument("--live", action="store_true", help="Call Groq via OpenRouter.")
    parser.add_argument("--method", choices=["multi", "hybrid"], help="RAG only, defaults to hybrid.")
    parser.add_argument("--resume", action="store_true", help="Resume RAG evaluation.")
    args = parser.parse_args()
    if args.mode == "retrieval" and (args.method or args.resume):
        parser.error("--method and --resume apply only to rag.")
    if args.method == "multi" and not args.live:
        parser.error("Multi-query RAG requires --live.")
    if args.live and not os.getenv("OPENROUTER_API_KEY"):
        parser.error("Set OPENROUTER_API_KEY first.")
    if not (DATA_DIR / f"films_{args.catalogue}.json").exists():
        parser.error("Build the selected catalogue first. See README.md.")
    args.method = args.method or "hybrid"
    args.split = args.split or ("dev" if args.mode == "retrieval" else "test")
    cases = json.loads((DATA_DIR / "evaluation_cases.json").read_text(encoding="utf-8"))
    cases = [c for c in cases if args.split == "all" or c["split"] == args.split]
    if args.mode == "retrieval":
        compare_retrieval(args, cases)
    else:
        evaluate_rag(args, cases)


if __name__ == "__main__":
    main()
