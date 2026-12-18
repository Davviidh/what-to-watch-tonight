"""Compare four methods on either catalogue using fixed paraphrases or live Groq rewrites."""

import argparse
import json
import os

from embedding_cache import load_index
from sklearn.feature_extraction.text import TfidfVectorizer

from ranking import reciprocal_rank_fusion
from semantic_search import DATA_DIR, rank_stories, rewrite_story


CASES = json.loads((DATA_DIR / "evaluation_cases.json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Request Groq rewrites once per case.")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev",
                        help="Choose the original development queries, held-out queries, or both.")
    parser.add_argument("--catalogue", choices=["cmu", "expanded"], default="cmu")
    args = parser.parse_args()
    cases = [case for case in CASES if args.split == "all" or case["split"] == args.split]
    print(f"Split: {args.split} ({len(cases)} queries)")
    if args.live and not os.getenv("OPENROUTER_API_KEY"):
        parser.error("Export OPENROUTER_API_KEY to use --live.")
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


if __name__ == "__main__":
    main()
