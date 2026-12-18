def reciprocal_rank_fusion(rankings, k=60):
    """Add one reciprocal-rank contribution per film in each ranked list."""
    fused = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + 1 / (k + rank)
    return fused
