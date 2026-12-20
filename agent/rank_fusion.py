def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = 60
) -> list[tuple[str, float]]:

    scores = {}

    # Implementasyon
    for ranking in rankings:
        seen = set()
        rank = 0
        for item in ranking:
            if item in seen:
                continue
            rank += 1
            seen.add(item)
            scores[item] = scores.get(item, 0) + 1 / (k + rank)

    return sorted(scores.items(),key=lambda x: x[1], reverse=True)
