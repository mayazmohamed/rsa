
def posterior(score_components: dict, weights: dict) -> float:
    s = 0.0
    for k,w in weights.items():
        s += w * float(score_components.get(k, 0.0))
    # squash
    import math
    return 1.0/(1.0+math.exp(-4.0*(s-0.5)))
