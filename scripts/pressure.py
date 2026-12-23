"""Logistic regression of scoring on the score and must-score kicks."""

import numpy as np

from common import bootstrap, interval, load_kicks, save
from penalty.pressure import design, fit_logit, regression


def main():
    kicks = load_kicks()
    result = regression(kicks)
    draws = bootstrap(kicks, lambda s: fit_logit(design(s), s["goal"].to_numpy())[0])
    for term, low, high in zip(result["terms"].values(), *interval(draws)):
        term["bootstrap_low"], term["bootstrap_high"] = low, high
    result["scoring_rate"] = {
        name: {"kicks": int(mask.sum()), "rate": kicks.loc[mask, "goal"].mean()}
        for name, mask in {
            "trailing": kicks["lead"] < 0, "level": kicks["lead"] == 0,
            "leading": kicks["lead"] > 0, "elimination": kicks["elimination"] == 1,
        }.items()
    }
    result["odds_ratios"] = {k: np.exp(t["coefficient"]) for k, t in result["terms"].items()}
    save("pressure", result)


if __name__ == "__main__":
    main()
