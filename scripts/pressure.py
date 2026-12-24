"""Does pressure change the scoring rate? The course regression, then a finer look."""

import numpy as np
from scipy.stats import binomtest, fisher_exact

from common import bootstrap, interval, load_kicks, save
from penalty.pressure import design, fit_logit, regression

FLAGS = ("must_score", "match_point")


def rate(kicks, mask):
    kicked, scored = int(mask.sum()), int(kicks.loc[mask, "goal"].sum())
    limits = binomtest(scored, kicked).proportion_ci(method="wilson")
    return {"kicks": kicked, "goals": scored, "estimate": scored / kicked,
            "low": limits.low, "high": limits.high}


def compare(kicks, one, two):
    """Difference in scoring rate, with a bootstrap interval and Fisher's exact test."""

    def difference(sample):
        return (sample.loc[sample[one], "goal"].mean() - sample.loc[sample[two], "goal"].mean())

    low, high = interval(bootstrap(kicks, difference))
    table = [[kicks.loc[kicks[g], "goal"].sum(), (1 - kicks.loc[kicks[g], "goal"]).sum()]
             for g in (one, two)]
    return {"difference": difference(kicks), "low": low, "high": high,
            "fisher_p": fisher_exact(table).pvalue}


def main():
    kicks = load_kicks()
    course = regression(kicks)
    draws = bootstrap(kicks, lambda s: fit_logit(design(s), s["goal"].to_numpy())[0])
    for term, low, high in zip(course["terms"].values(), *interval(draws)):
        term["bootstrap_low"], term["bootstrap_high"] = low, high

    groups = kicks.assign(
        lost_if_missed=kicks["must_score"] == 1,
        won_if_scored=kicks["match_point"] == 1,
        ordinary=(kicks["must_score"] == 0) & (kicks["match_point"] == 0),
        trailing=kicks["lead"] < 0, level=kicks["lead"] == 0, leading=kicks["lead"] > 0,
        trailing_not_lost=(kicks["lead"] < 0) & (kicks["must_score"] == 0),
        flagged=kicks["elimination"] == 1,
    )
    names = groups.columns.difference(kicks.columns)
    save("pressure", {
        "course_regression": course,
        "course_resamples_dropped": int(np.isnan(draws[:, 0]).sum()),
        "flagged_kicks": {f: int(kicks.loc[groups["flagged"], f].sum()) for f in FLAGS},
        "rates": {name: rate(groups, groups[name]) for name in names},
        "comparisons": {
            f"{one} - {two}": compare(groups, one, two)
            for one, two in (("lost_if_missed", "ordinary"), ("won_if_scored", "ordinary"),
                             ("lost_if_missed", "won_if_scored"),
                             ("lost_if_missed", "trailing_not_lost"))
        },
        "split_regression": regression(kicks, FLAGS),
    })


if __name__ == "__main__":
    main()
