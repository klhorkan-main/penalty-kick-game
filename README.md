# Penalty kicks as a zero-sum game

A kicker picks left, center or right, the keeper picks at the same moment, and the payoff is the chance of a goal. I estimated that chance for all nine combinations from 279 kicks in 30 World Cup shootouts (1982 to 2018), solved for the equilibrium, and put an interval on every result.

![Observed and equilibrium mixes](figures/mixes.png)

In equilibrium both players avoid the center, and a goal is scored with probability 0.737 [0.684, 0.790]. The kickers sent 20% of shots down the middle. That isn't proof of a mistake: the 95% interval for the kicker's best share of center shots runs from zero to 23%.

| Question | Answer |
|---|---|
| Does a team that kicks first win more often? | Not detectably. First teams won 15 of 30, and every model's interval includes 50% |
| Does trailing hurt? | No detectable effect ($p = 0.57$) |
| Do deciding kicks differ? | Kicks to win the shootout went in 19 of 20 times, kicks to stay in it 9 of 21. I found this after the main analysis, so it needs new data |
| Does quantal response explain the center shots? | No, the model fits badly |

Brackets are 95% intervals. Unless noted, they come from resampling whole shootouts 2,000 times.

## One kick

With $P_{ij}$ the scoring chance when the kicker goes $i$ and the keeper goes $j$, the kicker solves

$$\max_{x} \min_{j} \sum_i x_i P_{ij}$$

over mixes $x$ of the three directions. This is a linear program, and its dual gives the keeper's mix.

| | Kicker (L, C, R) | Keeper (L, C, R) | Scoring rate |
|---|---|---|---|
| Equilibrium | (0.547, 0, 0.453) | (0.427, 0, 0.573) | 0.737 |
| World Cup kicks | (0.455, 0.204, 0.341) | (0.462, 0.129, 0.409) | 0.699 |

The equilibrium kicker used the center in 6% of resamples.

Two checks on whether players behave this way:

- In equilibrium every direction a player uses should score equally often. Kickers scored on 69% to the left, 60% down the middle and 77% to the right. The gap is not significant ($p = 0.08$).
- The two choices should be independent. Keepers went the same way as the ball 46% of the time, against 38% if they were independent ($p = 0.026$). Some keepers may be reading the kicker, which this model doesn't allow.

## Pressure

A logistic regression of scoring on the state of the shootout finds nothing: $p = 0.57$ for trailing, $p = 0.66$ for the file's `Elimination` flag, $p = 0.88$ overall.

The flag mixes two situations, though: 17 where a miss loses and 19 where a goal wins. I worked out both kinds from the score (this also adds five kicks the flag leaves out).

![Scoring rate by what the kick could decide](figures/pressure.png)

The two kinds differ ($p = 0.0005$, Fisher's exact test). Against the 70% of all other kicks, the tests give $p = 0.014$ and $p = 0.018$. I split the flag after seeing the first regression, so treat this as a lead. It also doesn't show that pressure causes misses, since teams facing elimination may have weaker kickers. [Jordet and Hartman (2008)](https://nih.brage.unit.no/nih-xmlui/bitstream/11250/170403/1/Jordet%20JSportExerPsych%202008.pdf) found the same direction in an overlapping set of shootouts.

## Kicking first

![Chance that the team kicking first wins](figures/first_mover.png)

At each score the kicker plays for the chance of winning the shootout. Let $V_{goal}$ and $V_{miss}$ be that chance after a goal and after a miss. The payoff matrix is then $V_{miss} + (V_{goal} - V_{miss}) P$, and because a goal never hurts, the best mix is the same as for a single kick. So if one matrix $P$ applies at every score, strategy never changes during a shootout and the first team wins exactly half the time.

Any other answer has to come from scoring rates that vary with the score:

| Model | First team wins |
|---|---|
| Actual shootouts (exact binomial interval) | 50.0% [31.3, 68.7] |
| Equilibrium with a separate matrix for each score | 46.5% [36.0, 62.8] |
| Course regression: ABAB order | 53.6% [44.1, 61.9] |
| Course regression: ABBA order | 51.6% [47.1, 55.3] |
| Course regression: catch-up order | 52.1% [46.9, 59.0] |
| Rates by kind of kick: ABAB order | 52.8% [48.8, 56.4] |
| Rates by kind of kick: ABBA order | 51.3% [49.6, 53.8] |

The separate matrices have about 3.4 kicks in each cell, so their estimates are very noisy.

## Quantal response

Here players choose better options more often but not always, with precision $\lambda$: $x_i \propto \exp(\lambda (Py)_i)$ for the kicker, and the same with the sign reversed for the keeper. Zero is random play and large values approach the equilibrium.

The fit is $\lambda = 5.28$, with a likelihood interval of 3.11 to 7.87. That interval takes $P$ as known. Resampling $P$ as well widens it to 0 to 27, which says almost nothing about how precise players are. The model is also clearly rejected against the observed mixes. It puts 13% of shots and 26% of dives in the center, where players had 20% and 13%.

## Allowing for error in the payoffs

If each $P_{ij}$ can lie anywhere in its own 95% interval, the mix with the smallest worst-case regret is close to the equilibrium. My course version gave (0.544, 0, 0.456) with regret 0.357. It let one cell sit at both ends of its interval at once. The exact worst case is 0.275. Even with no estimation error it would be 0.171, because a keeper who guesses right hurts any mix.

## What changed from the course version

This began as my project for Game Theory (IEOR 4407) at Columbia in Fall 2025.

- The first fit gave $\lambda = 6.9$. The solver had stopped converging at exactly that value and returned what it had. The new solver raises an error unless it has converged.
- I had read the signs of the pressure coefficients as evidence and claimed a first-mover advantage. Neither holds up once intervals are added.
- I had simulated the fitted game and matched its value. That only checks the code, so I dropped it. The tests check instead that neither player can gain by deviating.

## Limits

- 279 kicks are few for nine cells. One cell has eight.
- All kickers and keepers are treated as identical. Left and right are not adjusted for the kicker's foot.
- Directions were coded by one person from video.
- Cell rates are pulled slightly toward one half (half a goal and half a miss added), which matters most in the separate matrices.
- The equilibrium counts a level score after ten kicks as an even chance.

## Run it

The data file isn't included because its license is listed as unknown. [data/README.md](data/README.md) says where to get it.

```bash
pip install -e ".[test]"
make test            # a few seconds; course-number checks are skipped without the data
make -j5 reproduce   # every result and figure
```

| Path | Contents |
|---|---|
| `src/penalty/` | Data loading, the one-kick game, quantal response, pressure, the full shootout |
| `scripts/` | One script per result, and `report.py` for the figures |
| `results/` | Every estimate, and `summary.json` with the numbers above |
| `tests/` | Includes checks of the shootout code against simulation and a full backward induction |

I used Python 3.12, NumPy 1.26 and SciPy 1.13. Other versions may change the last digits.

## How this was made

The question, the models and the first version of the code are from my course project. An AI agent (Claude, by Anthropic) rebuilt it as this package, added the intervals and checks, and wrote the tests and this README under my direction.

## License

MIT for the code. The data belong to their author.
