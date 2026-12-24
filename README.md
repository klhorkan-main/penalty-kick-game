# Penalty kicks as a zero-sum game

A kicker picks left, center or right, the keeper picks at the same moment, and the payoff is the chance of a goal. I estimated that chance for all nine combinations from 279 kicks in 30 World Cup shootouts (1982 to 2018), solved for the equilibrium, and put intervals on the main estimates.

![Observed and equilibrium mixes](figures/mixes.png)

In equilibrium both players avoid the center, and a goal is scored with probability 0.737 [0.684, 0.790]. The kickers sent 20% of shots down the middle. That isn't proof of a mistake: the 95% interval for the kicker's best share of center shots runs from zero to 23%.

| Question | Answer |
|---|---|
| Does a team that kicks first win more often? | Not detectably. First teams won 15 of 30, and every model's interval includes 50% |
| Does trailing hurt? | No detectable effect ($p = 0.57$) |
| Do deciding kicks differ? | Kicks to win the shootout went in 19 of 20 times, kicks to stay in it 9 of 21. I found this after the main analysis, so it needs new data |
| Does quantal response explain the center shots? | It can't be ruled out ($p = 0.07$) once the payoffs are allowed to be uncertain |

Brackets are 95% intervals. Unless noted, they come from resampling whole shootouts 2,000 times. The $p$-values treat kicks as independent, which kicks in one shootout may not be.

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
- The two choices should be independent. Keepers went the same way as the ball 46% of the time, against 38% if they were independent. A chi-square test on the full 3 by 3 table gives $p = 0.026$. Some keepers may be reading the kicker, which this model doesn't allow. Pooling right- and left-footed kickers, who favor different sides, could produce the same pattern.

## Pressure

A logistic regression of scoring on the state of the shootout finds nothing: $p = 0.57$ for trailing, $p = 0.66$ for the file's `Elimination` flag, $p = 0.88$ overall.

The flag mixes two situations, though: 17 where a miss loses and 19 where a goal wins. I worked out both kinds from the score (this also adds five kicks the flag leaves out).

![Scoring rate by what the kick could decide](figures/pressure.png)

The two kinds differ ($p = 0.0005$, Fisher's exact test). Against the 70% of all other kicks, the tests give $p = 0.014$ and $p = 0.018$. I split the flag after seeing the first regression and then made several comparisons, so treat this as a lead. Corrected for four comparisons, the first stays below 0.05 ($p = 0.002$) and the other two don't ($p = 0.057$ and $p = 0.070$). It also doesn't show that pressure causes misses, since teams facing elimination may have weaker kickers. [Jordet and Hartman (2008)](https://doi.org/10.1123/jsep.30.4.450) found the same direction in an overlapping set of shootouts.

## Kicking first

![Chance that the team kicking first wins](figures/first_mover.png)

At each score the kicker plays for the chance of winning the shootout. Let $V_{goal}$ and $V_{miss}$ be that chance after a goal and after a miss. The payoff matrix is then $V_{miss} + (V_{goal} - V_{miss}) P$, and because a goal never hurts, the best mix is the same as for a single kick. So if one matrix $P$ applies at every score, strategy never changes during a shootout and the first team wins exactly half the time.

Any other answer has to come from scoring rates that vary with the score:

| Model | First team wins | Course version |
|---|---|---|
| Actual shootouts (exact binomial interval) | 50.0% [31.3, 68.7] | |
| Equilibrium with a separate matrix for each team and score | 49.3% [35.5, 65.9] | 46.5% [36.0, 62.8] |
| Regression: ABAB order | 54.3% [41.7, 63.0] | 53.6% [44.1, 61.9] |
| Regression: ABBA order | 50.6% [49.1, 52.6] | 51.6% [47.1, 55.3] |
| Regression: catch-up order | 50.5% [49.4, 52.3] | 52.1% [46.9, 59.0] |
| Rates by kind of kick: ABAB order | 52.8% [48.8, 56.4] | |
| Rates by kind of kick: ABBA order | 51.3% [49.6, 53.8] | |
| Rates by kind of kick: catch-up order | 50.5% [49.9, 51.8] | |

The regression is the one from the last section. Its flag is applied only to kicks where a miss loses. With the flag split into its two kinds, the same regression gives the first team 48.7% under ABAB, so even the direction depends on the model.

Thirty shootouts can't settle this. If the first team truly won 60% of the time, a test on 30 would detect it only 18% of the time. [Apesteguia and Palacios-Huerta (2010)](https://doi.org/10.1257/aer.100.5.2548) report a first-mover advantage from a natural experiment of their own. The catch-up order is from [Brams and Ismail (2018)](https://doi.org/10.1137/16M1074540). No World Cup shootout here used it or ABBA, so those rows are extrapolations. ABBA swaps the order every round. Catch-up does too, unless the team kicking first missed and the other scored.

The separate matrices have about 3.4 kicks in each cell, and 7 of the 9 cases (team and lead) have an empty cell. The result then leans on what fills the gaps. The course version filled them with a scoring rate of one half, which is too low and moved the answer. I now use the rate from all kicks in the same cell.

## Quantal response

Here players choose better options more often but not always, with precision $\lambda$: $x_i \propto \exp(\lambda (Py)_i)$ for the kicker, and the same with the sign reversed for the keeper. Zero is random play and large values approach the equilibrium.

With the estimated $P$ taken as known, the fit is $\lambda = 5.28$, with a likelihood interval of 3.11 to 7.87. It puts 13% of shots and 26% of dives in the center, where players had 20% and 13%, and a test rejects the model.

That rejection doesn't hold up. $P$ comes from the same 279 kicks, and small errors in it move the predicted mixes a lot. In data simulated from a quantal response model, the same test rejects 74% of the time instead of 5%.

Fitting $P$ and $\lambda$ together gives $\lambda = 16$ and puts 20% of shots and 12% of dives in the center, close to what players did. The likelihood-ratio test then gives $p = 0.07$ from the chi-square table (3 degrees of freedom) and $p = 0.07$ by simulation. The model isn't rejected, but the data say little about how precise players are: resampling $P$ along with the kicks widens the interval for $\lambda$ to 0 to 27.

An earlier version of this page said the model was clearly rejected. That was wrong.

## Allowing for error in the payoffs

If each $P_{ij}$ can lie anywhere in its own 95% interval, the mix with the smallest worst-case regret (the most a kicker could lose by not knowing the true $P$ and the keeper's choice) is (0.492, 0, 0.508), with regret 0.275. The center stays out, and the sides are close to even. My course version gave (0.544, 0, 0.456) and 0.357, because it let one cell sit at both ends of its interval at once. Even with no estimation error the regret would be 0.171, because a keeper who guesses right hurts any mix.

## What changed from the course version

This began as my project for Game Theory (IEOR 4407) at Columbia in Fall 2025.

- The first fit gave $\lambda = 6.9$. The solver had stopped converging at exactly that value and returned what it had. The new solver raises an error unless it has converged.
- I had read the signs of the pressure coefficients as evidence and claimed a first-mover advantage. Neither holds up once intervals are added.
- The kicking-order models had mistakes in sudden death, and the catch-up order was wrong after a level round. The table above shows both versions.
- I had simulated the fitted game and matched its value. That only checks the code, so I dropped it. The tests check instead that neither player can gain by deviating.

## Limits

- At least one kick in the data file must be wrong. A shootout ends on its first deciding kick, but the file records 31 of them in 30 shootouts. The loader now warns about this. Removing any one deciding kick still gives $p = 0.001$ or less for the main contrast.
- 279 kicks are few for nine cells. One cell has eight.
- All kickers and keepers are treated as identical. Left and right are not adjusted for the kicker's foot.
- Directions were coded by one person from video.
- Cell rates in the one-kick game are pulled slightly toward one half (half a goal and half a miss added).
- The equilibrium counts a level score after ten kicks as an even chance.

## Run it

The data file isn't included because its license is listed as unknown. The tests and figures work without it, from the files in `results/`. To recompute the results, download `WorldCupShootouts.csv` from [Kaggle](https://www.kaggle.com/datasets/pablollanderos33/world-cup-penalty-shootouts) and put it in `data/`.

```bash
pip install -e ".[test]"
make test            # a few seconds; course-number checks are skipped without the data
make report          # rebuild the figures from results/
make -j5 reproduce   # recompute everything; needs the data file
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
