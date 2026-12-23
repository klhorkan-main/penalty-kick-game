# Data

The scripts need `WorldCupShootouts.csv` in this folder. Download it from [Kaggle](https://www.kaggle.com/datasets/pablollanderos33/world-cup-penalty-shootouts) (free account). Pablo L. Landeros built it by watching every kick in the World Cup shootouts from 1982 to 2018.

Kaggle lists the license as "Unknown", so the file isn't included here. The `results/` folder holds only totals and estimates.

| Column used | Meaning |
|---|---|
| `Game_id`, `Penalty_Number`, `Team` | Shootout, position in the kicking order, kicking team |
| `Zone` | Where the shot was aimed: 1 to 9, left to right and top to bottom |
| `Keeper` | Where the keeper went: L, C or R |
| `Goal` | 1 if the kick went in |
| `Elimination` | 1 if the kick could decide the shootout |
