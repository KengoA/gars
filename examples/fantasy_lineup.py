"""Fantasy NBA lineup optimization example using gars."""

import numpy as np
from gars import GA, GAConfig

# Sample player pool: (name, eligible_positions, salary, projected_fpts)
PLAYERS = [
    ("Luka Doncic", {"PG", "G", "UTIL"}, 11200, 61.5),
    ("Shai Gilgeous-Alexander", {"PG", "G", "UTIL"}, 10800, 57.2),
    ("Tyrese Haliburton", {"PG", "G", "UTIL"}, 8900, 44.8),
    ("Derrick White", {"PG", "SG", "G", "UTIL"}, 6800, 34.5),
    ("Anthony Edwards", {"SG", "SF", "G", "F", "UTIL"}, 9400, 48.0),
    ("Devin Booker", {"SG", "G", "UTIL"}, 9100, 46.2),
    ("Alex Caruso", {"SG", "SF", "G", "F", "UTIL"}, 4700, 24.8),
    ("Grayson Allen", {"SG", "G", "UTIL"}, 4400, 22.4),
    ("Jayson Tatum", {"SF", "PF", "F", "UTIL"}, 10100, 51.4),
    ("Franz Wagner", {"SF", "PF", "F", "UTIL"}, 8200, 41.6),
    ("Trey Murphy III", {"SF", "PF", "F", "UTIL"}, 5900, 30.2),
    ("Kelly Oubre Jr.", {"SF", "F", "UTIL"}, 5100, 26.5),
    ("Giannis Antetokounmpo", {"PF", "C", "F", "UTIL"}, 11500, 62.0),
    ("Paolo Banchero", {"PF", "F", "UTIL"}, 8600, 43.5),
    ("Aaron Gordon", {"PF", "F", "UTIL"}, 6000, 30.8),
    ("Naz Reid", {"PF", "C", "F", "UTIL"}, 5400, 28.4),
    ("Nikola Jokic", {"C", "UTIL"}, 11800, 64.5),
    ("Victor Wembanyama", {"C", "PF", "F", "UTIL"}, 10600, 56.0),
    ("Jarrett Allen", {"C", "UTIL"}, 7100, 36.8),
    ("Dereck Lively II", {"C", "UTIL"}, 4600, 24.2),
]

ROSTER_SLOTS = ["PG", "SG", "SF", "PF", "C", "G", "F", "UTIL"]
SALARY_CAP = 50000.0


def main() -> None:
    salaries = np.array([p[2] for p in PLAYERS], dtype=float)
    fpts = np.array([p[3] for p in PLAYERS], dtype=float)

    # Each roster slot only allows player IDs eligible for that position.
    slots = [
        [idx for idx, (_, pos, _, _) in enumerate(PLAYERS) if role in pos]
        for role in ROSTER_SLOTS
    ]

    def score_batch(pop: list[list[int]]) -> list[float]:
        arr = np.asarray(pop, dtype=int)
        sal = salaries[arr].sum(axis=1)
        pts = fpts[arr].sum(axis=1)
        return np.where(sal <= SALARY_CAP, pts, SALARY_CAP - sal).tolist()

    ga = GA(
        slots,
        GAConfig(
            n_pop=1000,
            n_gen=40,
            n_breed=400,
            n_mutate=400,
            n_compound=3,
            unique=True,
            seed=42,
        ),
    )
    res = ga.fit(fitness_batch=score_batch)

    top_lineups, top_scores = res.top_n(3, min_diff=2)
    for rank, (lineup, score) in enumerate(zip(top_lineups, top_scores), start=1):
        total_sal = int(salaries[lineup].sum())
        print(f"=== Lineup #{rank} | FPTS: {score:.1f} | Salary: ${total_sal:,} ===")
        for role, pid in zip(ROSTER_SLOTS, lineup):
            name, _, sal, pts = PLAYERS[pid]
            print(f"  {role:<4} {name:<25} ${sal:>5,}  {pts:>4.1f}")


if __name__ == "__main__":
    main()
