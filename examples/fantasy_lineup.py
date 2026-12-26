"""Fantasy NBA lineup optimization example using gars Expression IR (no NumPy needed)."""

from gars import DiscreteConfig, DiscreteGA, genes

# Sample player pool: (name, team, eligible_positions, salary, projected_fpts)
PLAYERS: list[tuple[str, str, set[str], int, float]] = [
    ("Luka Doncic", "DAL", {"PG", "G", "UTIL"}, 11200, 61.5),
    ("Shai Gilgeous-Alexander", "OKC", {"PG", "G", "UTIL"}, 10800, 57.2),
    ("Tyrese Haliburton", "IND", {"PG", "G", "UTIL"}, 8900, 44.8),
    ("Derrick White", "BOS", {"PG", "SG", "G", "UTIL"}, 6800, 34.5),
    ("Anthony Edwards", "MIN", {"SG", "SF", "G", "F", "UTIL"}, 9400, 48.0),
    ("Devin Booker", "PHX", {"SG", "G", "UTIL"}, 9100, 46.2),
    ("Alex Caruso", "OKC", {"SG", "SF", "G", "F", "UTIL"}, 4700, 24.8),
    ("Grayson Allen", "PHX", {"SG", "G", "UTIL"}, 4400, 22.4),
    ("Jayson Tatum", "BOS", {"SF", "PF", "F", "UTIL"}, 10100, 51.4),
    ("Franz Wagner", "ORL", {"SF", "PF", "F", "UTIL"}, 8200, 41.6),
    ("Trey Murphy III", "NOP", {"SF", "PF", "F", "UTIL"}, 5900, 30.2),
    ("Kelly Oubre Jr.", "PHI", {"SF", "F", "UTIL"}, 5100, 26.5),
    ("Giannis Antetokounmpo", "MIL", {"PF", "C", "F", "UTIL"}, 11500, 62.0),
    ("Paolo Banchero", "ORL", {"PF", "F", "UTIL"}, 8600, 43.5),
    ("Aaron Gordon", "DEN", {"PF", "F", "UTIL"}, 6000, 30.8),
    ("Naz Reid", "MIN", {"PF", "C", "F", "UTIL"}, 5400, 28.4),
    ("Nikola Jokic", "DEN", {"C", "UTIL"}, 11800, 64.5),
    ("Victor Wembanyama", "SAS", {"C", "PF", "F", "UTIL"}, 10600, 56.0),
    ("Jarrett Allen", "CLE", {"C", "UTIL"}, 7100, 36.8),
    ("Dereck Lively II", "DAL", {"C", "UTIL"}, 4600, 24.2),
]

ROSTER_SLOTS = ["PG", "SG", "SF", "PF", "C", "G", "F", "UTIL"]
SALARY_CAP = 50000.0
MAX_PER_TEAM = 2.0
MIN_DISTINCT_TEAMS = 4.0


def main() -> None:
    salaries = [float(p[3]) for p in PLAYERS]
    fpts = [float(p[4]) for p in PLAYERS]
    unique_teams = sorted({p[1] for p in PLAYERS})
    team_ids = [unique_teams.index(p[1]) for p in PLAYERS]

    # Each roster slot only allows player IDs eligible for that position.
    slots = [
        [idx for idx, (_, _, pos, _, _) in enumerate(PLAYERS) if role in pos]
        for role in ROSTER_SLOTS
    ]

    pts_expr = genes.sum_lookup(fpts)
    sal_expr = genes.sum_lookup(salaries)

    ga = DiscreteGA(
        slots,
        DiscreteConfig(
            n_pop=1000,
            n_gen=40,
            n_breed=400,
            n_mutate=400,
            n_compound=3,
            unique=True,
            seed=42,
        ),
    )
    res = ga.fit(
        fitness_expr=pts_expr,
        constraints_expr=[
            sal_expr - SALARY_CAP,
            genes.group_count_max(team_ids) - MAX_PER_TEAM,
            MIN_DISTINCT_TEAMS - genes.count_distinct(team_ids),
        ],
    )

    top_lineups, top_scores = res.top_n(3, min_diff=2, by_set=True)
    batch_salaries = sal_expr.eval_batch(top_lineups)
    for rank, (lineup, score, total_sal) in enumerate(
        zip(top_lineups, top_scores, batch_salaries), start=1
    ):
        n_teams = len({PLAYERS[pid][1] for pid in lineup})
        print(
            f"=== Lineup #{rank} | FPTS: {score:.1f} | "
            f"Salary: ${int(total_sal):,} | Teams: {n_teams} ==="
        )
        for role, pid in zip(ROSTER_SLOTS, lineup):
            name, team, _, s, fp = PLAYERS[pid]
            print(f"  {role:<4} {name:<25} ({team}) ${s:>5,}  {fp:>4.1f}")


if __name__ == "__main__":
    main()
