import budget_check
import check_holdout
import check_transfer
import convergence
import replicate
import stability
import transfer


def main() -> None:
    """Запускает второе исследование по результатам main.py и research.py."""
    transfer.run()
    transfer.run(exhaustive=True)
    replicate.main()
    convergence.main()
    stability.main()
    check_transfer.main()
    check_holdout.main()
    budget_check.main()


if __name__ == "__main__":
    main()
