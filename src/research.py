import analyze
import benchmark
import diagnostics
import predict
import summary


def main() -> None:
    """Сначала строит прогноз, затем получает эталонные исходы и проверяет прогноз."""
    predict.main()
    benchmark.main()
    analyze.main()
    summary.main()
    diagnostics.main()


if __name__ == "__main__":
    main()
