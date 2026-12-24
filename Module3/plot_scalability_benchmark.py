"""Compatibility entry point for the matched Chennai benchmark."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from Module3.benchmarks import run_benchmark, statistics, plot_results

def run_scalability_experiment():
    statistics.main()
    plot_results.main()

if __name__ == "__main__":
    run_scalability_experiment()
