from benchmark_a import run_case
from benchmark_b import run_benchmark_B
from benchmark_c import run_benchmark_C
from benchmark_common import exact_model_A1, mixed_nonexact_model_A2, fully_nonexact_model_A3
from plots_and_io import ensure_dir
import os


if __name__ == '__main__':
    base = os.path.join(os.path.dirname(__file__), 'outputs')
    ensure_dir(base)
    # Benchmark A
    for name, model in [('A1_exact', exact_model_A1()), ('A2_mixed_nonexact', mixed_nonexact_model_A2()), ('A3_fully_nonexact', fully_nonexact_model_A3())]:
        run_case(name, model, os.path.join(base, 'benchmark_A', name))
    # Benchmark B and C
    run_benchmark_B(outdir=os.path.join(base, 'benchmark_B'))
    run_benchmark_C(outdir=os.path.join(base, 'benchmark_C'))
    print('All benchmarks completed. See outputs/.')
