# Nonisothermal gTD benchmark scripts

This folder contains reduced Python scripts aligned with the manuscript's numerical section.

## Scripts
- `benchmark_a.py`: manufactured augmented-state exactness tests (A1, A2, A3)
- `benchmark_b.py`: fractured thermal front with fixed aperture (reduced demonstrator)
- `benchmark_c.py`: fractured thermal front with evolving aperture (reduced demonstrator)
- `run_all_benchmarks.py`: runs all three benchmark scripts

## Notes
- Benchmark A is the main theorem-verification script.
- Benchmarks B/C are reduced demonstrators of the workflow and outputs described in the paper. They are not full Newton/phase-pressure reservoir simulators.
- Each script writes CSV files and figures in both PNG and PDF formats under `outputs/`.

## Run
python run_all_benchmarks.py
