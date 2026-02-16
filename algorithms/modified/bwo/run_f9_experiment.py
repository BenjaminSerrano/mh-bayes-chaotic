#!/usr/bin/env python3
"""Script para ejecutar experimento F9 con BWO Modified."""

import sys
sys.stdout.reconfigure(line_buffering=True)

from run_convergence import ConvergenceRunner

if __name__ == "__main__":
    print("Iniciando experimento BWO F9...", flush=True)
    runner = ConvergenceRunner(output_dir='convergence_results')
    runner.run_single('F9', 'chebyshev', 'kulsinski', num_runs=30, max_iters=1000, parallel=False)
    print("Experimento completado!", flush=True)
