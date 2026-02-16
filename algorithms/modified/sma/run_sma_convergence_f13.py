"""
Script para ejecutar convergencia SMA F13 (jaccard, sinusoidal)
"""
import multiprocessing as mp

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)

    from run_convergence import ConvergenceRunner

    runner = ConvergenceRunner(output_dir="convergence_results")

    result = runner.run_single(
        func_name="F13",
        chaotic_map="sinusoidal",
        diversity_metric="jaccard",
        num_runs=30,
        max_iters=1000,
        parallel=True
    )

    print("\n✅ SMA Modified F13 completado!")
