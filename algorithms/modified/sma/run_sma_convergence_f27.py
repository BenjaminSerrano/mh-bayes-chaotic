"""
Script para ejecutar convergencia SMA F27 (jaccard, sinusoidal)
"""
import multiprocessing as mp

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)

    from run_convergence import ConvergenceRunner

    # Ejecutar SMA Modified con la mejor combinación: (jaccard, sinusoidal)
    # Función F27: 152.8% mejora
    runner = ConvergenceRunner(output_dir="convergence_results")

    result = runner.run_single(
        func_name="F27",
        chaotic_map="sinusoidal",
        diversity_metric="jaccard",
        num_runs=30,
        max_iters=1000,
        parallel=True
    )

    print("\n✅ SMA Modified F27 completado!")
