"""
FASE 1: Análisis Estadístico Completo para Applied Soft Computing
==================================================================
Tareas 1.1-1.3 del PAPER_2_JOURNAL_EXTENDED.md:
  1.3: Tabla completa F1-F30 (mediana, p-value, effect size, símbolo) × 6 algoritmos
  1.2: Effect Size (rank-biserial correlation para Wilcoxon)
  1.1: Friedman + Nemenyi test + Critical Difference diagram

Autor: Benjamín Serrano Barba
Fecha: Febrero 2026
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

BASE_DIR = Path("/Users/benjaminserranobarba/Desktop/Trabajo/Paper/Resultados")
OUTPUT_DIR = Path("/Users/benjaminserranobarba/Desktop/Trabajo/Paper/analisis_fase1_output")
OUTPUT_DIR.mkdir(exist_ok=True)

# 6 algoritmos con nombres de directorio
ALGORITHMS = {
    'GA':   'genetic',
    'PSO':  'pso',
    'BWO':  'black_widow',
    'SMA':  'slime',
    'EOA':  'earthworm',
    'MRFO': 'mantaraya',
}

# Mejor configuración por algoritmo (de la tabla maestra)
BEST_CONFIG = {
    'GA':   ('dimensionwise', 'chebyshev'),
    'PSO':  ('sokalsneath',   'chebyshev'),
    'BWO':  ('kulsinski',     'chebyshev'),
    'SMA':  ('jaccard',       'sinusoidal'),
    'EOA':  ('kulsinski',     'iterative'),
    'MRFO': ('jaccard',       'singer'),
}

FUNCTIONS = [f'F{i}' for i in range(1, 31)]
ALPHA = 0.05


# =============================================================================
# CARGA DE DATOS
# =============================================================================

def load_original(algo_key: str) -> pd.DataFrame:
    """Carga datos del algoritmo original."""
    algo_dir = ALGORITHMS[algo_key]
    files = sorted((BASE_DIR / algo_dir).glob(f"{algo_dir}_original_*.xlsx"))
    if not files:
        raise FileNotFoundError(f"No original file for {algo_key} in {algo_dir}")
    df = pd.read_excel(files[-1], sheet_name='Fitness', index_col=0)
    return df


def load_modified(algo_key: str, metric: str, chaotic_map: str) -> pd.DataFrame:
    """Carga datos de una combinación modificada."""
    algo_dir = ALGORITHMS[algo_key]
    pattern = f"{algo_dir}_modified_bayes_0.5_metric_{metric}_map_{chaotic_map}_*.xlsx"
    files = sorted((BASE_DIR / algo_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No modified file for {algo_key} ({metric}, {chaotic_map})")
    df = pd.read_excel(files[-1], sheet_name='Fitness', index_col=0)
    return df


# =============================================================================
# TAREA 1.3 + 1.2: Tabla F1-F30 con Wilcoxon + Effect Size
# =============================================================================

def rank_biserial_r(orig: np.ndarray, mod: np.ndarray):
    """
    Calcula rank-biserial correlation como effect size para Wilcoxon.
    r = 1 - (2W) / (n*(n+1)/2)  donde W es el estadístico menor.
    Clasificación: |r| < 0.1 negligible, < 0.3 small, < 0.5 medium, >= 0.5 large
    """
    diff = mod - orig
    nonzero = diff[diff != 0]
    n = len(nonzero)
    if n == 0:
        return 0.0, 'negligible'

    try:
        stat, _ = stats.wilcoxon(orig, mod, alternative='two-sided')
        # stat is the smaller of W+ and W-
        r = 1 - (2 * stat) / (n * (n + 1) / 2)
        # Make r negative when modified is worse (higher fitness = worse for minimization)
        if np.median(mod) > np.median(orig):
            r = -abs(r)
        else:
            r = abs(r)
    except Exception:
        return 0.0, 'negligible'

    abs_r = abs(r)
    if abs_r < 0.1:
        magnitude = 'negligible'
    elif abs_r < 0.3:
        magnitude = 'small'
    elif abs_r < 0.5:
        magnitude = 'medium'
    else:
        magnitude = 'large'

    return r, magnitude


def analyze_algorithm(algo_key: str):
    """
    Análisis completo F1-F30 para un algoritmo con su mejor configuración.
    Returns DataFrame with: Function, Median_Orig, Median_Mod, p-value, Symbol, Improvement%, r, Effect_Size
    """
    metric, chaotic_map = BEST_CONFIG[algo_key]
    orig_df = load_original(algo_key)
    mod_df = load_modified(algo_key, metric, chaotic_map)

    rows = []
    for func in FUNCTIONS:
        orig_vals = orig_df.loc[func].values.astype(float)
        mod_vals = mod_df.loc[func].values.astype(float)

        med_orig = np.median(orig_vals)
        med_mod = np.median(mod_vals)

        # Wilcoxon test
        diff = mod_vals - orig_vals
        if np.all(diff == 0):
            p_val = 1.0
            symbol = '='
        else:
            try:
                _, p_val = stats.wilcoxon(orig_vals, mod_vals, alternative='two-sided')
                if p_val < ALPHA:
                    symbol = '+' if med_mod < med_orig else '-'
                else:
                    symbol = '='
            except Exception:
                p_val = 1.0
                symbol = '='

        # Effect size
        r, magnitude = rank_biserial_r(orig_vals, mod_vals)

        # Improvement %
        if med_orig != 0:
            improv = (med_orig - med_mod) / abs(med_orig) * 100
        else:
            improv = 0.0

        rows.append({
            'Function': func,
            'Median_Original': med_orig,
            'Median_Modified': med_mod,
            'p_value': p_val,
            'Symbol': symbol,
            'Improvement_pct': improv,
            'r': r,
            'Effect_Size': magnitude,
        })

    return pd.DataFrame(rows)


def run_task_1_3_and_1_2():
    """Genera tablas F1-F30 para los 6 algoritmos + tabla resumen global."""
    print("\n" + "=" * 70)
    print("TAREA 1.3 + 1.2: Tablas F1-F30 con Effect Size")
    print("=" * 70)

    all_tables = {}
    summary_rows = []
    total_w, total_t, total_l = 0, 0, 0

    for algo in ALGORITHMS:
        metric, cmap = BEST_CONFIG[algo]
        print(f"\n  {algo} ({metric}, {cmap})...")

        df = analyze_algorithm(algo)
        all_tables[algo] = df

        w = (df['Symbol'] == '+').sum()
        t = (df['Symbol'] == '=').sum()
        l = (df['Symbol'] == '-').sum()
        total_w += w
        total_t += t
        total_l += l

        # Show losses for verification
        losses = df[df['Symbol'] == '-']['Function'].tolist()
        loss_str = ', '.join(losses) if losses else 'none'

        print(f"    W={w}, T={t}, L={l}  (losses: {loss_str})")

        # Save per-algorithm CSV
        df.to_csv(OUTPUT_DIR / f"tabla_completa_{algo}.csv", index=False)

        summary_rows.append({
            'Algorithm': algo,
            'Config': f"{metric} + {cmap}",
            'Win': w, 'Tie': t, 'Loss': l,
            'Win_Rate': f"{w/30*100:.1f}%",
        })

    # Global summary
    summary_rows.append({
        'Algorithm': 'TOTAL',
        'Config': '-',
        'Win': total_w, 'Tie': total_t, 'Loss': total_l,
        'Win_Rate': f"{total_w/(total_w+total_t+total_l)*100:.1f}%",
    })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT_DIR / "tabla_resumen_global.csv", index=False)

    print(f"\n  TOTAL: {total_w}W / {total_t}T / {total_l}L")
    print(f"  Expected: 59W / 119T / 2L")

    if total_w == 59 and total_t == 119 and total_l == 2:
        print("  *** VERIFICATION PASSED ***")
    else:
        print("  *** WARNING: MISMATCH WITH EXPECTED VALUES ***")

    return all_tables, summary_df


# =============================================================================
# TAREA 1.1: Friedman + Nemenyi + CD Diagram
# =============================================================================

def run_task_1_1(all_tables: dict):
    """
    Friedman + Nemenyi test.
    12 variantes: 6 original + 6 modified (best config).
    Each F1-F30 → median of 30 runs → 30 observations × 12 treatments.
    """
    print("\n" + "=" * 70)
    print("TAREA 1.1: Friedman + Nemenyi Test")
    print("=" * 70)

    # Build matrix: 30 functions × 12 variants
    # For each function, we use the median of 30 runs
    variant_names = []
    data_matrix = []  # will be list of arrays, each of length 30

    for algo in ALGORITHMS:
        # Original
        orig_df = load_original(algo)
        medians_orig = []
        for func in FUNCTIONS:
            medians_orig.append(np.median(orig_df.loc[func].values.astype(float)))
        data_matrix.append(medians_orig)
        variant_names.append(f"{algo}_Orig")

        # Modified (best config)
        metric, cmap = BEST_CONFIG[algo]
        mod_df = load_modified(algo, metric, cmap)
        medians_mod = []
        for func in FUNCTIONS:
            medians_mod.append(np.median(mod_df.loc[func].values.astype(float)))
        data_matrix.append(medians_mod)
        variant_names.append(f"{algo}_Mod")

    # data_matrix shape: 12 variants × 30 functions → transpose to 30 × 12
    data_array = np.array(data_matrix).T  # (30, 12)

    # Friedman test
    stat, p_value = stats.friedmanchisquare(*[data_array[:, i] for i in range(data_array.shape[1])])

    print(f"\n  Friedman chi-square = {stat:.4f}")
    print(f"  p-value = {p_value:.2e}")
    print(f"  Significant (p < 0.05): {'YES' if p_value < 0.05 else 'NO'}")

    # Compute average ranks (lower is better for minimization)
    ranks = np.zeros_like(data_array)
    for i in range(data_array.shape[0]):  # for each function
        ranks[i] = stats.rankdata(data_array[i])  # rank across 12 variants
    avg_ranks = ranks.mean(axis=0)

    # Sort by average rank
    rank_order = np.argsort(avg_ranks)
    print(f"\n  Average Rankings (lower = better):")
    for idx in rank_order:
        print(f"    {variant_names[idx]:15s}: {avg_ranks[idx]:.2f}")

    # Save Friedman results
    with open(OUTPUT_DIR / "friedman_results.txt", 'w') as f:
        f.write("Friedman Test Results\n")
        f.write("=" * 50 + "\n")
        f.write(f"Number of treatments (k): {data_array.shape[1]}\n")
        f.write(f"Number of observations (n): {data_array.shape[0]}\n")
        f.write(f"Friedman chi-square: {stat:.4f}\n")
        f.write(f"p-value: {p_value:.2e}\n")
        f.write(f"Significant (alpha=0.05): {'YES' if p_value < 0.05 else 'NO'}\n\n")
        f.write("Average Rankings (lower = better):\n")
        f.write("-" * 40 + "\n")
        for idx in rank_order:
            f.write(f"  {variant_names[idx]:15s}: {avg_ranks[idx]:.2f}\n")

    # Nemenyi post-hoc test
    import scikit_posthocs as sp

    # sp.posthoc_nemenyi_friedman expects (n_observations, k_treatments)
    nemenyi_result = sp.posthoc_nemenyi_friedman(data_array)
    nemenyi_result.columns = variant_names
    nemenyi_result.index = variant_names

    print(f"\n  Nemenyi p-values saved to nemenyi_pvalues.csv")
    nemenyi_result.to_csv(OUTPUT_DIR / "nemenyi_pvalues.csv")

    # Generate Critical Difference diagram (Demšar style)
    _generate_cd_diagram(avg_ranks, variant_names, nemenyi_result,
                         data_array.shape[0], data_array.shape[1])

    return stat, p_value, avg_ranks, variant_names


def _generate_cd_diagram(avg_ranks, names, nemenyi_pvalues, n, k):
    """
    Generate standard Demšar-style Critical Difference (CD) diagram
    using scikit-posthocs built-in implementation.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import scikit_posthocs as sp

    # Compute CD for reference
    q_alpha_table = {
        2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
        7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219,
        12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391,
    }
    q_alpha = q_alpha_table.get(k, 3.268)
    cd = q_alpha * np.sqrt(k * (k + 1) / (6 * n))

    print(f"\n  Critical Difference (CD) = {cd:.3f}")
    print(f"  (q_alpha={q_alpha}, k={k}, n={n})")

    # Save CD value
    with open(OUTPUT_DIR / "friedman_results.txt", 'a') as f:
        f.write(f"\nNemenyi Critical Difference\n")
        f.write("-" * 40 + "\n")
        f.write(f"  q_alpha (k={k}, alpha=0.05): {q_alpha}\n")
        f.write(f"  CD = {cd:.3f}\n")
        f.write(f"  Groups not significantly different if |rank_i - rank_j| < {cd:.3f}\n")

    # Prepare ranks as pandas Series (required by scikit-posthocs)
    ranks_series = pd.Series(dict(zip(names, avg_ranks)))

    # Standard Demšar-style CD diagram via scikit-posthocs
    fig, ax = plt.subplots(figsize=(12, 5), dpi=150)

    sp.critical_difference_diagram(
        ranks_series,
        nemenyi_pvalues,
        alpha=0.05,
        ax=ax,
        label_fmt_left='{label} ({rank:.2f})',
        label_fmt_right='({rank:.2f}) {label}',
        label_props={'fontsize': 9, 'fontweight': 'bold'},
        marker_props={'s': 80, 'marker': 'o', 'edgecolors': 'k',
                      'facecolors': 'white', 'linewidths': 1.5, 'zorder': 5},
        elbow_props={'color': 'black', 'linewidth': 1.0},
        crossbar_props={'color': 'black', 'linewidth': 4},
    )

    ax.set_title(
        f'Critical Difference Diagram (CD = {cd:.2f}, Nemenyi post-hoc, '
        r'$\alpha$ = 0.05)',
        fontsize=12, fontweight='bold', pad=15,
    )

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "cd_diagram.pdf", bbox_inches='tight', dpi=300)
    fig.savefig(OUTPUT_DIR / "cd_diagram.png", bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"  CD diagram saved to cd_diagram.pdf and cd_diagram.png")


# =============================================================================
# GENERACIÓN DE TABLAS LATEX
# =============================================================================

def generate_latex_tables(all_tables: dict, summary_df: pd.DataFrame):
    """Genera tablas LaTeX listas para el paper."""
    print("\n" + "=" * 70)
    print("Generando tablas LaTeX...")
    print("=" * 70)

    lines = []
    lines.append("% Auto-generated by analisis_estadistico_fase1.py")
    lines.append(f"% Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # Per-algorithm tables
    for algo in ALGORITHMS:
        metric, cmap = BEST_CONFIG[algo]
        df = all_tables[algo]

        lines.append(f"% === {algo} ({metric} + {cmap}) ===")
        lines.append(r"\begin{table}[htbp]")
        lines.append(r"\centering")
        lines.append(r"\caption{Detailed results for " + algo + f" with {metric} metric and {cmap} map. "
                     r"Symbol: $+$ (modified significantly better), $=$ (no significant difference), "
                     r"$-$ (original significantly better).}")
        lines.append(r"\label{tab:detailed_" + algo.lower() + "}")
        lines.append(r"\scriptsize")
        lines.append(r"\begin{tabular}{lrrcrrrr}")
        lines.append(r"\toprule")
        lines.append(r"Func. & Median Orig. & Median Mod. & Symbol & $p$-value & Impr.\% & $r$ & Effect \\")
        lines.append(r"\midrule")

        for _, row in df.iterrows():
            sym_tex = {'+': '$+$', '=': '$=$', '-': '$-$'}.get(row['Symbol'], row['Symbol'])
            p_str = f"{row['p_value']:.3f}" if row['p_value'] >= 0.001 else f"{row['p_value']:.1e}"
            lines.append(
                f"{row['Function']} & {row['Median_Original']:.2e} & {row['Median_Modified']:.2e} & "
                f"{sym_tex} & {p_str} & {row['Improvement_pct']:.1f} & {row['r']:.3f} & {row['Effect_Size']} \\\\"
            )

        # W/T/L summary row
        w = (df['Symbol'] == '+').sum()
        t = (df['Symbol'] == '=').sum()
        l = (df['Symbol'] == '-').sum()
        lines.append(r"\midrule")
        lines.append(f"\\multicolumn{{8}}{{l}}{{W/T/L: {w}/{t}/{l}}} \\\\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")
        lines.append("")

    # Global summary table
    lines.append("% === Global Summary ===")
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Summary of Win/Tie/Loss results for all algorithms using their best configuration.}")
    lines.append(r"\label{tab:global_summary}")
    lines.append(r"\begin{tabular}{llcccc}")
    lines.append(r"\toprule")
    lines.append(r"Algorithm & Best Configuration & Win & Tie & Loss & Win Rate \\")
    lines.append(r"\midrule")

    for _, row in summary_df.iterrows():
        algo_str = row['Algorithm']
        if algo_str == 'TOTAL':
            lines.append(r"\midrule")
        lines.append(
            f"{algo_str} & {row['Config']} & {row['Win']} & {row['Tie']} & {row['Loss']} & {row['Win_Rate']} \\\\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    latex_content = '\n'.join(lines)
    with open(OUTPUT_DIR / "tablas_latex.tex", 'w') as f:
        f.write(latex_content)

    print(f"  Saved to tablas_latex.tex")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("FASE 1: ANÁLISIS ESTADÍSTICO COMPLETO")
    print(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Task 1.3 + 1.2: Complete tables with effect size
    all_tables, summary_df = run_task_1_3_and_1_2()

    # Task 1.1: Friedman + Nemenyi
    friedman_stat, friedman_p, avg_ranks, variant_names = run_task_1_1(all_tables)

    # LaTeX tables
    generate_latex_tables(all_tables, summary_df)

    print("\n" + "=" * 70)
    print("FASE 1 COMPLETADA")
    print(f"Outputs en: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
