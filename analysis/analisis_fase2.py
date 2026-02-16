"""
FASE 2: Validación Estadística
==============================
Este script realiza:
1. Wilcoxon signed-rank tests (original vs modified)
2. Genera tabla Mean ± Std
3. Genera tabla Win/Tie/Loss
4. Identifica las mejores combinaciones por algoritmo

Autor: Benjamín Serrano Barba
Fecha: Enero 2026
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
import warnings
from typing import Dict, List, Tuple
import re
from datetime import datetime

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

# Directorio base de resultados
BASE_DIR = Path("/Users/benjaminserranobarba/Desktop/Trabajo/Paper/Resultados")

# Algoritmos disponibles
ALGORITHMS = {
    'pso': 'pso',
    'bwo': 'black_widow',
    'ga': 'genetic',
    'sma': 'slime'
}

# Mapas caóticos
CHAOTIC_MAPS = [
    'chebyshev', 'circle', 'gauss', 'intermittency', 'iterative',
    'liebovitch', 'logistic', 'piecewise', 'sawtooth', 'sine',
    'singer', 'sinusoidal', 'tent'
]

# Métricas de diversidad
DIVERSITY_METRICS = [
    'dice', 'dimensionwise', 'dimensionwise_enhanced', 'hamming',
    'jaccard', 'kulsinski', 'rogerstanimoto', 'russellrao',
    'sokalmichener', 'sokalsneath', 'yule'
]

# Funciones CEC2017
FUNCTIONS = [f'F{i}' for i in range(1, 31)]

# Nivel de significancia
ALPHA = 0.05


# =============================================================================
# FUNCIONES DE CARGA DE DATOS
# =============================================================================

def load_original_data(algorithm: str) -> pd.DataFrame:
    """Carga los datos del algoritmo original."""
    algo_dir = ALGORITHMS[algorithm]
    pattern = f"{algo_dir}_original_*.xlsx"
    files = list((BASE_DIR / algo_dir).glob(pattern))

    if not files:
        raise FileNotFoundError(f"No se encontró archivo original para {algorithm}")

    # Tomar el más reciente
    file = sorted(files)[-1]
    df = pd.read_excel(file, sheet_name='Fitness', index_col=0)
    return df


def load_modified_data(algorithm: str, metric: str, chaotic_map: str) -> pd.DataFrame:
    """Carga los datos de una combinación específica."""
    algo_dir = ALGORITHMS[algorithm]
    pattern = f"{algo_dir}_modified_bayes_0.5_metric_{metric}_map_{chaotic_map}_*.xlsx"
    files = list((BASE_DIR / algo_dir).glob(pattern))

    if not files:
        return None

    # Tomar el más reciente
    file = sorted(files)[-1]
    df = pd.read_excel(file, sheet_name='Fitness', index_col=0)
    return df


def get_available_combinations(algorithm: str) -> List[Tuple[str, str]]:
    """Obtiene todas las combinaciones disponibles para un algoritmo."""
    algo_dir = ALGORITHMS[algorithm]
    files = list((BASE_DIR / algo_dir).glob("*_modified_bayes_*.xlsx"))

    combinations = set()
    for f in files:
        # Extraer metric y map del nombre (pattern: metric_XXX_map_YYY_YYYYMMDD)
        match = re.search(r'metric_([a-z_]+)_map_([a-z]+)_\d{8}', f.name)
        if match:
            metric, chaotic_map = match.groups()
            combinations.add((metric, chaotic_map))

    return sorted(list(combinations))


# =============================================================================
# ANÁLISIS ESTADÍSTICO
# =============================================================================

def wilcoxon_test(original: np.ndarray, modified: np.ndarray) -> Tuple[float, float, str]:
    """
    Realiza Wilcoxon signed-rank test.

    Returns:
        p_value: valor p del test
        effect: diferencia de medianas (negativo = modified es mejor para minimización)
        result: '+' (modified mejor), '=' (empate), '-' (original mejor)
    """
    # Calcular diferencias
    diff = modified - original

    # Si todas las diferencias son 0, es empate
    if np.all(diff == 0):
        return 1.0, 0.0, '='

    try:
        # Wilcoxon test (two-sided)
        stat, p_value = stats.wilcoxon(original, modified, alternative='two-sided')

        # Determinar dirección
        median_orig = np.median(original)
        median_mod = np.median(modified)
        effect = median_mod - median_orig  # Negativo = modified es mejor

        if p_value < ALPHA:
            # Diferencia significativa
            if median_mod < median_orig:
                result = '+'  # Modified es significativamente mejor
            else:
                result = '-'  # Original es significativamente mejor
        else:
            result = '='  # No hay diferencia significativa

        return p_value, effect, result

    except Exception as e:
        # En caso de error (ej: todos los valores iguales)
        return 1.0, 0.0, '='


def analyze_combination(algorithm: str, metric: str, chaotic_map: str,
                        original_df: pd.DataFrame) -> Dict:
    """
    Analiza una combinación específica contra el original.

    Returns:
        Diccionario con resultados por función y resumen Win/Tie/Loss
    """
    modified_df = load_modified_data(algorithm, metric, chaotic_map)

    if modified_df is None:
        return None

    results = {
        'algorithm': algorithm,
        'metric': metric,
        'chaotic_map': chaotic_map,
        'functions': {},
        'win': 0,
        'tie': 0,
        'loss': 0
    }

    for func in FUNCTIONS:
        if func not in original_df.index or func not in modified_df.index:
            continue

        orig_values = original_df.loc[func].values.astype(float)
        mod_values = modified_df.loc[func].values.astype(float)

        p_value, effect, result = wilcoxon_test(orig_values, mod_values)

        results['functions'][func] = {
            'orig_mean': np.mean(orig_values),
            'orig_std': np.std(orig_values),
            'mod_mean': np.mean(mod_values),
            'mod_std': np.std(mod_values),
            'p_value': p_value,
            'effect': effect,
            'result': result,
            'improvement_pct': ((np.median(orig_values) - np.median(mod_values)) /
                               abs(np.median(orig_values)) * 100) if np.median(orig_values) != 0 else 0
        }

        if result == '+':
            results['win'] += 1
        elif result == '=':
            results['tie'] += 1
        else:
            results['loss'] += 1

    results['total_functions'] = len(results['functions'])
    results['win_rate'] = results['win'] / results['total_functions'] * 100 if results['total_functions'] > 0 else 0

    return results


def find_best_combinations(algorithm: str, top_n: int = 5) -> List[Dict]:
    """
    Encuentra las mejores combinaciones para un algoritmo.

    Criterio: Mayor número de wins, luego menor número de losses
    """
    print(f"\n{'='*60}")
    print(f"Analizando {algorithm.upper()}...")
    print(f"{'='*60}")

    original_df = load_original_data(algorithm)
    combinations = get_available_combinations(algorithm)

    print(f"Combinaciones disponibles: {len(combinations)}")

    all_results = []
    for i, (metric, chaotic_map) in enumerate(combinations):
        if (i + 1) % 20 == 0:
            print(f"  Procesando {i+1}/{len(combinations)}...")

        result = analyze_combination(algorithm, metric, chaotic_map, original_df)
        if result:
            all_results.append(result)

    # Ordenar por: wins (desc), losses (asc), win_rate (desc)
    all_results.sort(key=lambda x: (-x['win'], x['loss'], -x['win_rate']))

    return all_results[:top_n]


# =============================================================================
# GENERACIÓN DE TABLAS
# =============================================================================

def generate_mean_std_table(results: Dict, functions: List[str] = None) -> pd.DataFrame:
    """
    Genera tabla Mean ± Std con símbolos +/=/- para una combinación.
    """
    if functions is None:
        functions = FUNCTIONS

    rows = []
    for func in functions:
        if func not in results['functions']:
            continue

        f_data = results['functions'][func]

        # Formatear con notación científica si es necesario
        orig_str = f"{f_data['orig_mean']:.2e}±{f_data['orig_std']:.2e}"
        mod_str = f"{f_data['mod_mean']:.2e}±{f_data['mod_std']:.2e}"

        rows.append({
            'Function': func,
            'Original': orig_str,
            'Modified': mod_str,
            'Symbol': f_data['result'],
            'p-value': f"{f_data['p_value']:.4f}",
            'Improvement%': f"{f_data['improvement_pct']:.1f}%"
        })

    return pd.DataFrame(rows)


def generate_win_tie_loss_summary(all_algorithm_results: Dict) -> pd.DataFrame:
    """
    Genera tabla resumen Win/Tie/Loss para todos los algoritmos.
    """
    rows = []
    total_win, total_tie, total_loss = 0, 0, 0

    for algo, results in all_algorithm_results.items():
        if results:
            best = results[0]  # Mejor combinación
            rows.append({
                'Algorithm': algo.upper(),
                'Best Combination': f"({best['metric']}, {best['chaotic_map']})",
                'Win (+)': best['win'],
                'Tie (=)': best['tie'],
                'Loss (-)': best['loss'],
                'Win Rate': f"{best['win_rate']:.1f}%"
            })
            total_win += best['win']
            total_tie += best['tie']
            total_loss += best['loss']

    # Agregar fila de totales
    rows.append({
        'Algorithm': 'TOTAL',
        'Best Combination': '-',
        'Win (+)': total_win,
        'Tie (=)': total_tie,
        'Loss (-)': total_loss,
        'Win Rate': f"{total_win/(total_win+total_tie+total_loss)*100:.1f}%" if (total_win+total_tie+total_loss) > 0 else "0%"
    })

    return pd.DataFrame(rows)


def generate_detailed_report(algorithm: str, results: Dict,
                            selected_functions: List[str] = None) -> str:
    """
    Genera un reporte detallado en formato markdown.
    """
    if selected_functions is None:
        selected_functions = ['F2', 'F3', 'F5', 'F10', 'F11', 'F14', 'F26', 'F28']

    report = []
    report.append(f"# Resultados Estadísticos - {algorithm.upper()}")
    report.append(f"\n**Combinación:** ({results['metric']}, {results['chaotic_map']})")
    report.append(f"\n**Resumen:** Win={results['win']}, Tie={results['tie']}, Loss={results['loss']}")
    report.append(f"\n**Win Rate:** {results['win_rate']:.1f}%")

    report.append("\n\n## Tabla de Resultados (Funciones Seleccionadas)\n")
    report.append("| Function | Original | Modified | Symbol | p-value | Improvement |")
    report.append("|----------|----------|----------|--------|---------|-------------|")

    for func in selected_functions:
        if func in results['functions']:
            f = results['functions'][func]
            report.append(f"| {func} | {f['orig_mean']:.2e}±{f['orig_std']:.2e} | "
                         f"{f['mod_mean']:.2e}±{f['mod_std']:.2e} | {f['result']} | "
                         f"{f['p_value']:.4f} | {f['improvement_pct']:.1f}% |")

    return '\n'.join(report)


# =============================================================================
# ANÁLISIS ESPECÍFICO POR FUNCIONES
# =============================================================================

def analyze_specific_functions(algorithm: str, metric: str, chaotic_map: str,
                               functions: List[str]) -> pd.DataFrame:
    """
    Analiza combinación específica solo para las funciones seleccionadas.
    """
    original_df = load_original_data(algorithm)
    result = analyze_combination(algorithm, metric, chaotic_map, original_df)

    if result is None:
        return None

    return generate_mean_std_table(result, functions)


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Ejecuta el análisis completo de Fase 2."""

    print("="*70)
    print("FASE 2: VALIDACIÓN ESTADÍSTICA")
    print("="*70)
    print(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Nivel de significancia: α = {ALPHA}")

    # Funciones seleccionadas para el paper
    selected_functions = ['F2', 'F3', 'F5', 'F10', 'F11', 'F14', 'F26', 'F28']

    # Analizar cada algoritmo disponible
    all_results = {}

    for algo_short, algo_dir in ALGORITHMS.items():
        try:
            # Verificar si hay datos
            if not (BASE_DIR / algo_dir).exists():
                print(f"\n⚠️  Directorio no encontrado: {algo_dir}")
                continue

            best_combinations = find_best_combinations(algo_short, top_n=5)
            all_results[algo_short] = best_combinations

            if best_combinations:
                print(f"\n📊 Top 5 combinaciones para {algo_short.upper()}:")
                for i, r in enumerate(best_combinations, 1):
                    print(f"   {i}. ({r['metric']}, {r['chaotic_map']}): "
                          f"W={r['win']}, T={r['tie']}, L={r['loss']} "
                          f"(Win Rate: {r['win_rate']:.1f}%)")

        except FileNotFoundError as e:
            print(f"\n⚠️  {e}")
            continue

    # Generar tabla Win/Tie/Loss
    print("\n" + "="*70)
    print("RESUMEN WIN/TIE/LOSS (Mejor combinación por algoritmo)")
    print("="*70)

    summary_df = generate_win_tie_loss_summary(all_results)
    print(summary_df.to_string(index=False))

    # Guardar resultados
    output_dir = BASE_DIR.parent / "analisis_fase2_output"
    output_dir.mkdir(exist_ok=True)

    # Guardar resumen
    summary_df.to_csv(output_dir / "win_tie_loss_summary.csv", index=False)
    print(f"\n✅ Resumen guardado en: {output_dir / 'win_tie_loss_summary.csv'}")

    # Guardar reportes detallados por algoritmo
    for algo, results in all_results.items():
        if results:
            best = results[0]
            report = generate_detailed_report(algo, best, selected_functions)

            report_file = output_dir / f"report_{algo}.md"
            with open(report_file, 'w') as f:
                f.write(report)
            print(f"✅ Reporte {algo.upper()} guardado en: {report_file}")

            # También guardar tabla detallada
            table_df = generate_mean_std_table(best, selected_functions)
            table_df.to_csv(output_dir / f"table_{algo}.csv", index=False)

    # Guardar ranking completo de todas las combinaciones
    print("\n" + "="*70)
    print("RANKING COMPLETO DE COMBINACIONES")
    print("="*70)

    all_combinations_data = []
    for algo, results in all_results.items():
        for r in results:
            all_combinations_data.append({
                'Algorithm': algo.upper(),
                'Metric': r['metric'],
                'Chaotic Map': r['chaotic_map'],
                'Win': r['win'],
                'Tie': r['tie'],
                'Loss': r['loss'],
                'Win Rate': f"{r['win_rate']:.1f}%"
            })

    if all_combinations_data:
        ranking_df = pd.DataFrame(all_combinations_data)
        ranking_df.to_csv(output_dir / "ranking_all_combinations.csv", index=False)
        print(ranking_df.to_string(index=False))
        print(f"\n✅ Ranking guardado en: {output_dir / 'ranking_all_combinations.csv'}")

    print("\n" + "="*70)
    print("ANÁLISIS FASE 2 COMPLETADO")
    print("="*70)

    return all_results


if __name__ == "__main__":
    results = main()
