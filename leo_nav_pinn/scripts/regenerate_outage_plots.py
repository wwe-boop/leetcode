import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def find_latest_results(results_dir: Path) -> Path:
    candidates = sorted(results_dir.glob('pinn_fix_validation_*.json'), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No results JSON found in {results_dir}")
    return candidates[-1]


def ecdf(a: np.ndarray):
    a_sorted = np.sort(a)
    y = np.arange(1, len(a_sorted) + 1) / len(a_sorted)
    return a_sorted, y


def main():
    project_root = Path(__file__).resolve().parents[1]
    results_dir = project_root / 'results'
    json_path = None
    if len(sys.argv) > 1:
        json_path = Path(sys.argv[1])
    if json_path is None:
        json_path = find_latest_results(results_dir)

    with open(json_path, 'r') as f:
        data = json.load(f)

    comp = data.get('comparison') or data['results'].get('comparison') if 'results' in data else None
    if comp is None:
        raise RuntimeError("'comparison' section not found in results JSON")
    series = comp.get('series', {})
    ekf_out = np.array(series.get('ekf_outage', []), dtype=float)
    pinn_out = np.array(series.get('pinn_outage', []), dtype=float)
    if ekf_out.size == 0 or pinn_out.size == 0:
        raise RuntimeError("Outage series missing or empty in results JSON")

    # Default outage params as used in tests
    outage_duration = 15  # s
    outage_period = 30    # s

    # CDF plot
    x1, y1 = ecdf(ekf_out)
    x2, y2 = ecdf(pinn_out)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x1, y1, label='EKF-Outage', lw=2, color='#4C78A8')
    ax.plot(x2, y2, label='PINN-Outage', lw=2, color='#E45756')
    ax.set_xlabel('Position Error (m)')
    ax.set_ylabel('CDF')
    ax.set_title(
        f'Error CDF: EKF vs PINN (Outage: duration={outage_duration}s, period={outage_period}s)'
    )
    ax.annotate('CDF = P(error ≤ x)', xy=(0.98, 0.02), xycoords='axes fraction',
                ha='right', va='bottom', fontsize=9, alpha=0.8)
    ax.grid(alpha=0.3)
    ax.legend()
    out_path = results_dir / 'pinn_vs_ekf_outage_cdf.png'
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")

    # Bar chart
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ['EKF-Outage', 'PINN-Outage']
    means = [ekf_out.mean(), pinn_out.mean()]
    stds = [ekf_out.std(), pinn_out.std()]
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=6, color=['#4C78A8', '#E45756'])
    ax.set_ylabel('Position Error (m)')
    ax.set_title(
        f'Outage: EKF vs PINN (duration={outage_duration}s, period={outage_period}s)'
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis='y', alpha=0.3)
    out_path = results_dir / 'pinn_vs_ekf_outage.png'
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == '__main__':
    main()

