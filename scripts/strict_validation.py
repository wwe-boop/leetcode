import json
from pathlib import Path
import numpy as np
import os
import time
import subprocess

project_root = Path(__file__).resolve().parents[1]


def run_once(outage_duration: int, seed: int):
    env = os.environ.copy()
    env['OUTAGE_DURATION'] = str(outage_duration)
    env['OUTAGE_PERIOD'] = str(30)
    env['SEED'] = str(seed)
    # 调用现有验证脚本
    cmd = ['python', '-u', str(project_root / 'leo_nav_pinn' / 'tests' / 'test_pinn_fixes.py')]
    subprocess.run(cmd, env=env, check=True)
    # 取最新的报告
    results_dir = project_root / 'leo_nav_pinn' / 'results'
    reports = sorted(results_dir.glob('pinn_fix_validation_*.json'), key=lambda p: p.stat().st_mtime)
    return json.loads(reports[-1].read_text()) if reports else None


def summarize_across(runs):
    # runs: list of report dicts
    ekf_out = []
    pinn_out = []
    ekf_all = []
    pinn_all = []
    for r in runs:
        series = r['results']['comparison']['series']
        ekf_out.extend(series.get('ekf_outage', []))
        pinn_out.extend(series.get('pinn_outage', []))
        ekf_all.extend(series.get('ekf', []))
        pinn_all.extend(series.get('pinn_all', []))
    ekf_out = np.array(ekf_out, dtype=float)
    pinn_out = np.array(pinn_out, dtype=float)
    ekf_all = np.array(ekf_all, dtype=float)
    pinn_all = np.array(pinn_all, dtype=float)
    def stats(a):
        if a.size == 0:
            return {}
        return {
            'mean': float(a.mean()),
            'p50': float(np.percentile(a, 50)),
            'p90': float(np.percentile(a, 90)),
            'p95': float(np.percentile(a, 95)),
            'n': int(a.size)
        }
    return {
        'outage': {
            'ekf': stats(ekf_out),
            'pinn': stats(pinn_out),
            'rel_improve_%': float((ekf_out.mean() - pinn_out.mean()) / max(ekf_out.mean(), 1e-9) * 100.0) if ekf_out.size and pinn_out.size else None
        },
        'all_time': {
            'ekf': stats(ekf_all),
            'pinn': stats(pinn_all),
            'rel_improve_%': float((ekf_all.mean() - pinn_all.mean()) / max(ekf_all.mean(), 1e-9) * 100.0) if ekf_all.size and pinn_all.size else None
        }
    }


def main():
    outages = [0, 10, 30, 60, 120]
    seeds = [101, 202, 303]
    all_results = {}
    for d in outages:
        runs = []
        for s in seeds:
            print(f"Running strict validation: outage={d}s seed={s}…")
            rep = run_once(d, s)
            runs.append(rep)
        all_results[str(d)] = summarize_across(runs)
    out = project_root / 'results' / 'strict_validation_report.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({'summary': all_results}, indent=2, ensure_ascii=False))
    print(f'Strict validation summary saved to {out}')


if __name__ == '__main__':
    main()
