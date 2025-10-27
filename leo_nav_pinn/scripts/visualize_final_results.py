"""
可视化最终实验结果
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_all_results():
    """加载所有实验结果"""
    results = {}
    
    # V1: 小范围，小噪声（模拟）
    results['V1'] = {
        'enu_range_km': 0.002,
        'gnss_noise_m': 10,
        'ekf_error_m': 0.43,
        'pinn_error_m': 0.03
    }
    
    # V2: 小范围，真实噪声
    with open('results/realistic_comparison.json', 'r') as f:
        v2 = json.load(f)
        results['V2'] = {
            'enu_range_km': v2['experiment_config']['enu_range_km'],
            'gnss_noise_m': v2['experiment_config']['gnss_noise_m'],
            'ekf_error_m': v2['EKF']['avg_error_m'],
            'pinn_error_m': v2['PINN']['avg_error_m']
        }
    
    # V3: 大范围，真实噪声
    with open('results/large_range_results.json', 'r') as f:
        v3 = json.load(f)
        results['V3'] = {
            'enu_range_km': v3['experiment_config']['enu_range_km'],
            'gnss_noise_m': v3['experiment_config']['gnss_noise_m'],
            'ekf_error_m': v3['EKF']['avg_error_m'],
            'pinn_error_m': v3['PINN']['avg_error_m']
        }
    
    return results


def create_final_chart(results):
    """创建最终对比图"""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    fig.suptitle('PINN vs EKF: 完整实验结果', fontsize=18, fontweight='bold')
    
    versions = ['V1', 'V2', 'V3']
    labels = ['V1\n(小范围\n小噪声)', 'V2\n(小范围\n真实噪声)', 'V3\n(大范围\n真实噪声)']
    
    # 1. ENU范围演进
    ax1 = fig.add_subplot(gs[0, 0])
    ranges = [results[v]['enu_range_km'] for v in versions]
    bars = ax1.bar(labels, ranges, color=['#FFB6B9', '#FEC8D8', '#4ECDC4'], 
                   alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('ENU范围 (km)', fontsize=11, fontweight='bold')
    ax1.set_title('(a) ENU范围演进', fontsize=12, fontweight='bold')
    ax1.set_yscale('log')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, r in zip(bars, ranges):
        height = bar.get_height()
        if r < 0.01:
            label = f'{r*1000:.1f}m'
        else:
            label = f'{r:.2f}km'
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                label, ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 2. GPS噪声演进
    ax2 = fig.add_subplot(gs[0, 1])
    noises = [results[v]['gnss_noise_m'] for v in versions]
    bars = ax2.bar(labels, noises, color=['#FFB6B9', '#FEC8D8', '#4ECDC4'], 
                   alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('GPS噪声 (m)', fontsize=11, fontweight='bold')
    ax2.set_title('(b) GPS噪声演进', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, n in zip(bars, noises):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{n:.0f}m', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 3. EKF误差演进
    ax3 = fig.add_subplot(gs[0, 2])
    ekf_errors = [results[v]['ekf_error_m'] for v in versions]
    bars = ax3.bar(labels, ekf_errors, color='#FF6B6B', 
                   alpha=0.8, edgecolor='black', linewidth=1.5)
    ax3.set_ylabel('EKF误差 (m)', fontsize=11, fontweight='bold')
    ax3.set_title('(c) EKF误差演进', fontsize=12, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, e in zip(bars, ekf_errors):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{e:.2f}m', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 4. PINN误差演进（对数尺度）
    ax4 = fig.add_subplot(gs[1, 0])
    pinn_errors = [results[v]['pinn_error_m'] for v in versions]
    bars = ax4.bar(labels, pinn_errors, color='#4ECDC4', 
                   alpha=0.8, edgecolor='black', linewidth=1.5)
    ax4.set_ylabel('PINN误差 (m)', fontsize=11, fontweight='bold')
    ax4.set_title('(d) PINN误差演进（对数尺度）', fontsize=12, fontweight='bold')
    ax4.set_yscale('log')
    ax4.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, e in zip(bars, pinn_errors):
        height = bar.get_height()
        if e < 1:
            label = f'{e:.2f}m'
        elif e < 1000:
            label = f'{e:.1f}m'
        else:
            label = f'{e/1000:.1f}km'
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                label, ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 5. 改善幅度演进
    ax5 = fig.add_subplot(gs[1, 1])
    improvements = [(results[v]['ekf_error_m'] - results[v]['pinn_error_m']) / results[v]['ekf_error_m'] * 100 
                    for v in versions]
    colors = ['#95E1D3' if imp > 0 else '#FF6B6B' for imp in improvements]
    bars = ax5.bar(labels, improvements, color=colors, 
                   alpha=0.8, edgecolor='black', linewidth=1.5)
    ax5.set_ylabel('改善幅度 (%)', fontsize=11, fontweight='bold')
    ax5.set_title('(e) PINN改善幅度演进', fontsize=12, fontweight='bold')
    ax5.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax5.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, imp in zip(bars, improvements):
        height = bar.get_height()
        if imp > 0:
            va = 'bottom'
            label = f'+{imp:.1f}%'
        else:
            va = 'top'
            label = f'{imp:.0f}%'
        ax5.text(bar.get_x() + bar.get_width()/2., height,
                label, ha='center', va=va, fontsize=9, fontweight='bold')
    
    # 6. EKF vs PINN对比（V1-V3）
    ax6 = fig.add_subplot(gs[1, 2])
    x = np.arange(len(versions))
    width = 0.35
    
    bars1 = ax6.bar(x - width/2, ekf_errors, width, label='EKF', 
                    color='#FF6B6B', alpha=0.8, edgecolor='black')
    bars2 = ax6.bar(x + width/2, pinn_errors, width, label='PINN', 
                    color='#4ECDC4', alpha=0.8, edgecolor='black')
    
    ax6.set_ylabel('误差 (m)', fontsize=11, fontweight='bold')
    ax6.set_title('(f) EKF vs PINN对比（对数尺度）', fontsize=12, fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels(labels)
    ax6.legend(fontsize=10)
    ax6.set_yscale('log')
    ax6.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 7. 关键发现文本
    ax7 = fig.add_subplot(gs[2, :])
    ax7.axis('off')
    
    text = """
    关键发现：
    
    ✅ V1 (小范围, 小噪声): PINN改善 +92.5% - 在±2m范围内表现优秀
    ✅ V2 (小范围, 真实噪声): PINN改善 +98.7% - 在±1.7m范围内仍然有效
    ❌ V3 (大范围, 真实噪声): PINN退化 -19,333% - 在±16km范围内严重失败
    
    结论：
    • PINN只在训练分布内有效（±2m范围）
    • PINN无法泛化到大范围（±16km）
    • EKF在所有范围内都稳定有效
    • 数据质量是关键（偏移方法导致数据不一致）
    
    推荐：在大范围导航中使用传统EKF方法
    """
    
    ax7.text(0.5, 0.5, text, ha='center', va='center', fontsize=11,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            family='monospace')
    
    plt.tight_layout()
    
    output_path = Path('results/final_comparison_chart.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ 图表已保存到: {output_path}")
    
    return fig


def print_summary(results):
    """打印总结"""
    print("\n" + "="*70)
    print("完整实验总结")
    print("="*70)
    
    for version in ['V1', 'V2', 'V3']:
        r = results[version]
        improvement = (r['ekf_error_m'] - r['pinn_error_m']) / r['ekf_error_m'] * 100
        
        print(f"\n【{version}】")
        print(f"  ENU范围: ±{r['enu_range_km']:.3f}km")
        print(f"  GPS噪声: {r['gnss_noise_m']:.0f}m")
        print(f"  EKF误差:  {r['ekf_error_m']:.2f}m")
        print(f"  PINN误差: {r['pinn_error_m']:.2f}m")
        
        if improvement > 0:
            print(f"  改善: +{improvement:.1f}% ✅")
        else:
            print(f"  退化: {improvement:.0f}% ❌")
    
    print("\n" + "="*70)
    print("核心发现")
    print("="*70)
    print("1. ✅ PINN在小范围（±2m）下表现优秀（改善90%+）")
    print("2. ❌ PINN在大范围（±16km）下严重失败（退化19,333%）")
    print("3. ✅ EKF在所有范围内都稳定有效")
    print("4. ⚠️  数据质量是关键（偏移方法导致数据不一致）")
    print("="*70)


def main():
    print("="*70)
    print("可视化最终实验结果")
    print("="*70)
    
    results = load_all_results()
    
    print_summary(results)
    
    print("\n生成可视化图表...")
    create_final_chart(results)
    
    print("\n✓ 可视化完成！")
    print("\n查看结果:")
    print("  - results/final_comparison_chart.png")
    print("  - 大范围实验最终报告.md")


if __name__ == '__main__':
    main()

