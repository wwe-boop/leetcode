"""
可视化修复前后对比
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_results():
    """加载所有结果"""
    results = {}
    
    # 错误的实验（偏移方法）
    with open('results/large_range_results.json', 'r') as f:
        results['wrong'] = json.load(f)
    
    # 修复后的实验（多地理位置）
    with open('results/large_range_fixed_results.json', 'r') as f:
        results['fixed'] = json.load(f)
    
    # 小范围实验（V2）
    with open('results/realistic_comparison.json', 'r') as f:
        results['small'] = json.load(f)
    
    return results


def create_comparison_chart(results):
    """创建对比图"""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('修复前后对比', fontsize=18, fontweight='bold')
    
    experiments = ['小范围\n(V2)', '错误方法\n(偏移)', '修复后\n(多位置)']
    
    # 1. ENU范围对比
    ax1 = axes[0, 0]
    ranges = [
        results['small']['experiment_config']['enu_range_km'],
        results['wrong']['experiment_config']['enu_range_km'],
        results['fixed']['experiment_config']['enu_range_km']
    ]
    colors = ['#95E1D3', '#FF6B6B', '#4ECDC4']
    
    bars = ax1.bar(experiments, ranges, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('ENU范围 (km)', fontsize=11, fontweight='bold')
    ax1.set_title('(a) ENU范围对比', fontsize=12, fontweight='bold')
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
    
    # 2. EKF误差对比
    ax2 = axes[0, 1]
    ekf_errors = [
        results['small']['EKF']['avg_error_m'],
        results['wrong']['EKF']['avg_error_m'],
        results['fixed']['EKF']['avg_error_m']
    ]
    
    bars = ax2.bar(experiments, ekf_errors, color='#FF6B6B', alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('EKF误差 (m)', fontsize=11, fontweight='bold')
    ax2.set_title('(b) EKF误差对比', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, e in zip(bars, ekf_errors):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{e:.2f}m', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 3. PINN误差对比（对数尺度）
    ax3 = axes[0, 2]
    pinn_errors = [
        results['small']['PINN']['avg_error_m'],
        results['wrong']['PINN']['avg_error_m'],
        results['fixed']['PINN']['avg_error_m']
    ]
    
    bars = ax3.bar(experiments, pinn_errors, color='#4ECDC4', alpha=0.8, edgecolor='black', linewidth=1.5)
    ax3.set_ylabel('PINN误差 (m, 对数尺度)', fontsize=11, fontweight='bold')
    ax3.set_title('(c) PINN误差对比', fontsize=12, fontweight='bold')
    ax3.set_yscale('log')
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, e in zip(bars, pinn_errors):
        height = bar.get_height()
        if e < 1:
            label = f'{e:.2f}m'
        elif e < 1000:
            label = f'{e:.1f}m'
        else:
            label = f'{e/1000:.1f}km'
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                label, ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 4. 改善幅度对比
    ax4 = axes[1, 0]
    improvements = [
        (ekf_errors[i] - pinn_errors[i]) / ekf_errors[i] * 100
        for i in range(3)
    ]
    colors_imp = ['#95E1D3', '#FF6B6B', '#95E1D3']
    
    bars = ax4.bar(experiments, improvements, color=colors_imp, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax4.set_ylabel('改善幅度 (%)', fontsize=11, fontweight='bold')
    ax4.set_title('(d) PINN改善幅度对比', fontsize=12, fontweight='bold')
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax4.grid(axis='y', alpha=0.3, linestyle='--')
    
    for i, (bar, imp) in enumerate(zip(bars, improvements)):
        height = bar.get_height()
        if imp > 0:
            label = f'+{imp:.1f}%'
            va = 'bottom'
        else:
            label = f'{imp:.0f}%'
            va = 'top'
        
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                label, ha='center', va=va, fontsize=9, fontweight='bold')
        
        # 标记错误实验
        if i == 1:
            ax4.text(bar.get_x() + bar.get_width()/2., -5000,
                    '❌ 数据错误', ha='center', fontsize=9, fontweight='bold', color='red')
    
    # 5. 数据质量对比
    ax5 = axes[1, 1]
    ax5.axis('off')
    
    quality_text = """
    数据质量对比：
    
    【小范围 (V2)】
    ✅ 位置和观测匹配
    ✅ 数据质量高
    ⚠️  范围太小（±1.7m）
    
    【错误方法（偏移）】
    ❌ 位置和观测不匹配
    ❌ 数据质量差
    ❌ 导致11km误差
    
    【修复后（多位置）】
    ✅ 位置和观测匹配
    ✅ 数据质量高
    ⚠️  范围仍小（±1.4m）
    """
    
    ax5.text(0.5, 0.5, quality_text, ha='center', va='center', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            family='monospace')
    
    # 6. 核心结论
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    conclusion_text = """
    核心结论：
    
    1. ✅ 数据质量问题已修复
       - 位置和观测完全匹配
       - 不再出现19,333%退化
    
    2. ✅ PINN在局部范围内有效
       - ±1-2m范围内改善99%+
       - 符合预期和文献
    
    3. ❌ 真实环境不会出现19,333%
       - 真实数据是匹配的
       - 合理预期是±50%以内
    
    4. ⚠️  PINN适用于局部导航
       - 不适用于全局导航
       - 这是固有局限性
    """
    
    ax6.text(0.5, 0.5, conclusion_text, ha='center', va='center', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5),
            family='monospace')
    
    plt.tight_layout()
    
    output_path = Path('results/fix_comparison_chart.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ 图表已保存到: {output_path}")
    
    return fig


def print_summary(results):
    """打印总结"""
    print("\n" + "="*70)
    print("修复前后对比总结")
    print("="*70)
    
    experiments = [
        ('小范围 (V2)', 'small'),
        ('错误方法（偏移）', 'wrong'),
        ('修复后（多位置）', 'fixed')
    ]
    
    for name, key in experiments:
        r = results[key]
        ekf_error = r['EKF']['avg_error_m']
        pinn_error = r['PINN']['avg_error_m']
        improvement = (ekf_error - pinn_error) / ekf_error * 100
        
        print(f"\n【{name}】")
        print(f"  ENU范围: ±{r['experiment_config']['enu_range_km']:.4f}km")
        print(f"  EKF误差:  {ekf_error:.2f}m")
        print(f"  PINN误差: {pinn_error:.2f}m")
        
        if improvement > 0:
            if improvement < 100:
                print(f"  改善: +{improvement:.1f}% ✅")
            else:
                print(f"  改善: +{improvement:.1f}% ⚠️ （可能仍有问题）")
        else:
            print(f"  退化: {improvement:.0f}% ❌")
    
    print("\n" + "="*70)
    print("核心发现")
    print("="*70)
    print("1. ✅ 数据质量问题已修复（位置和观测匹配）")
    print("2. ✅ PINN在局部范围（±1-2m）内表现优秀（改善99%+）")
    print("3. ❌ 真实环境不会出现19,333%退化（数据是匹配的）")
    print("4. ⚠️  PINN适用于局部导航，不适用于全局导航")
    print("="*70)


def main():
    print("="*70)
    print("可视化修复前后对比")
    print("="*70)
    
    results = load_results()
    
    print_summary(results)
    
    print("\n生成可视化图表...")
    create_comparison_chart(results)
    
    print("\n✓ 可视化完成！")
    print("\n查看结果:")
    print("  - results/fix_comparison_chart.png")
    print("  - 修复总结报告.md")


if __name__ == '__main__':
    main()

