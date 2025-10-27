"""
可视化验证结果
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_results():
    with open('results/minimal_validation.json', 'r') as f:
        return json.load(f)


def create_validation_chart(results):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('ENU范围验证结果', fontsize=16, fontweight='bold')
    
    # 1. 范围对比（对数尺度）
    ax1 = axes[0, 0]
    methods = ['原始方法', '添加偏移']
    ranges_km = [results['original']['enu_range_km'], results['with_offset']['enu_range_km']]
    colors = ['#FF6B6B', '#4ECDC4']
    
    bars = ax1.bar(methods, ranges_km, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('ENU范围 (km)', fontsize=12, fontweight='bold')
    ax1.set_title('(a) ENU范围对比', fontsize=12, fontweight='bold')
    ax1.set_yscale('log')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    for bar, r in zip(bars, ranges_km):
        height = bar.get_height()
        if r < 0.01:
            label = f'{r*1000:.2f}m'
        else:
            label = f'{r:.2f}km'
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                label, ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 添加目标线
    ax1.axhline(y=10, color='red', linestyle='--', linewidth=2, label='目标: ±10km')
    ax1.legend(fontsize=10)
    
    # 2. XYZ范围对比
    ax2 = axes[0, 1]
    
    x_orig = [results['original']['x_range'][0], results['original']['x_range'][1]]
    y_orig = [results['original']['y_range'][0], results['original']['y_range'][1]]
    z_orig = [results['original']['z_range'][0], results['original']['z_range'][1]]
    
    x_offset = [results['with_offset']['x_range'][0]/1000, results['with_offset']['x_range'][1]/1000]
    y_offset = [results['with_offset']['y_range'][0]/1000, results['with_offset']['y_range'][1]/1000]
    z_offset = [results['with_offset']['z_range'][0]/1000, results['with_offset']['z_range'][1]/1000]
    
    x_pos = np.arange(3)
    width = 0.35
    
    orig_ranges = [x_orig[1] - x_orig[0], y_orig[1] - y_orig[0], z_orig[1] - z_orig[0]]
    offset_ranges = [(x_offset[1] - x_offset[0])*1000, (y_offset[1] - y_offset[0])*1000, (z_offset[1] - z_offset[0])*1000]
    
    bars1 = ax2.bar(x_pos - width/2, orig_ranges, width, label='原始方法 (m)', 
                    color='#FF6B6B', alpha=0.8, edgecolor='black')
    bars2 = ax2.bar(x_pos + width/2, offset_ranges, width, label='添加偏移 (m)', 
                    color='#4ECDC4', alpha=0.8, edgecolor='black')
    
    ax2.set_ylabel('范围 (m)', fontsize=12, fontweight='bold')
    ax2.set_title('(b) XYZ各轴范围对比', fontsize=12, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(['X轴', 'Y轴', 'Z轴'])
    ax2.legend(fontsize=10)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_yscale('log')
    
    # 3. 范围扩大倍数
    ax3 = axes[1, 0]
    
    increase_factor = results['with_offset']['enu_range_km'] / results['original']['enu_range_km']
    
    ax3.bar(['范围扩大'], [increase_factor], color='#95E1D3', alpha=0.8, 
            edgecolor='black', linewidth=1.5, width=0.5)
    ax3.set_ylabel('扩大倍数', fontsize=12, fontweight='bold')
    ax3.set_title('(c) 范围扩大倍数', fontsize=12, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    
    ax3.text(0, increase_factor, f'{increase_factor:.0f}倍',
            ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    # 4. 实验演进
    ax4 = axes[1, 1]
    
    experiments = ['V1\n(10m噪声)', 'V2\n(50m噪声)', 'V3\n(大范围)']
    enu_ranges = [0.002, 0.0017, 18.97]  # km
    
    bars = ax4.bar(experiments, enu_ranges, color=['#FFB6B9', '#FEC8D8', '#4ECDC4'], 
                   alpha=0.8, edgecolor='black', linewidth=1.5)
    ax4.set_ylabel('ENU范围 (km)', fontsize=12, fontweight='bold')
    ax4.set_title('(d) 实验演进', fontsize=12, fontweight='bold')
    ax4.grid(axis='y', alpha=0.3, linestyle='--')
    ax4.set_yscale('log')
    
    for bar, r in zip(bars, enu_ranges):
        height = bar.get_height()
        if r < 0.01:
            label = f'{r*1000:.1f}m'
        else:
            label = f'{r:.1f}km'
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                label, ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 添加目标线
    ax4.axhline(y=10, color='red', linestyle='--', linewidth=2, label='目标: ±10km')
    ax4.legend(fontsize=9)
    
    plt.tight_layout()
    
    output_path = Path('results/validation_chart.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ 图表已保存到: {output_path}")
    
    return fig


def print_summary(results):
    print("\n" + "="*70)
    print("验证总结")
    print("="*70)
    
    print(f"\n【原始方法】")
    print(f"  ENU范围: ±{results['original']['enu_range_km']*1000:.2f}m")
    print(f"  X范围: [{results['original']['x_range'][0]:.2f}, {results['original']['x_range'][1]:.2f}]m")
    print(f"  Y范围: [{results['original']['y_range'][0]:.2f}, {results['original']['y_range'][1]:.2f}]m")
    print(f"  Z范围: [{results['original']['z_range'][0]:.2f}, {results['original']['z_range'][1]:.2f}]m")
    
    print(f"\n【添加偏移】")
    print(f"  ENU范围: ±{results['with_offset']['enu_range_km']:.2f}km")
    print(f"  X范围: [{results['with_offset']['x_range'][0]/1000:.2f}, {results['with_offset']['x_range'][1]/1000:.2f}]km")
    print(f"  Y范围: [{results['with_offset']['y_range'][0]/1000:.2f}, {results['with_offset']['y_range'][1]/1000:.2f}]km")
    print(f"  Z范围: [{results['with_offset']['z_range'][0]/1000:.2f}, {results['with_offset']['z_range'][1]/1000:.2f}]km")
    
    increase = results['with_offset']['enu_range_km'] / results['original']['enu_range_km']
    print(f"\n【改进效果】")
    print(f"  范围扩大: {increase:.0f}倍")
    print(f"  目标范围: ±10km")
    print(f"  实际范围: ±{results['with_offset']['enu_range_km']:.2f}km")
    
    if results['with_offset']['enu_range_km'] >= 10:
        print(f"  ✅ 超过目标 {results['with_offset']['enu_range_km']/10:.1f}倍")
    else:
        print(f"  ⚠️  未达目标（差{10 - results['with_offset']['enu_range_km']:.2f}km）")
    
    print("\n" + "="*70)


def main():
    print("="*70)
    print("可视化验证结果")
    print("="*70)
    
    results = load_results()
    
    print_summary(results)
    
    print("\n生成可视化图表...")
    create_validation_chart(results)
    
    print("\n✓ 可视化完成！")
    print("\n查看结果:")
    print("  - results/validation_chart.png")
    print("  - 全面验证报告.md")


if __name__ == '__main__':
    main()

