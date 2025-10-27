#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件四：融合架构图 (原始版本)
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

def create_fusion_architecture_diagram():
    """创建融合架构图 (来自您提供的原始脚本)"""

    # 设置中文字体和数学渲染
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['text.usetex'] = False  # 使用matplotlib的数学渲染而非LaTeX

    fig, ax = plt.subplots(1, 1, figsize=(14, 10))

    ax.set_title('EKF+PINN融合架构', fontsize=16, weight='bold', pad=20)

    # PINN分支
    pinn_branch = [
        {'name': 'ODE-PINN\n状态估计', 'pos': (2, 7), 'color': '#E1F5FE'},
        {'name': '残差加速度\n预测', 'pos': (2, 5.5), 'color': '#E1F5FE'},
        {'name': '不确定性\n量化', 'pos': (2, 4), 'color': '#E1F5FE'},
    ]

    # EKF分支
    ekf_branch = [
        {'name': 'EKF状态\n预测', 'pos': (6, 7), 'color': '#FFF3E0'},
        {'name': 'GNSS观测\n更新', 'pos': (6, 5.5), 'color': '#FFF3E0'},
        {'name': 'NIS门控\n检测', 'pos': (6, 4), 'color': '#FFF3E0'},
    ]

    # 融合层
    fusion_boxes = [
        {'name': '自适应权重\n计算', 'pos': (4, 2.5), 'color': '#E8F5E8'},
        {'name': '残差加速度\n注入', 'pos': (2, 2.5), 'color': '#E8F5E8'},
        {'name': '异方差过程噪声\n调整', 'pos': (6, 2.5), 'color': '#E8F5E8'},
        {'name': '融合状态\n输出', 'pos': (4, 1), 'color': '#FFCDD2'},
    ]

    # 输入层 (在原始代码中是文本，此处保持一致)
    ax.text(2, 9, 'LEO/GNSS观测', ha='center', va='center', fontsize=12, weight='bold',
            bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue'))
    ax.text(6, 9, 'IMU数据', ha='center', va='center', fontsize=12, weight='bold',
            bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue'))

    all_boxes = pinn_branch + ekf_branch + fusion_boxes

    for box in all_boxes:
        rect = FancyBboxPatch(
            (box['pos'][0]-0.7, box['pos'][1]-0.4), 1.4, 0.8,
            boxstyle="round,pad=0.1",
            facecolor=box['color'],
            edgecolor='black',
            linewidth=1
        )
        ax.add_patch(rect)
        ax.text(box['pos'][0], box['pos'][1], box['name'],
                ha='center', va='center', fontsize=9, weight='bold')

    # 连接线
    connections = [
        # 输入到分支
        ((2, 8.6), (2, 7.4)),
        ((6, 8.6), (6, 7.4)),
        ((6, 8.6), (2, 7.4)),  # 交叉连接
        # 分支内部
        ((2, 6.6), (2, 5.9)), ((2, 5.1), (2, 4.4)),
        ((6, 6.6), (6, 5.9)), ((6, 5.1), (6, 4.4)),
        # 到融合层
        ((2, 3.6), (2, 2.9)), ((2, 3.6), (3.3, 2.5)),
        ((6, 3.6), (6, 2.9)), ((6, 3.6), (4.7, 2.5)),
        # 融合输出
        ((4, 2.1), (4, 1.4)),
    ]

    for start, end in connections:
        ax.annotate('', xy=end, xytext=start,
                   arrowprops=dict(arrowstyle='->', lw=1.5, color='blue'))

    # 关键公式 - 使用数学格式
    ax.text(8, 7, r'$\mathbf{a}_{extra} = \mathbf{a}_{PINN} \times w_{gate}$',
             fontsize=11, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow'))
    ax.text(8, 6, r'$\mathbf{Q}_{extra} = \sigma_{PINN}^2 \times w_{gate}$',
             fontsize=11, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow'))
    ax.text(8, 5, r'$w_{gate} = f(PDOP, ||\mathbf{a}||, NEES)$',
             fontsize=11, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow'))

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    plt.tight_layout()
    
    # 将图片保存到脚本运行的当前目录
    output_filename = 'fusion_architecture_diagram.png'
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"图表已生成：{output_filename}")

    # plt.show()  # 注释掉显示窗口避免阻塞

if __name__ == "__main__":
    print("生成融合架构图 (原始版本)...")
    create_fusion_architecture_diagram()
    print("图表生成完成！")