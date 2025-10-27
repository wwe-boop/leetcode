#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
传统基线方法流程图生成
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch, Rectangle, Circle
import numpy as np

# 设置中文字体和数学公式
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
# 不设置数学字体，使用默认

def create_traditional_baseline_flow():
    """创建传统基线方法流程图"""

    fig, ax = plt.subplots(1, 1, figsize=(16, 16))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 18)
    ax.axis('off')

    # 定义现代化颜色方案
    colors = {
        'input': '#4A90E2',      # 蓝色 - 输入数据
        'preprocess': '#7ED321', # 绿色 - 预处理
        'selection': '#F5A623',  # 橙色 - 算法选择
        'ekf': '#50E3C2',        # 青绿色 - EKF
        'ukf': '#B19CD9',        # 紫色 - UKF
        'wls': '#FF9500',        # 橙红色 - WLS
        'comparison': '#9B9B9B',  # 灰色 - 对比
        'limitation': '#D0021B',  # 红色 - 局限性
        'output': '#417505'       # 深绿色 - 输出
    }

    # 标题
    title_box = FancyBboxPatch((2, 16.5), 12, 1.2,
                              boxstyle="round,pad=0.2",
                              facecolor='#2C3E50',
                              edgecolor='none')
    ax.add_patch(title_box)
    ax.text(8, 17.1, '传统基线方法流程图\n',
           fontsize=18, fontweight='bold', ha='center', va='center', color='white')

    # ===================== 输入数据层 =====================
    y_input = 14.5

    # 输入数据标题
    ax.text(8, y_input + 0.8, '输入数据源', fontsize=16, fontweight='bold', ha='center')

    # 输入数据框 - 使用圆角矩形，更现代的设计
    input_data = [
        {'name': 'LEO/GNSS\n伪距观测', 'x': 2},
        {'name': 'IMU数据\n(6轴)', 'x': 5.5},
        {'name': '卫星星历\n(广播/精密)', 'x': 9},
        {'name': '先验信息\n(初始位置等)', 'x': 12.5}
    ]

    for data in input_data:
        # 圆形图标背景
        circle = Circle((data['x'], y_input + 0.3), 0.4,
                       facecolor=colors['input'], alpha=0.8, edgecolor='white', linewidth=2)
        ax.add_patch(circle)

        # 数据框
        rect = FancyBboxPatch((data['x']-1, y_input-0.7), 2, 1,
                             boxstyle="round,pad=0.15",
                             facecolor='white',
                             edgecolor=colors['input'], linewidth=2)
        ax.add_patch(rect)
        ax.text(data['x'], y_input-0.2, data['name'],
               ha='center', va='center', fontsize=11, fontweight='bold')

    # ===================== 预处理层 =====================
    y_preprocess = 12

    preprocess_box = FancyBboxPatch((1, y_preprocess), 14, 1,
                                   boxstyle="round,pad=0.15",
                                   facecolor=colors['preprocess'],
                                   alpha=0.3,
                                   edgecolor=colors['preprocess'], linewidth=2)
    ax.add_patch(preprocess_box)
    ax.text(8, y_preprocess + 0.5,
           '数据预处理: 坐标转换 | 异常值剔除 | 信号质量评估 | 观测模型线性化',
           ha='center', va='center', fontsize=13, fontweight='bold')

    # ===================== 算法选择层 =====================
    y_selection = 10

    selection_box = FancyBboxPatch((6, y_selection), 4, 1,
                                  boxstyle="round,pad=0.15",
                                  facecolor=colors['selection'],
                                  alpha=0.3,
                                  edgecolor=colors['selection'], linewidth=2)
    ax.add_patch(selection_box)
    ax.text(8, y_selection + 0.5, '算法选择策略\n(基于信号质量)',
           ha='center', va='center', fontsize=13, fontweight='bold')

    # ===================== 三种算法分支 =====================
    y_algorithms = 6

    # EKF分支
    ekf_box = FancyBboxPatch((0.5, y_algorithms-1), 4.5, 3.5,
                            boxstyle="round,pad=0.2",
                            facecolor=colors['ekf'],
                            alpha=0.2,
                            edgecolor=colors['ekf'], linewidth=3)
    ax.add_patch(ekf_box)

    ax.text(2.75, y_algorithms + 2, 'EKF 扩展卡尔曼滤波',
           ha='center', va='center', fontsize=15, fontweight='bold')

    # EKF公式 - 使用LaTeX数学格式
    ekf_formulas = [
        r'1. 状态预测: $\hat{\mathbf{x}}_{k|k-1} = f(\hat{\mathbf{x}}_{k-1}, \mathbf{u}_k)$',
        r'2. 协方差预测: $\mathbf{P}_{k|k-1} = \mathbf{F}_k\mathbf{P}_{k-1}\mathbf{F}_k^T + \mathbf{Q}_k$',
        r'3. 卡尔曼增益: $\mathbf{K}_k = \mathbf{P}_{k|k-1}\mathbf{H}_k^T(\mathbf{H}_k\mathbf{P}_{k|k-1}\mathbf{H}_k^T + \mathbf{R}_k)^{-1}$',
        r'4. 状态更新: $\hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + \mathbf{K}_k(\mathbf{z}_k-h(\hat{\mathbf{x}}_{k|k-1}))$'
    ]

    for i, formula in enumerate(ekf_formulas):
        ax.text(2.75, y_algorithms + 1.3 - i*0.5, formula,
               ha='center', va='center', fontsize=10)

    # UKF分支
    ukf_box = FancyBboxPatch((5.75, y_algorithms-1), 4.5, 3.5,
                            boxstyle="round,pad=0.2",
                            facecolor=colors['ukf'],
                            alpha=0.2,
                            edgecolor=colors['ukf'], linewidth=3)
    ax.add_patch(ukf_box)

    ax.text(8, y_algorithms + 2, 'UKF 无迹卡尔曼滤波',
           ha='center', va='center', fontsize=15, fontweight='bold')

    # UKF公式
    ukf_formulas = [
        r'1. Sigma点生成: $\chi = [\hat{\mathbf{x}}, \hat{\mathbf{x}} \pm \sqrt{(n+\lambda)\mathbf{P}}]$',
        r'2. 时间更新: $\chi_{k|k-1} = f(\chi_{k-1}, \mathbf{u}_k)$',
        r'3. 观测预测: $\mathcal{Z}_{k|k-1} = h(\chi_{k|k-1})$',
        r'4. 状态更新: 权重加权计算'
    ]

    for i, formula in enumerate(ukf_formulas):
        ax.text(8, y_algorithms + 1.3 - i*0.5, formula,
               ha='center', va='center', fontsize=10)

    # WLS分支
    wls_box = FancyBboxPatch((11, y_algorithms-1), 4.5, 3.5,
                            boxstyle="round,pad=0.2",
                            facecolor=colors['wls'],
                            alpha=0.2,
                            edgecolor=colors['wls'], linewidth=3)
    ax.add_patch(wls_box)

    ax.text(13.25, y_algorithms + 2, 'WLS 加权最小二乘',
           ha='center', va='center', fontsize=15, fontweight='bold')

    # WLS公式
    wls_formulas = [
        r'1. 线性化: $\Delta\mathbf{z} = \mathbf{H}\Delta\mathbf{x}$',
        r'2. 权重矩阵: $\mathbf{W} = \mathbf{R}^{-1}$',
        r'3. 最小二乘: $\Delta\mathbf{x} = (\mathbf{H}^T\mathbf{W}\mathbf{H})^{-1}\mathbf{H}^T\mathbf{W}\Delta\mathbf{z}$',
        r'4. 迭代收敛: $\mathbf{x} = \mathbf{x}_0 + \Delta\mathbf{x}$'
    ]

    for i, formula in enumerate(wls_formulas):
        ax.text(13.25, y_algorithms + 1.3 - i*0.5, formula,
               ha='center', va='center', fontsize=10)

    # ===================== 算法特点对比表格 =====================
    y_comparison = 2.8

    comparison_box = FancyBboxPatch((1, y_comparison-1.8), 14, 3.5,
                                   boxstyle="round,pad=0.15",
                                   facecolor='white',
                                   edgecolor=colors['comparison'], linewidth=2)
    ax.add_patch(comparison_box)

    ax.text(8, y_comparison + 1.2, '算法特点对比',
           ha='center', va='center', fontsize=16, fontweight='bold')

    # 绘制表格
    table_data = [
        ['特性', 'EKF', 'UKF', 'WLS'],
        ['复杂度', r'$O(n^2)$', r'$O(n^3)$', r'$O(n^3)$'],
        ['非线性处理', '线性化近似', 'Sigma点采样', '迭代线性化'],
        ['实时性', '高', '中等', '高'],
        ['精度', '中等', '较高', '中等'],
        ['稳定性', '依赖初值', '较好', '依赖几何'],
        ['中断处理', '纯惯导发散', '纯惯导发散', '无法工作']
    ]

    # 表格绘制
    for i, row in enumerate(table_data):
        for j, cell in enumerate(row):
            x_pos = 2.5 + j * 3
            y_pos = y_comparison + 0.7 - i * 0.3

            # 表头背景
            if i == 0:
                cell_bg = Rectangle((x_pos-1, y_pos-0.12), 2, 0.25,
                                  facecolor=colors['comparison'], alpha=0.3)
                ax.add_patch(cell_bg)
                ax.text(x_pos, y_pos, cell, ha='center', va='center',
                       fontsize=12, fontweight='bold')
            else:
                ax.text(x_pos, y_pos, cell, ha='center', va='center', fontsize=11)

    # ===================== 连接线 =====================
    # 现代化箭头设计
    arrow_props = dict(arrowstyle='->', lw=3, color='#34495E')

    # 输入到预处理
    for data in input_data:
        ax.annotate('', xy=(data['x'], y_preprocess + 1),
                   xytext=(data['x'], y_input - 0.7),
                   arrowprops=arrow_props)

    # 预处理到算法选择
    ax.annotate('', xy=(8, y_selection + 1),
               xytext=(8, y_preprocess),
               arrowprops=arrow_props)

    # 算法选择到三个分支
    branches = [
        {'target': (2.75, y_algorithms + 2.5), 'color': colors['ekf']},
        {'target': (8, y_algorithms + 2.5), 'color': colors['ukf']},
        {'target': (13.25, y_algorithms + 2.5), 'color': colors['wls']}
    ]

    for branch in branches:
        ax.annotate('', xy=branch['target'],
                   xytext=(8, y_selection),
                   arrowprops=dict(arrowstyle='->', lw=4, color=branch['color']))

    plt.tight_layout()
    return fig

if __name__ == "__main__":
    # 生成传统基线方法流程图
    fig = create_traditional_baseline_flow()
    fig.savefig('/Users/mac/leo2/leo_nav_pinn/graph/traditional_baseline_flow.png',
                dpi=300, bbox_inches='tight', facecolor='white')
    print("传统基线方法流程图已保存: traditional_baseline_flow.png")
    plt.show()

def create_vs_pinn_comparison():
    """创建传统方法vs PINN对比图"""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 14))

    # ===================== 传统方法（左侧） =====================
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 16)
    ax1.axis('off')
    ax1.set_title('传统基线方法', fontsize=18, fontweight='bold', color='#D0021B', pad=20)

    # 传统方法流程 - 垂直居中
    flow_center_y = 10  # 流程中心位置
    traditional_blocks = [
        {'name': '线性化观测模型', 'y': flow_center_y + 2, 'color': '#FFE6CC'},
        {'name': '状态转移矩阵', 'y': flow_center_y + 0.5, 'color': '#FFE6CC'},
        {'name': '卡尔曼滤波递推', 'y': flow_center_y - 1, 'color': '#FFE6CC'},
        {'name': '协方差更新', 'y': flow_center_y - 2.5, 'color': '#FFE6CC'},
        {'name': '状态估计输出', 'y': flow_center_y - 4, 'color': '#FFE6E6'}
    ]

    for i, block in enumerate(traditional_blocks):
        rect = FancyBboxPatch((2, block['y']), 6, 1.2,
                             boxstyle="round,pad=0.1",
                             facecolor=block['color'],
                             edgecolor='#D0021B', linewidth=2)
        ax1.add_patch(rect)
        ax1.text(5, block['y'] + 0.6, block['name'],
                ha='center', va='center', fontsize=12, fontweight='bold')

        # 箭头连接
        if i < len(traditional_blocks) - 1:
            ax1.arrow(5, block['y'], 0, -0.3, head_width=0.2, head_length=0.1,
                     fc='#D0021B', ec='#D0021B', linewidth=2)

    # 传统方法特点 - 在流程下方居中
    features_y = flow_center_y - 6  # 特点显示位置

    # 特点标题
    ax1.text(5, features_y + 1, '传统方法特点',
            ha='center', va='center', fontsize=14, fontweight='bold',
            color='#D0021B')

    # 特点列表
    problems = [
        '• 线性化误差积累严重',
        '• 模型假设过于严格',
        '• 信号中断时快速发散',
        '• 缺乏物理约束保证'
    ]

    for i, problem in enumerate(problems):
        ax1.text(5, features_y - i*0.4, problem,
                ha='center', va='center', fontsize=11, color='#D0021B')

    # ===================== PINN方法（右侧） =====================
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 16)
    ax2.axis('off')
    ax2.set_title('PINN物理信息方法', fontsize=18, fontweight='bold', color='#4A90E2', pad=20)

    # PINN方法流程 - 垂直居中
    pinn_blocks = [
        {'name': '物理约束建模', 'y': flow_center_y + 2, 'color': '#E8F4FD'},
        {'name': '神经网络状态估计', 'y': flow_center_y + 0.5, 'color': '#E8F4FD'},
        {'name': '自动微分物理损失', 'y': flow_center_y - 1, 'color': '#E8F4FD'},
        {'name': '联合优化训练', 'y': flow_center_y - 2.5, 'color': '#E8F4FD'},
        {'name': '物理一致性输出', 'y': flow_center_y - 4, 'color': '#E6FFE6'}
    ]

    for i, block in enumerate(pinn_blocks):
        rect = FancyBboxPatch((2, block['y']), 6, 1.2,
                             boxstyle="round,pad=0.1",
                             facecolor=block['color'],
                             edgecolor='#4A90E2', linewidth=2)
        ax2.add_patch(rect)
        ax2.text(5, block['y'] + 0.6, block['name'],
                ha='center', va='center', fontsize=12, fontweight='bold')

        # 箭头连接
        if i < len(pinn_blocks) - 1:
            ax2.arrow(5, block['y'], 0, -0.3, head_width=0.2, head_length=0.1,
                     fc='#4A90E2', ec='#4A90E2', linewidth=2)

    # PINN方法特点 - 在流程下方居中
    # 特点标题
    ax2.text(5, features_y + 1, 'PINN方法优势',
            ha='center', va='center', fontsize=14, fontweight='bold',
            color='#4A90E2')

    # 优势列表
    advantages = [
        '• 嵌入物理定律约束',
        '• 数据高效深度学习',
        '• 智能误差补偿机制',
        '• 不确定性量化能力'
    ]

    for i, advantage in enumerate(advantages):
        ax2.text(5, features_y - i*0.4, advantage,
                ha='center', va='center', fontsize=11, color='#4A90E2')

    # 添加对比箭头
    fig.text(0.5, 0.5, '→', fontsize=60, ha='center', va='center',
             color='#F5A623', fontweight='bold')
    fig.text(0.5, 0.45, '改进', fontsize=16, ha='center', va='center',
             color='#F5A623', fontweight='bold')

    plt.tight_layout()
    return fig

if __name__ == "__main__":
    # 生成传统基线方法流程图
    fig1 = create_traditional_baseline_flow()
    fig1.savefig('/Users/mac/leo2/leo_nav_pinn/graph/traditional_baseline_flow.png',
                 dpi=300, bbox_inches='tight', facecolor='white')
    print("传统基线方法流程图已保存: traditional_baseline_flow.png")

    # 生成对比图
    fig2 = create_vs_pinn_comparison()
    fig2.savefig('/Users/mac/leo2/leo_nav_pinn/graph/traditional_vs_pinn_comparison.png',
                 dpi=300, bbox_inches='tight', facecolor='white')
    print("传统方法vs PINN对比图已保存: traditional_vs_pinn_comparison.png")

    plt.show()