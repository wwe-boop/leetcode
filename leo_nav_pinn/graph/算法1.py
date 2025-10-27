#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件二：模块一算法图 (原始版本)
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

def create_module1_algorithm_diagram():
    """创建模块一算法流程图 """
    
    # 设置中文字体和LaTeX渲染
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['text.usetex'] = False  # 使用matplotlib的数学渲染而非LaTeX

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 10))

    # === 左侧：ODE-PINN算法 ===
    ax1.set_title('模块一：ODE-PINN算法流程', fontsize=14, weight='bold', pad=20)

    # ODE-PINN流程框
    pinn_boxes = [
        {'name': '输入观测数据\n[伪距, IMU, 时间]', 'pos': (2, 9), 'color': '#E8F4FD'},
        {'name': 'Fourier时间特征\n编码', 'pos': (2, 7.5), 'color': '#E1F5FE'},
        {'name': '上下文特征\n构建', 'pos': (2, 6), 'color': '#E1F5FE'},
        {'name': 'ResidualAccelNet\n残差加速度学习', 'pos': (2, 4.5), 'color': '#FFE0B2'},
        {'name': 'ODE积分器\n状态演化', 'pos': (2, 3), 'color': '#FFE0B2'},
        {'name': '物理约束损失\n计算', 'pos': (5, 7), 'color': '#F3E5F5'},
        {'name': '几何约束\nHuber损失', 'pos': (5, 5.5), 'color': '#F3E5F5'},
        {'name': '连续性约束\n平滑性约束', 'pos': (5, 4), 'color': '#F3E5F5'},
        {'name': '总损失函数\n反向传播', 'pos': (5, 2.5), 'color': '#FFCDD2'},
        {'name': '输出：位置、速度\n钟差、不确定性', 'pos': (2, 1), 'color': '#C8E6C9'},
    ]

    for box in pinn_boxes:
        rect = FancyBboxPatch(
            (box['pos'][0]-0.8, box['pos'][1]-0.4), 1.6, 0.8,
            boxstyle="round,pad=0.1",
            facecolor=box['color'],
            edgecolor='black',
            linewidth=1
        )
        ax1.add_patch(rect)
        ax1.text(box['pos'][0], box['pos'][1], box['name'],
                ha='center', va='center', fontsize=9, weight='bold')

    # 数学公式标注
    ax1.text(7, 8.5, r'$\mathbf{x}(t) = [\mathbf{r}, \mathbf{v}, b_{clock}, \dot{b}_{clock}]$',
             fontsize=11, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow'))
    ax1.text(7, 7.5, r'$\frac{d\mathbf{v}}{dt} = \mathbf{a}_{meas} - \mathbf{g} + \mathbf{a}_{res}(t)$',
             fontsize=11, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow'))
    ax1.text(7, 6.5, r'$\mathcal{L} = \mathcal{L}_{geo}\mathcal{L}_{geo} + \mathcal{L}_{cont}\mathcal{L}_{cont}$',
             fontsize=11, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow'))
    ax1.text(7, 5.5, r'$\rho_{model} = |\mathbf{r}_{sat} - \mathbf{r}_{user}| + b_{clock}$',
             fontsize=11, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow'))

    # 连接线
    pinn_connections = [
        ((2, 8.6), (2, 7.9)), ((2, 7.1), (2, 6.4)), ((2, 5.6), (2, 4.9)),
        ((2, 4.1), (2, 3.4)), ((2.8, 6), (4.2, 7)), ((2.8, 4.5), (4.2, 5.5)),
        ((2.8, 3), (4.2, 4)), ((5, 6.6), (5, 5.9)), ((5, 5.1), (5, 4.4)),
        ((5, 3.6), (5, 2.9)), ((4.2, 2.5), (2.8, 1)),
    ]

    for start, end in pinn_connections:
        ax1.annotate('', xy=end, xytext=start,
                   arrowprops=dict(arrowstyle='->', lw=1.5, color='blue'))

    ax1.set_xlim(0, 9)
    ax1.set_ylim(0, 10)
    ax1.axis('off')

    # === 右侧：传统基线算法对比 ===
    ax2.set_title('传统基线算法对比', fontsize=14, weight='bold', pad=20)

    # EKF/UKF流程 - 调整头部对齐
    traditional_boxes = [
        {'name': 'EKF状态预测\n16维状态向量', 'pos': (1.5, 8.5), 'color': '#FFF3E0'},
        {'name': '状态转移矩阵\nJacobian计算', 'pos': (1.5, 7), 'color': '#FFF3E0'},
        {'name': '协方差预测\nP = FPF^T + Q', 'pos': (1.5, 5.5), 'color': '#FFF3E0'},
        {'name': 'GNSS观测更新\nKalman增益', 'pos': (1.5, 4), 'color': '#FFF3E0'},
        {'name': 'NIS门控检测\n异常处理', 'pos': (1.5, 2.5), 'color': '#FFF3E0'},
        {'name': 'UKF Sigma点\n生成与传播', 'pos': (4.5, 8.5), 'color': '#E3F2FD'},
        {'name': '无迹变换\n非线性处理', 'pos': (4.5, 7), 'color': '#E3F2FD'},
        {'name': '观测预测\n创新协方差', 'pos': (4.5, 5.5), 'color': '#E3F2FD'},
        {'name': 'WLS几何解算\n最小二乘', 'pos': (7.5, 8.5), 'color': '#E8F5E8'},
        {'name': '迭代求解\n位置钟差', 'pos': (7.5, 7), 'color': '#E8F5E8'},
    ]

    for box in traditional_boxes:
        rect = FancyBboxPatch(
            (box['pos'][0]-0.7, box['pos'][1]-0.4), 1.4, 0.8,
            boxstyle="round,pad=0.1",
            facecolor=box['color'],
            edgecolor='black',
            linewidth=1
        )
        ax2.add_patch(rect)
        ax2.text(box['pos'][0], box['pos'][1], box['name'],
                ha='center', va='center', fontsize=8, weight='bold')

    # 算法标签
    ax2.text(1.5, 9.5, 'EKF算法', ha='center', va='center',
            fontsize=12, weight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor='orange'))
    ax2.text(4.5, 9.5, 'UKF算法', ha='center', va='center',
            fontsize=12, weight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue'))
    ax2.text(7.5, 9.5, 'WLS算法', ha='center', va='center',
            fontsize=12, weight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen'))

    # 连接线 - 调整WLS连接线
    ekf_connections = [((1.5, 8.1), (1.5, 7.4)), ((1.5, 6.6), (1.5, 5.9)), ((1.5, 5.1), (1.5, 4.4)), ((1.5, 3.6), (1.5, 2.9))]
    ukf_connections = [((4.5, 8.1), (4.5, 7.4)), ((4.5, 6.6), (4.5, 5.9))]
    wls_connections = [((7.5, 8.1), (7.5, 7.4))]

    for start, end in ekf_connections + ukf_connections + wls_connections:
        ax2.annotate('', xy=end, xytext=start,
                   arrowprops=dict(arrowstyle='->', lw=1.5, color='green'))

    # 性能对比表格
    ax2.text(1.5, 1.5, 'EKF特点:\n• 线性化误差\n• 计算高效\n• 中断时发散',
             ha='center', va='center', fontsize=8,
             bbox=dict(boxstyle="round,pad=0.3", facecolor='#FFECB3'))
    ax2.text(4.5, 1.5, 'UKF特点:\n• 非线性处理\n• Sigma点方法\n• 计算开销大',
             ha='center', va='center', fontsize=8,
             bbox=dict(boxstyle="round,pad=0.3", facecolor='#E1F5FE'))
    ax2.text(7.5, 1.5, 'WLS特点:\n• 几何解算\n• 无动态模型\n• 中断时失效',
             ha='center', va='center', fontsize=8,
             bbox=dict(boxstyle="round,pad=0.3", facecolor='#E8F5E8'))

    ax2.set_xlim(0, 9)
    ax2.set_ylim(0, 10)
    ax2.axis('off')

    plt.tight_layout()
    
    # 将图片保存到脚本运行的当前目录
    output_filename = 'module1_algorithms_diagram.png'
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"图表已生成：{output_filename}")
    
    plt.show()

if __name__ == "__main__":
    print("生成模块一算法图 (原始版本)...")
    create_module1_algorithm_diagram()
    print("图表生成完成！")