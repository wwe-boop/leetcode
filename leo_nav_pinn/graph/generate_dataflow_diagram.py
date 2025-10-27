#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件一：LEO卫星智能导航增强系统 - 数据流图 (原始版本)
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

def create_system_dataflow_diagram():
    """创建系统整体数据流图 (来自您提供的原始脚本)"""
    
    # 设置中文字体，以确保在不同系统上能正确显示
    # SimHei 是黑体, 您可以根据自己的系统替换为其他可用字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig, ax = plt.subplots(1, 1, figsize=(20, 14))

    # 定义颜色方案
    colors = {
        'input': '#E8F4FD',      # 浅蓝色 - 输入数据
        'module1': '#E1F5FE',    # 青色 - 模块一
        'module2': '#F3E5F5',    # 紫色 - 模块二
        'traditional': '#FFF3E0', # 橙色 - 传统算法
        'fusion': '#E8F5E8',     # 绿色 - 融合
        'output': '#FFEBEE'      # 红色 - 输出
    }

    # 输入数据源 - 增加垂直间距
    input_boxes = [
        {'name': 'LEO/GNSS\n伪距观测', 'pos': (1.5, 10), 'color': colors['input']},
        {'name': 'IMU数据\n(加速度+角速度)', 'pos': (1.5, 8), 'color': colors['input']},
        {'name': '卫星星历\n(位置+钟差)', 'pos': (1.5, 6), 'color': colors['input']},
    ]

    # 模块一：PINN鲁棒状态估计 - 重新布局避免重叠
    module1_boxes = [
        {'name': '数据预处理\n& 归一化', 'pos': (4.5, 9), 'color': colors['module1']},
        {'name': 'ODE-PINN\n状态估计器', 'pos': (7.5, 10.5), 'color': colors['module1']},
        {'name': '残差加速度\n学习网络', 'pos': (7.5, 8.5), 'color': colors['module1']},
        {'name': '物理约束\n损失计算', 'pos': (10.5, 10), 'color': colors['module1']},
        {'name': '不确定性\n量化', 'pos': (10.5, 8), 'color': colors['module1']},
    ]

    # 传统基线算法 - 横向分散
    traditional_boxes = [
        {'name': 'EKF状态估计器\n(16维状态)', 'pos': (4.5, 5.5), 'color': colors['traditional']},
        {'name': 'UKF状态估计器\n(Sigma点)', 'pos': (7.5, 5.5), 'color': colors['traditional']},
        {'name': 'WLS几何解算\n(仅GNSS)', 'pos': (10.5, 5.5), 'color': colors['traditional']},
    ]

    # 模块二：CNN-LSTM-Attention误差补偿 - 增加间距
    module2_boxes = [
        {'name': 'IMU特征\n提取(CNN)', 'pos': (4.5, 3), 'color': colors['module2']},
        {'name': '时序建模\n(LSTM)', 'pos': (7.5, 3), 'color': colors['module2']},
        {'name': '注意力机制\n(Temporal)', 'pos': (10.5, 3), 'color': colors['module2']},
        {'name': 'INS误差\n预测器', 'pos': (13.5, 3), 'color': colors['module2']},
    ]

    # 融合与输出 - 垂直分布
    fusion_boxes = [
        {'name': '自适应融合\n权重计算', 'pos': (13.5, 8), 'color': colors['fusion']},
        {'name': 'EKF+PINN\n融合估计器', 'pos': (16, 7.5), 'color': colors['fusion']},
        {'name': '智能门控\n机制', 'pos': (13.5, 5.5), 'color': colors['fusion']},
    ]

    output_boxes = [
        {'name': '高精度位置\n速度姿态', 'pos': (18.5, 9), 'color': colors['output']},
        {'name': '预测不确定性\n置信度', 'pos': (18.5, 7), 'color': colors['output']},
        {'name': '系统健康\n状态监控', 'pos': (18.5, 5), 'color': colors['output']},
    ]

    # 绘制所有框
    all_boxes = input_boxes + module1_boxes + traditional_boxes + module2_boxes + fusion_boxes + output_boxes

    # 绘制所有框，调整大小和文字
    for box in all_boxes:
        rect = FancyBboxPatch(
            (box['pos'][0]-0.9, box['pos'][1]-0.5), 1.8, 1.0,
            boxstyle="round,pad=0.15",
            facecolor=box['color'],
            edgecolor='black',
            linewidth=1.2
        )
        ax.add_patch(rect)
        ax.text(box['pos'][0], box['pos'][1], box['name'],
                ha='center', va='center', fontsize=10, weight='bold')

    # 绘制数据流连接线 - 调整到框边缘并使用深蓝色
    connections = [
        # 输入到模块一 - 从右边缘到左边缘
        ((2.4, 10), (3.6, 9)), ((2.4, 8), (3.6, 9)), ((2.4, 6), (3.6, 9)),
        # 模块一内部流程 - 从右边缘到左边缘
        ((5.4, 9), (6.6, 10.5)), ((5.4, 9), (6.6, 8.5)),
        ((8.4, 10.5), (9.6, 10)), ((8.4, 8.5), (9.6, 8)),
        ((8.4, 8.5), (9.6, 10)),
        # 输入到传统算法 - 从右边缘到左边缘
        ((2.4, 8), (3.6, 5.5)), ((2.4, 6), (3.6, 5.5)),
        ((5.4, 5.5), (6.6, 5.5)), ((8.4, 5.5), (9.6, 5.5)),
        # 输入到模块二 - 从右边缘到左边缘
        ((2.4, 6), (3.6, 3)), ((5.4, 3), (6.6, 3)),
        ((8.4, 3), (9.6, 3)), ((11.4, 3), (12.6, 3)),
        # 到融合模块 - 从右边缘到左边缘
        ((11.4, 10), (12.6, 8)), ((11.4, 5.5), (12.6, 5.5)),
        ((14.4, 3), (12.6, 5.5)),
        ((14.4, 8), (15.1, 7.5)), ((14.4, 5.5), (15.1, 7.5)),
        # 到输出 - 从右边缘到左边缘
        ((16.9, 7.5), (17.6, 9)), ((16.9, 7.5), (17.6, 7)), ((16.9, 7.5), (17.6, 5)),
    ]

    # 绘制连接线，使用深蓝色，箭头不进入框内
    for start, end in connections:
        ax.annotate('', xy=end, xytext=start,
                   arrowprops=dict(arrowstyle='->', lw=2, color='#003366', alpha=0.8,
                                 shrinkA=0, shrinkB=5))

    # 添加模块标题 - 调整位置避免重叠
    ax.text(7.5, 12, '模块一：PINN鲁棒状态估计', ha='center', va='center',
            fontsize=14, weight='bold', bbox=dict(boxstyle="round,pad=0.4", facecolor='lightblue', alpha=0.8))
    ax.text(7.5, 4.2, '传统基线算法', ha='center', va='center',
            fontsize=14, weight='bold', bbox=dict(boxstyle="round,pad=0.4", facecolor='lightyellow', alpha=0.8))
    ax.text(9, 1.8, '模块二：CNN-LSTM-Attention误差补偿', ha='center', va='center',
            fontsize=14, weight='bold', bbox=dict(boxstyle="round,pad=0.4", facecolor='lightpink', alpha=0.8))
    
    # 添加信号中断检测标识 - 调整位置
    outage_box = FancyBboxPatch(
        (1, 0.3), 3.5, 1,
        boxstyle="round,pad=0.15",
        facecolor='yellow',
        edgecolor='red',
        linewidth=2
    )
    ax.add_patch(outage_box)
    ax.text(2.75, 0.8, '信号中断检测\n自动切换机制', ha='center', va='center',
            fontsize=10, weight='bold', color='red')

    # 添加切换控制线
    ax.annotate('', xy=(8, 2.5), xytext=(4.5, 1.3),
               arrowprops=dict(arrowstyle='->', lw=2, color='red', linestyle='--'))

    ax.set_xlim(0, 20)
    ax.set_ylim(0, 13)
    ax.set_title('LEO卫星智能导航增强系统 - 数据流图', fontsize=18, weight='bold', pad=20)
    ax.axis('off')

    plt.tight_layout()
    
    # 将图片保存到脚本运行的当前目录
    output_filename = 'system_dataflow_diagram.png'
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"图表已生成：{output_filename}")
    
    plt.show()

if __name__ == "__main__":
    print("生成LEO卫星智能导航增强系统 - 数据流图 (原始版本)...")
    create_system_dataflow_diagram()
    print("图表生成完成！")