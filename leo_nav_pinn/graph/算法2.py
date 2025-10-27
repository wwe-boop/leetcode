#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件三：模块二算法图 (原始版本)
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

def create_module2_algorithm_diagram():
    """创建模块二算法流程图 (来自您提供的原始脚本)"""
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig, ax = plt.subplots(1, 1, figsize=(16, 10))

    ax.set_title('模块二：CNN-LSTM-Attention误差补偿算法（信号中断期智能补偿）', fontsize=16, weight='bold', pad=20)

    # CNN层
    cnn_boxes = [
        {'name': 'IMU原始数据\n[ax,ay,az,gx,gy,gz]', 'pos': (2, 8.5), 'color': '#E8F4FD'},
        {'name': 'Conv1D Layer 1\nkernel=5, filters=64', 'pos': (2, 7), 'color': '#F3E5F5'},
        {'name': 'BatchNorm+ReLU\nMaxPool1D', 'pos': (2, 5.5), 'color': '#F3E5F5'},
        {'name': 'Conv1D Layer 2\nkernel=3, filters=128', 'pos': (2, 4), 'color': '#F3E5F5'},
        {'name': 'Conv1D Layer 3\nkernel=3, filters=256', 'pos': (2, 2.5), 'color': '#F3E5F5'},
    ]

    # LSTM层 - 调整y坐标对齐
    lstm_boxes = [
        {'name': '特征重排\n[batch,seq,features]', 'pos': (5, 5.5), 'color': '#E1F5FE'},
        {'name': 'Bidirectional LSTM\nhidden=128, layers=2', 'pos': (5, 4), 'color': '#E1F5FE'},
        {'name': 'Dropout防过拟合\nrate=0.2', 'pos': (5, 2.5), 'color': '#E1F5FE'},
    ]

    # Attention层
    attention_boxes = [
        {'name': '时间注意力权重\n计算', 'pos': (8, 5.5), 'color': '#FFE0B2'},
        {'name': 'Softmax归一化\n权重分配', 'pos': (8, 4), 'color': '#FFE0B2'},
        {'name': '上下文向量\n加权求和', 'pos': (8, 2.5), 'color': '#FFE0B2'},
    ]

    # 预测层
    prediction_boxes = [
        {'name': 'INS状态编码\n[pos,vel,att]', 'pos': (11, 6.5), 'color': '#E8F5E8'},
        {'name': '特征融合\n[context+ins]', 'pos': (11, 5), 'color': '#E8F5E8'},
        {'name': '误差预测头\nFC layers', 'pos': (11, 3.5), 'color': '#E8F5E8'},
        {'name': '不确定性估计\n置信度输出', 'pos': (11, 2), 'color': '#E8F5E8'},
    ]

    # 输出
    output_boxes = [
        {'name': '位置误差修正\nΔ[x,y,z]', 'pos': (14, 5.5), 'color': '#FFCDD2'},
        {'name': '速度误差修正\nΔ[vx,vy,vz]', 'pos': (14, 4), 'color': '#FFCDD2'},
        {'name': '姿态误差修正\nΔ[roll,pitch,yaw]', 'pos': (14, 2.5), 'color': '#FFCDD2'},
    ]

    # 绘制所有框
    all_boxes = cnn_boxes + lstm_boxes + attention_boxes + prediction_boxes + output_boxes

    for box in all_boxes:
        rect = FancyBboxPatch(
            (box['pos'][0]-0.8, box['pos'][1]-0.4), 1.6, 0.8,
            boxstyle="round,pad=0.1",
            facecolor=box['color'],
            edgecolor='black',
            linewidth=1
        )
        ax.add_patch(rect)
        ax.text(box['pos'][0], box['pos'][1], box['name'],
                ha='center', va='center', fontsize=9, weight='bold')

    # 绘制连接线 - 调整连接路径
    connections = [
        # CNN流程
        ((2, 8.1), (2, 7.4)), ((2, 6.6), (2, 5.9)), ((2, 5.1), (2, 4.4)), ((2, 3.6), (2, 2.9)),
        # CNN到LSTM
        ((2.8, 4), (4.2, 5.5)), ((5, 5.1), (5, 4.4)), ((5, 3.6), (5, 2.9)),
        # LSTM到Attention
        ((5.8, 4), (7.2, 5.5)), ((8, 5.1), (8, 4.4)), ((8, 3.6), (8, 2.9)),
        # Attention到预测
        ((8.8, 4), (10.2, 5)), ((11, 4.6), (11, 3.9)), ((11, 3.1), (11, 2.4)),
        # 到输出
        ((11.8, 3.5), (13.2, 5.5)), ((11.8, 3.5), (13.2, 4)), ((11.8, 3.5), (13.2, 2.5)),
    ]

    for start, end in connections:
        ax.annotate('', xy=end, xytext=start,
                   arrowprops=dict(arrowstyle='->', lw=1.5, color='blue'))

    # 添加模块标签 - 修正Attention标签位置
    ax.text(2, 9.5, 'CNN特征提取', ha='center', va='center',
            fontsize=12, weight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor='lightpink'))
    ax.text(5, 6.5, 'LSTM时序建模', ha='center', va='center',
            fontsize=12, weight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue'))
    ax.text(8, 6.5, 'Attention机制', ha='center', va='center',
            fontsize=12, weight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow'))
    ax.text(11, 7.5, '误差预测', ha='center', va='center',
            fontsize=12, weight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen'))

    # 数学公式标注 - 往左移动四个小框
    ax.text(1.5, 1, 'CNN: Feature extraction from IMU',
             fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow'))
    ax.text(4.5, 1, 'LSTM: Temporal modeling',
             fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow'))
    ax.text(7.5, 1, 'Attention: Weight allocation',
             fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow'))
    ax.text(10.5, 1, 'Output: Error prediction',
             fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow'))

    # 移除信号中断标识部分，内容已添加到标题中
    # outage_box = FancyBboxPatch(
    #     (0.5, 6), 1, 2,
    #     boxstyle="round,pad=0.1",
    #     facecolor='yellow',
    #     edgecolor='red',
    #     linewidth=2
    # )
    # ax.add_patch(outage_box)
    # ax.text(1, 7, '信号中断期\n智能补偿', ha='center', va='center',
    #         fontsize=10, weight='bold', color='red')

    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')

    plt.tight_layout()

    # 将图片保存到脚本运行的当前目录
    output_filename = 'module2_algorithm_diagram.png'
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"图表已生成：{output_filename}")

    # plt.show()  # 注释掉显示窗口避免阻塞

if __name__ == "__main__":
    print("生成模块二算法图 (原始版本)...")
    create_module2_algorithm_diagram()
    print("图表生成完成！")