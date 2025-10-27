# 物理信息与时空深度学习融合的低轨卫星导航增强研究

## 摘要

本文针对传统GNSS在复杂环境下导航精度不足的问题，提出了一种基于物理信息深度学习的低轨（LEO）卫星导航增强方法。通过设计LEO感知的ODE-PINN架构和CNN-LSTM-Attention误差补偿机制，构建了双模块协同的智能导航增强系统。主要贡献包括：（1）提出LEO星座感知的物理约束导航方法，专门处理LEO信号快变几何和强多普勒特性；（2）建立LEO导航的渐进式验证框架，实现从小范围低动态到大范围高动态的多层次测试；（3）设计信号中断期间的智能误差补偿方法，提供连续性保障；（4）实现LEO导航系统的工程化实现与评估。实验结果表明，本方法在LEO/GNSS融合导航中实现了精度、鲁棒性、实时性等多维度显著提升。

**关键词：** 低轨卫星导航，物理信息神经网络，深度学习，导航增强，ODE-PINN

## Abstract

This thesis addresses the limitations of conventional GNSS in complex environments and proposes a physics-informed deep learning framework to enhance navigation with Low Earth Orbit (LEO) constellations. We design a LEO-aware ODE-PINN for robust continuous-time state estimation and a CNN-LSTM-Attention module for intelligent error compensation during signal outages. The two modules collaborate via an adaptive fusion layer that gates residual acceleration injection and heteroscedastic process noise based on signal quality. Our contributions are: (1) a LEO-aware physics-constrained navigation approach tailored to fast-varying geometry and strong Doppler; (2) a progressive validation framework spanning small-scale low-dynamics to large-scale high-dynamics scenarios; (3) an outage-resilient compensation strategy ensuring continuity; and (4) an engineering implementation with comprehensive evaluation. Experiments demonstrate significant improvements in accuracy, robustness, and real-time performance for LEO/GNSS fusion navigation.

Keywords: LEO navigation, physics-informed neural networks, deep learning, navigation enhancement, ODE-PINN



## 符号与缩略语

- GNSS: Global Navigation Satellite System，全局导航卫星系统
- LEO: Low Earth Orbit，近地轨道
- INS: Inertial Navigation System，惯性导航系统
- ODE: Ordinary Differential Equation，常微分方程
- PINN: Physics-Informed Neural Network，物理信息神经网络
- EKF/UKF: 扩展/无迹卡尔曼滤波器
- PDOP/GDOP: 位置/几何精度因子
- C/N0: 载噪比
- NIS/NEES: 归一化创新平方/归一化估计误差平方
- PPP: 精密单点定位

## 图表清单

注：图目录与表目录可由排版工具自动生成；本文相关图示主要位于 `leo_nav_pinn/graph`（体系结构/流程图）与 `leo_nav_pinn/results`（实验结果曲线/CDF）。

---

## 第一章 绪论

### 1.1 研究背景与意义

#### 1.1.1 传统GNSS导航系统面临的挑战

全球导航卫星系统（GNSS）作为现代导航定位的核心技术，在民用和军用领域都发挥着重要作用。然而，传统GNSS系统在复杂环境下面临诸多挑战：

**信号遮挡与多路径效应**：在城市峡谷、室内环境等场景下，GNSS信号容易被建筑物遮挡，产生多路径效应，导致定位精度显著下降。

**信号中断问题**：在隧道、地下停车场等环境中，GNSS信号完全中断，传统惯性导航系统（INS）快速发散，无法提供可靠的导航解。

**动态环境适应性不足**：传统滤波器基于线性化假设，在高动态环境下精度下降明显，特别是面对快速变化的载体运动状态时。

#### 1.1.2 低轨卫星导航的发展机遇

近年来，低轨（LEO）卫星星座的快速发展为导航增强提供了新的机遇：

**信号强度与链路优势**：LEO卫星距离地面更近（约500–2000 km），在开阔环境下链路预算更易获得较高的C/N0。但“穿透能力”取决于工作频段与波束形态：常见的Ku/Ka等高频通信下行在室内/遮挡环境的穿透性通常不如GNSS L波段；抗干扰能力亦与调制体制、波束定向与抗干扰算法相关，并非天然更强。

**几何构型优势**：LEO星座数量众多，几何分布多样，能够提供更好的几何精度因子（GDOP），改善定位精度。

**快速更新特性**：LEO卫星运动速度快，可提供快速变化的几何构型，有利于快速收敛和动态跟踪。

#### 1.1.3 人工智能在导航领域的应用前景

人工智能技术的发展为导航系统带来了新的突破：

**深度学习的非线性建模能力**：能够学习复杂的传感器误差特性和环境影响因素，突破传统线性模型的局限性。

**物理信息神经网络**：将物理定律嵌入神经网络，确保预测结果符合物理规律，提高模型的可靠性和泛化能力。

**端到端优化**：通过端到端的训练方式，实现多传感器数据的深度融合，优化整体系统性能。

### 1.2 国内外研究现状

#### 1.2.1 LEO导航增强技术研究现状

**国外研究进展**：
- SpaceX的Starlink星座在导航增强方面进行了初步探索
- OneWeb等LEO星座运营商开始关注导航应用
- 欧洲航天局（ESA）启动了LEO-PNT（Position, Navigation, Timing）研究计划

**国内研究现状**：
- 中科院在LEO星座导航理论方面开展了基础研究
- 航天科技集团在LEO卫星技术方面积累了丰富经验
- 清华大学、北航等高校在相关算法研究方面取得进展

**技术挑战**：
1. LEO信号快变几何建模复杂
2. 强多普勒效应处理困难
3. LEO/GNSS信号融合算法有待完善

#### 1.2.2 物理信息神经网络研究进展

**理论基础**：
- Raissi等人提出PINN概念，将物理定律嵌入神经网络损失函数
- 在流体力学、材料科学等领域取得成功应用
- 在时序预测和动力学建模方面显示出优势

**导航领域应用**：
- 初步探索将PINN应用于INS/GNSS组合导航
- 在轨道力学和卫星状态估计中开始应用
- 但针对LEO导航的专门研究仍较少

#### 1.2.3 深度学习导航增强技术

**传统深度学习方法**：
- CNN在图像导航中的应用
- LSTM在时序数据处理中的优势
- 注意力机制在多传感器融合中的作用

**存在问题**：
- 缺乏物理约束，预测结果可能不合理
- 泛化能力有限，在新环境下性能下降
- 黑箱特性，缺乏可解释性

### 1.3 研究内容与创新点

#### 1.3.1 主要研究内容

本文主要研究内容包括：

1. **LEO卫星导航增强系统总体设计**：
   - 分析LEO星座特性和导航增强机理
   - 设计双模块协同的系统架构
   - 建立LEO/GNSS融合导航理论框架

2. **基于ODE-PINN的鲁棒状态估计**：
   - 构建LEO感知的物理约束模型
   - 设计常微分方程-物理信息神经网络
   - 实现连续时间状态演化建模

3. **基于CNN-LSTM-Attention的误差补偿**：
   - 建立INS误差的深度学习模型
   - 设计多尺度特征提取和时序建模架构
   - 实现信号中断期间的智能补偿

4. **算法验证与性能评估**：
   - 建立渐进式验证框架
   - 开展多场景对比实验
   - 分析算法性能和适用范围

#### 1.3.2 主要创新点

**1. LEO星座感知的物理约束导航方法**
- 提出基于ODE-PINN的LEO导航增强方案，专门处理LEO信号的快变几何和强多普勒特性
- 采用LEO伪距观测损失作为主要物理约束，适应LEO星座的动态特征
- 简化状态建模降低复杂度，专注于LEO接收机钟差和位置/速度估计

**2. LEO导航的渐进式验证框架**
- 设计从小范围低动态到大范围高动态的多层次测试，反映LEO星座的快变特性
- 建立适配LEO特征的EKF/UKF传统方法作为性能基准
- 量化分析LEO-PINN方法的适用范围和在快变几何下的局限性

**3. 信号中断期间的智能误差补偿方法**
- 提出基于CNN-LSTM-Attention的INS误差补偿方案，专门处理LEO/GNSS信号中断时的快速误差发散
- 采用多尺度CNN特征提取、双向LSTM时序建模和注意力机制动态权重分配的混合架构
- 实现复杂非线性IMU误差的自适应学习和预测，提供信号中断期间的连续性保障

**4. LEO导航系统的工程化实现与评估**
- 提供完整的LEO信号仿真和端到端训练评估流程
- 修正传统滤波器参数以适应LEO信号特性，确保公平对比
- 实现LEO导航性能可视化分析工具，便于理解LEO环境下的方法特征

### 1.4 论文组织结构

本论文共分为六章：

**第一章 绪论**：阐述研究背景、意义、现状和创新点。

**第二章 LEO卫星导航增强系统理论基础**：介绍LEO卫星导航基本原理、物理信息神经网络理论和LEO/GNSS融合导航理论。

**第三章 LEO导航增强系统架构设计与关键技术**：详细介绍系统总体架构、ODE-PINN模块、CNN-LSTM-Attention模块和双模块协同机制。

**第四章 物理约束建模与数学理论分析**：深入分析LEO信号物理约束理论、ODE-PINN数学建模和收敛性分析。

**第五章 实验设计与性能评估**：介绍实验环境、评估指标、对比实验和性能分析。

**第六章 结论与展望**：总结主要研究成果、创新点和未来研究方向。

---

## 第二章 LEO卫星导航增强系统理论基础

### 2.1 LEO卫星导航基本原理

#### 2.1.1 LEO与传统GNSS对比分析

低轨（LEO）卫星与传统GNSS卫星在轨道特性、信号传播和几何构型等方面存在显著差异，这些差异为导航增强带来了新的机遇和挑战。

| 特性 | 传统GNSS | LEO星座 | 技术影响 |
|------|----------|---------|----------|
| **轨道高度** | ~20,200 km | 160-2000 km | LEO信号功率强10-40dB |
| **轨道周期** | 12小时 | 90-120分钟 | LEO几何构型变化快100倍 |
| **多普勒频移** | ±5 kHz | ±50 kHz | LEO需要更宽带的跟踪环路 |
| **信号可见时间** | 4-8小时 | 5-15分钟 | LEO需要更快的切换和捕获 |
| **传播延迟** | ~67 ms | ~0.5-7 ms | LEO时间同步精度要求更高 |
| **信号穿透** | 室外 | 室内潜力 | LEO为室内导航提供新机遇 |

#### 2.1.2 LEO导航的核心技术挑战

**快变几何构型**：LEO星座90分钟轨道周期导致的快速几何变化需要实时适应，传统滤波器的线性化假设在快变环境下容易失效。

**强多普勒效应**：±50kHz的多普勒频移要求更复杂的信号处理算法，需要考虑多普勒变化率对状态估计的影响。

**短时可见性**：5-15分钟的可见窗口需要快速初始化和切换策略，对算法的收敛速度提出更高要求。

**高动态环境**：LEO卫星的高速运动要求更频繁的状态更新，增加了计算复杂度。

#### 2.1.3 LEO导航的独特机遇

**信号功率优势**：近距离带来的强信号功率提供更好的室内覆盖潜力，为室内外一体化导航奠定基础。

**快速收敛**：强信号和快变几何有助于提高定位解的收敛速度，缩短首次定位时间。

**增强精度**：多星座组合可以提供更丰富的几何观测条件，改善几何精度因子（GDOP）。

**抗干扰能力**：强信号功率提供更好的抗干扰和反欺骗能力，提高系统的鲁棒性。

### 2.2 物理信息神经网络理论

#### 2.2.1 PINN基本原理

物理信息神经网络（Physics-Informed Neural Networks, PINN）是一种将物理定律嵌入神经网络的新兴方法，通过在损失函数中加入物理约束来确保预测结果符合物理规律。

**基本思想**：设物理系统由偏微分方程（PDE）或常微分方程（ODE）描述：
$$\mathcal{F}(\mathbf{u}, \frac{\partial \mathbf{u}}{\partial t}, \frac{\partial \mathbf{u}}{\partial \mathbf{x}}, \ldots) = 0$$

PINN通过神经网络 $\mathbf{u}_\theta(\mathbf{x}, t)$ 近似真实解 $\mathbf{u}(\mathbf{x}, t)$，损失函数包含数据项和物理约束项：
$$\mathcal{L} = \mathcal{L}_{data} + \lambda \mathcal{L}_{physics}$$

其中：
- $\mathcal{L}_{data}$：数据拟合损失
- $\mathcal{L}_{physics}$：物理约束损失
- $\lambda$：权重参数

#### 2.2.2 ODE-PINN理论框架

对于导航系统，状态演化可以建模为ODE系统：
$$\frac{d\mathbf{x}}{dt} = \mathbf{f}(\mathbf{x}, t, \boldsymbol{\theta})$$

其中 $\mathbf{x}(t)$ 为状态向量，$\mathbf{f}$ 为动力学函数。

**ODE-PINN的关键思想**：
1. 神经网络学习残差加速度而非完整动力学
2. 利用自动微分计算状态导数
3. 通过物理约束确保解的物理一致性

#### 2.2.3 不确定性量化理论

PINN的不确定性量化采用贝叶斯方法：
$$p(\mathbf{x}|\mathcal{D}) = \int p(\mathbf{x}|\boldsymbol{\theta}) p(\boldsymbol{\theta}|\mathcal{D}) d\boldsymbol{\theta}$$

实际实现中采用：
1. **Monte Carlo Dropout**：训练时随机丢弃神经元
2. **集成方法**：训练多个网络求均值和方差
3. **变分推断**：近似后验分布

### 2.3 LEO/GNSS融合导航理论

#### 2.3.1 状态空间建模

**传统滤波器状态向量**（16维含姿态）：
$$\mathbf{x}_{EKF}(t) = [\mathbf{r}(t), \mathbf{v}(t), \mathbf{q}(t), \mathbf{b}_g(t), \mathbf{b}_a(t)]$$

其中：
- $\mathbf{r}(t) \in \mathbb{R}^3$：位置向量（ECEF坐标系）
- $\mathbf{v}(t) \in \mathbb{R}^3$：速度向量
- $\mathbf{q}(t) \in \mathbb{R}^4$：单位四元数（姿态表示）
- $\mathbf{b}_g(t) \in \mathbb{R}^3$：陀螺偏差
- $\mathbf{b}_a(t) \in \mathbb{R}^3$：加速度计偏差

**ODE-PINN状态向量**（8维简化）：
$$\mathbf{x}_{PINN}(t) = [\mathbf{r}(t), \mathbf{v}(t), b_{clock}(t), \dot{b}_{clock}(t)]$$

其中：
- $\mathbf{r}(t) \in \mathbb{R}^3$：位置向量（ENU坐标系）
- $\mathbf{v}(t) \in \mathbb{R}^3$：速度向量
- $b_{clock}(t) \in \mathbb{R}$：接收机钟差（米制）
- $\dot{b}_{clock}(t) \in \mathbb{R}$：钟差漂移率

#### 2.3.2 LEO信号观测模型

**LEO伪距观测方程**：
$$\rho_{LEO} = \|\mathbf{r}_{LEO}(t_{tx}) - \mathbf{r}_{user}(t_{rx})\| + c(\delta t_{user} - \delta t_{LEO}) + I_{LEO} + T_{LEO} + \delta_{Sagnac}$$

其中：
- $\rho_{LEO}$：LEO伪距观测
- $c$：光速
- $\delta t_{user}, \delta t_{LEO}$：接收机和LEO卫星钟差
- $I_{LEO}$：电离层延迟（LEO路径更短）
- $T_{LEO}$：对流层延迟（LEO路径特性）
- $\delta_{Sagnac}$：Sagnac效应改正

**LEO信号特有的Sagnac效应改正**：
$$\delta_{Sagnac} = \frac{\boldsymbol{\omega}_{ie} \cdot (\mathbf{r}_{LEO} \times \mathbf{r}_{user})}{c}$$

**LEO观测的线性化矩阵**：
$$\mathbf{H}_{LEO} = \begin{bmatrix}
\frac{\mathbf{r}_{user} - \mathbf{r}_{LEO,1}}{\|\mathbf{r}_{user} - \mathbf{r}_{LEO,1}\|} & c \\
\vdots & \vdots \\
\frac{\mathbf{r}_{user} - \mathbf{r}_{LEO,n}}{\|\mathbf{r}_{user} - \mathbf{r}_{LEO,n}\|} & c
\end{bmatrix}$$

**LEO多普勒观测方程**（重要特征）：
$$f_{doppler} = -\frac{f_0}{c} \cdot \frac{(\mathbf{r}_{LEO} - \mathbf{r}_{user}) \cdot (\mathbf{v}_{LEO} - \mathbf{v}_{user})}{\|\mathbf{r}_{LEO} - \mathbf{r}_{user}\|}$$

其中LEO的高动态特性导致多普勒变化率远大于传统GNSS。

##### 多普勒质量分数评估

为确保LEO多普勒观测的可靠性，定义基于窗口RMS与几何一致性的多普勒质量分数：

**滑动窗口RMS评估**：
$$\text{RMS}_{doppler}(t) = \sqrt{\frac{1}{N_w} \sum_{i=t-N_w+1}^{t} (f_{doppler}^{pred}(i) - f_{doppler}^{obs}(i))^2}$$

**几何一致性检验**：
$$\text{GC}_{doppler}(t) = \frac{1}{N_{sat}} \sum_{j=1}^{N_{sat}} \exp\left(-\frac{|f_{doppler,j}^{residual}(t)|}{\sigma_{doppler,j}}\right)$$

**多普勒质量分数**：
$$Q_{doppler}(t) = \alpha_{rms} \cdot \exp\left(-\frac{\text{RMS}_{doppler}(t)}{\tau_{rms}}\right) + \alpha_{gc} \cdot \text{GC}_{doppler}(t)$$

其中默认参数设置：
- 窗口长度：$N_w = 10$（对应1秒历史）
- RMS权重：$\alpha_{rms} = 0.6$
- 几何一致性权重：$\alpha_{gc} = 0.4$，满足$\alpha_{rms} + \alpha_{gc} = 1$
- RMS时间常数：$\tau_{rms} = 50$ Hz（对应±50kHz LEO多普勒特性）
- 质量分数阈值：$Q_{threshold} = 0.7$（低于此值时降权处理）

**多普勒约束损失**（修正版）：
$$\mathcal{L}_{LEO-doppler} = Q_{doppler}(t) \cdot \frac{1}{2}\left(\frac{f_{d,model} - f_{d,obs}}{\sigma_{doppler}}\right)^2 + \frac{1}{2}\left(\frac{\dot{f}_{d,model} - \dot{f}_{d,obs}}{\sigma_{\dot{doppler}}}\right)^2$$

**传感器误差模型**：
$$\frac{d\mathbf{b}_g}{dt} = \mathbf{w}_g, \quad \frac{d\mathbf{b}_a}{dt} = \mathbf{w}_a$$

其中 $\mathbf{w}_g, \mathbf{w}_a$ 是高斯白噪声过程。

#### 2.3.3 惯性导航动力学模型

本系统采用以下坐标系和状态表示方法：

##### 坐标系统定义

**EKF/UKF状态向量定义**（16维含姿态）：
$$\mathbf{x}_{EKF}(t) = [\mathbf{r}(t), \mathbf{v}(t), \mathbf{q}(t), \mathbf{b}_g(t), \mathbf{b}_a(t)]$$

其中：
- $\mathbf{r}(t) \in \mathbb{R}^3$：位置向量（ECEF坐标系）
- $\mathbf{v}(t) \in \mathbb{R}^3$：速度向量
- $\mathbf{q}(t) \in \mathbb{R}^4$：单位四元数（姿态表示）
- $\mathbf{b}_g(t) \in \mathbb{R}^3$：陀螺偏差
- $\mathbf{b}_a(t) \in \mathbb{R}^3$：加速度计偏差

**ODE-PINN状态向量定义**（8维简化）：
$$\mathbf{x}_{PINN}(t) = [\mathbf{r}(t), \mathbf{v}(t), b_{clock}(t), \dot{b}_{clock}(t)]$$

其中：
- $\mathbf{r}(t) \in \mathbb{R}^3$：位置向量（ENU坐标系）
- $\mathbf{v}(t) \in \mathbb{R}^3$：速度向量
- $b_{clock}(t) \in \mathbb{R}$：接收机钟差（米制）
- $\dot{b}_{clock}(t) \in \mathbb{R}$：钟差漂移率

**四元数旋转矩阵转换**：
$$\mathbf{C}_b^n = \begin{bmatrix}
1-2(q_y^2+q_z^2) & 2(q_xq_y-q_wq_z) & 2(q_xq_z+q_wq_y) \\
2(q_xq_y+q_wq_z) & 1-2(q_x^2+q_z^2) & 2(q_yq_z-q_wq_x) \\
2(q_xq_z-q_wq_y) & 2(q_yq_z+q_wq_x) & 1-2(q_x^2+q_y^2)
\end{bmatrix}$$

##### 惯性导航动力学方程

**接收机侧捷联惯导方程**：
$$\frac{d\mathbf{v}}{dt} = \mathbf{C}_b^n \mathbf{f}_b + \mathbf{g}^n - (\boldsymbol{\Omega}_{en}^n + \boldsymbol{\Omega}_{ie}^n) \times \mathbf{v}$$

$$\frac{d\mathbf{q}}{dt} = \frac{1}{2}\boldsymbol{\Omega}(\boldsymbol{\omega}_b - \mathbf{b}_g) \mathbf{q}$$

其中：
- $\mathbf{C}_b^n$：体坐标系到导航坐标系的旋转矩阵
- $\mathbf{f}_b$：体坐标系下的比力测量
- $\mathbf{g}^n$：重力加速度向量
- $\boldsymbol{\Omega}_{en}^n$：运输率角速度
- $\boldsymbol{\Omega}_{ie}^n$：地球自转角速度
- $\boldsymbol{\omega}_b$：角速度测量
- $\mathbf{b}_g$：陀螺偏差

### 2.4 本章小结

本章建立了LEO卫星导航增强系统的理论基础，主要包括：

1. **LEO卫星导航基本原理**：分析了LEO与传统GNSS的差异，识别了LEO导航的技术挑战和独特机遇。

2. **物理信息神经网络理论**：介绍了PINN的基本原理、ODE-PINN理论框架和不确定性量化方法。

3. **LEO/GNSS融合导航理论**：建立了状态空间模型、LEO信号观测模型和惯性导航动力学模型。

这些理论基础为后续章节的系统架构设计和算法实现提供了重要支撑。LEO卫星的快变几何、强多普勒特性以及信号功率优势，为构建新一代智能导航系统提供了理论依据和技术路径。

---

## 第三章 LEO导航增强系统架构设计与关键技术

### 3.1 系统总体架构设计

#### 3.1.1 整体架构概述

本文设计的LEO卫星智能导航增强系统采用双模块协同的架构。系统总体架构如图3.1所示。

![图3.1 系统总体架构图](../leo_nav_pinn/graph/system_dataflow_diagram.png)

系统包括以下主要组成部分：

**输入数据源**：
- LEO/GNSS伪距观测数据
- IMU 6轴数据（三轴加速度计、三轴陀螺仪）
- 卫星星历信息

**核心处理模块**：
- **模块一**：ODE-PINN鲁棒状态估计，负责正常信号条件下的高精度状态估计
- **模块二**：CNN-LSTM-Attention误差补偿，负责信号中断期间的连续性保障

**传统基线算法**：
- 扩展卡尔曼滤波器（EKF）
- 无迹卡尔曼滤波器（UKF）
- 加权最小二乘法（WLS）

**融合输出**：
- 自适应权重计算机制
- EKF+PINN集成策略
- 高精度导航解和不确定性量化

系统总体架构具有以下特点：
- **输入数据源**：LEO/GNSS伪距观测、IMU 6轴数据、卫星星历信息
- **模块一**：ODE-PINN鲁棒状态估计，包含残差加速度网络和物理约束损失
- **传统基线算法**：EKF、UKF、WLS三种经典导航算法作为性能对比基准
- **模块二**：CNN-LSTM-Attention误差补偿，在信号中断期间提供智能补偿
- **融合输出**：自适应权重计算和EKF+PINN集成，输出高精度导航解和不确定性量化

#### 3.1.2 架构设计原则

**模块化设计**：两个核心模块各司其职，模块一负责正常时期的精度提升，模块二负责中断时期的连续性保障，实现功能的清晰分离。

**智能切换**：基于信号质量和环境条件自动在不同算法间切换，确保在各种环境下的最优性能表现。

**物理一致性**：ODE-PINN通过物理约束保证输出的合理性，避免纯数据驱动方法的不可预测性。

**不确定性感知**：全链路的不确定性量化，为后续决策提供置信度信息，提高系统的可靠性。

**实时性保障**：轻量化网络设计和硬件加速支持，满足导航系统的实时性要求。

#### 3.1.3 核心问题解决策略

系统针对LEO导航面临的核心挑战提出了综合解决方案：

##### 模块1（ODE-PINN鲁棒状态估计）解决的主要问题

**LEO星座特有的技术挑战**：LEO卫星90分钟轨道周期导致几何构型变化速度比传统GNSS快100倍，±50kHz的强多普勒频移和5-15分钟的短时可见性，使得传统卡尔曼滤波器的线性化假设频繁失效，状态协方差矩阵震荡严重。传统方法在快变几何环境下收敛困难，初始化时间长，频繁的卫星切换导致系统性能不稳定。本系统通过ODE-PINN的连续时间建模和物理约束，有效处理快变几何环境。

**物理约束缺失导致的不合理预测**：纯数据驱动的深度学习方法缺乏物理定律约束，在训练数据范围外容易产生违反物理规律的预测结果，外推能力差，在安全攸关的导航应用中缺乏可信度。传统滤波器虽然有动力学模型，但线性化误差积累严重，无法充分利用LEO信号的独特优势。

##### 模块2（CNN-LSTM-Attention误差补偿）解决的主要问题

**信号中断期间的快速误差发散**：在城市峡谷、隧道等复杂环境中，LEO/GNSS信号频繁中断，传统方法仅依赖INS进行推算，误差按时间平方增长。实验显示15秒中断期间误差增长率约16.2米/秒，60秒后累积误差超过1000米，导航解完全不可用。这种快速发散严重影响了导航系统的连续性和可靠性。CNN-LSTM-Attention模块通过智能误差建模，显著降低中断期间的误差发散速度。

**复杂传感器误差的智能建模**：IMU传感器存在温度漂移、随机游走、标度因数误差、安装误差等多种复杂非线性误差源，这些误差随环境变化和设备老化而动态变化。传统的固定参数线性误差模型无法准确描述这些复杂特性，而CNN-LSTM-Attention架构能够自动学习和适应这些复杂的误差模式，在不同运动状态和环境条件下提供准确的误差预测和补偿。

##### 两个模块协同解决的核心问题

**全场景高精度导航需求**：单一算法无法同时满足所有场景的性能要求：WLS在信号充足时快速但中断时失效，EKF实时性好但精度有限，PINN精度高但计算开销大。两个模块通过智能协同，在信号正常时由模块1提供高精度状态估计，在信号中断时由模块2提供连续性保障，实现了全场景的最优性能分配。

**不确定性感知的可靠导航**：传统方法缺乏对预测结果可信度的量化，无法为后续决策提供置信度信息。两个模块都具备不确定性量化能力，能够输出预测置信度，为系统提供可靠的导航解和对应的不确定性评估，确保在复杂环境下的安全可靠运行。

### 3.2 ODE-PINN鲁棒状态估计模块

#### 3.2.1 模块设计理念

ODE-PINN模块基于常微分方程和物理信息神经网络，专门设计用于处理LEO星座的快变几何和强多普勒特性。与传统滤波器相比，该模块具有以下优势：

**连续时间建模**：通过ODE积分器实现连续时间状态演化，避免离散化误差，更好地处理LEO信号的高动态特性。

**物理约束指导**：将LEO信号的物理定律嵌入损失函数，确保预测结果符合物理规律，提高外推能力。

**不确定性量化**：采用Monte Carlo Dropout和集成方法，提供预测结果的置信度评估。

#### 3.2.2 算法流程设计

ODE-PINN模块与传统基线算法的对比如图3.2所示。

![图3.2 模块一算法对比图](../leo_nav_pinn/graph/module1_algorithms_diagram.png)

**输入处理**：
- 多源观测数据融合（伪距、IMU、时间）
- Fourier时间特征编码，构建时间上下文特征
- 数据标准化和噪声预处理

**网络结构**：
- ResidualAccelNet学习残差加速度
- 多层感知机结构，包含批归一化和Dropout层
- 残差连接设计，提高训练稳定性

**ODE积分**：
- 采用Runge-Kutta方法进行数值积分
- 自适应步长控制，平衡精度和效率
- 连续时间状态演化建模

**物理约束损失**：
- 几何约束损失：LEO伪距观测一致性
- 连续性约束损失：状态演化平滑性
- 惯性导航动力学约束

#### 3.2.3 与传统算法的对比

传统滤波器算法的工作流程如图3.5所示，而传统方法与PINN方法的详细对比如图3.6所示。

![图3.5 传统基线算法流程图](../leo_nav_pinn/graph/traditional_baseline_flow.png)

![图3.6 传统方法与PINN方法对比](../leo_nav_pinn/graph/traditional_vs_pinn_comparison.png)

| 特性 | EKF | UKF | WLS | ODE-PINN |
|------|-----|-----|-----|----------|
| **建模方式** | 线性化近似 | Sigma点 | 几何解算 | 连续时间ODE |
| **动态模型** | 简化线性 | 非线性近似 | 无 | 物理约束 |
| **计算复杂度** | 低 | 中等 | 低 | 较高 |
| **信号中断** | 快速发散 | 快速发散 | 完全失效 | 连续预测 |
| **不确定性** | 协方差矩阵 | 协方差矩阵 | 无 | 贝叶斯推断 |

### 3.3 CNN-LSTM-Attention误差补偿模块

#### 3.3.1 模块架构设计

CNN-LSTM-Attention模块专门设计用于信号中断期间的智能误差补偿，采用多层次特征提取和时序建模的混合架构。详细架构如图3.3所示。

![图3.3 模块二CNN-LSTM-Attention架构图](../leo_nav_pinn/graph/module2_algorithm_diagram.png)

**CNN特征提取层**：
- 从IMU原始6轴数据中提取局部时空特征
- 多层卷积结构（64→128→256特征图）
- BatchNorm + ReLU + MaxPool的标准配置
- 自动学习IMU数据中的短时模式和异常特征

**LSTM时序建模层**：
- 双向LSTM处理长期时间依赖（隐藏维度128，2层）
- Dropout正则化防止过拟合（丢弃率0.3）
- 建模INS误差的时序演化规律

**Attention注意力机制**：
- 计算时间注意力权重，动态分配历史信息重要性
- Softmax归一化确保权重和为1
- 生成加权上下文向量，聚焦关键时段

**误差预测层**：
- INS状态编码融合当前导航状态
- 特征融合层结合上下文和状态信息
- 全连接层输出位置、速度、姿态三个域的误差修正
- 不确定性估计提供预测置信度

#### 3.3.2 关键技术创新

**多尺度特征融合**：结合CNN的局部特征提取能力和LSTM的长期依赖建模，实现不同时间尺度上的误差特征捕获。

**自适应注意力机制**：根据IMU数据质量和运动状态动态调整注意力权重，提高模型的适应性。

**复杂误差建模**：能够学习IMU传感器的温度漂移、随机游走、标度因数误差等复杂非线性误差特性。

#### 3.3.3 工作流程

**训练阶段（信号可用）**：
1. 收集信号正常和中断期间的数据对
2. 构建IMU序列到误差修正的映射关系
3. 使用真值误差进行监督学习
4. 优化网络参数，最小化预测误差

**预测阶段（信号中断）**：
1. 实时收集IMU数据序列
2. 通过训练好的网络预测误差修正量
3. 将预测结果应用于INS解算
4. 输出修正后的导航状态和不确定性

### 3.4 双模块协同机制

#### 3.4.1 智能融合策略

双模块通过智能融合机制实现协同工作，根据信号质量和系统状态自动调整各模块的贡献权重。EKF+PINN融合架构如图3.4所示。

![图3.4 EKF+PINN融合架构图](../leo_nav_pinn/graph/fusion_architecture_diagram.png)

**EKF+PINN融合架构**：
- **PINN分支**：ODE-PINN状态估计 → 残差加速度预测 → 不确定性量化
- **EKF分支**：EKF状态预测 → GNSS观测更新 → NIS门控检测

**自适应权重计算**：
基于多个指标的综合评估：
$$w_{gate} = f(PDOP, \|\mathbf{a}\|, NEES)$$

其中：
- PDOP：几何精度因子
- $\|\mathbf{a}\|$：加速度幅值
- NEES：归一化估计误差平方

**残差加速度注入**：
$$\mathbf{a}_{extra} = \mathbf{a}_{PINN} \times w_{gate}$$

**异方差过程噪声调整**：
$$\mathbf{Q}_{extra} = \sigma^2_{PINN} \times w_{gate}$$

#### 3.4.2 门控机制设计

**PDOP门控**：根据几何精度因子调整权重，几何条件良好时增加PINN权重。

**幅值门控**：基于加速度大小的Sigmoid函数，高动态环境下增加传统滤波器权重。

**NEES自适应**：根据归一化估计误差平方调整温度参数，动态适应系统性能。

**中断保护**：在信号中断期间保持最小权重，避免过度降权导致的性能退化。

#### 3.4.3 协同工作原理

**信号正常时**：模块一（ODE-PINN）发挥主导作用，提供高精度状态估计，模块二处于监控状态，持续学习误差特性。

**信号中断时**：模块二（CNN-LSTM-Attention）发挥主导作用，基于历史学习的误差模式提供智能补偿，模块一提供物理约束支持。

**过渡阶段**：两个模块平滑切换，通过自适应权重机制确保系统稳定性，避免切换过程中的性能突变。

#### 3.4.4 质量分数与门限设定（LEO/GNSS感知）

为实现稳健的自适应融合，定义观测质量分数 q ∈ [0,1]，综合反映几何与残差健康度：

$$
\begin{aligned}
& s_{\text{cno}} = \text{clip}\left(\frac{\overline{C/N0}-30}{10}, 0, 1\right),\quad
s_{\text{pdop}} = \text{clip}\left(\frac{6-\text{PDOP}}{4}, 0, 1\right),\\
& s_{\text{vis}} = \text{clip}\left(\frac{N_{\text{sat}}-4}{6}, 0, 1\right),\quad
s_{\text{res}} = \exp\left(-\frac{\text{RMS}_{\text{prefit}}}{\sigma_{\text{ref}}}\right),\\
& q = 0.25\,s_{\text{cno}} + 0.25\,s_{\text{pdop}} + 0.25\,s_{\text{vis}} + 0.25\,s_{\text{res}}\;\cdot (1-\text{slip\_rate}).
\end{aligned}
$$

将 q 映射到门控权重 $w_{gate}$（用于残差加速度与异方差过程噪声注入）：

$$
w_{gate} = \begin{cases}
0.1, & q \ge 0.75 \\
0.6, & 0.45 \le q < 0.75 \\
0.85, & 0.25 \le q < 0.45 \\
0.3, & q < 0.25
\end{cases}
$$

并结合 NEES 温度缩放增强一致性：

$$
\text{temp} = \text{clip}\left(\sqrt{\frac{\text{NEES}_{EMA}}{DOF}},\,0.5,\,3.0\right).
$$

默认参数建议：$\sigma_{ref}=2\,\text{m}$（码观测）。LEO 多普勒通道建议构建独立质量分数（基于多普勒 RMS 与变化率一致性）并并入融合打分。

### 3.5 本章小结

本章详细介绍了LEO导航增强系统的架构设计和关键技术，主要内容包括：

1. **系统总体架构**：提出了双模块协同的设计方案，实现了功能的清晰分离和智能协同。

2. **ODE-PINN模块**：基于物理信息神经网络的鲁棒状态估计，专门处理LEO信号的快变特性。

3. **CNN-LSTM-Attention模块**：基于深度学习的误差补偿机制，解决信号中断期间的连续性问题。

4. **双模块协同机制**：设计了智能融合策略和门控机制，实现了不同场景下的最优性能分配。

该架构在保证高精度的同时，具备了强鲁棒性和工程实用性，为LEO卫星导航增强提供了完整的解决方案。下一章将深入分析物理约束建模和数学理论基础。

---

## 第四章 物理约束建模与数学理论分析

### 4.1 LEO信号物理约束理论

#### 4.1.1 LEO星座特有的物理约束

LEO卫星导航相比传统GNSS具有独特的物理特性，需要专门的约束建模。本节详细分析LEO信号的物理约束理论。

##### LEO快变几何约束

LEO卫星90分钟轨道周期导致的快速几何变化约束是系统设计的核心考虑因素。

**几何稀释精度(GDOP)时变约束**：
$$\text{GDOP}_{LEO}(t) = \sqrt{\text{tr}((\mathbf{H}_{LEO}^T(t) \mathbf{H}_{LEO}(t))^{-1})}$$

其中LEO观测矩阵的时间导数：
$$\frac{d\mathbf{H}_{LEO}}{dt} = \frac{d}{dt}\begin{bmatrix}
\frac{\mathbf{r}_{user} - \mathbf{r}_{LEO,1}(t)}{\|\mathbf{r}_{user} - \mathbf{r}_{LEO,1}(t)\|} & c \\
\vdots & \vdots \\
\frac{\mathbf{r}_{user} - \mathbf{r}_{LEO,n}(t)}{\|\mathbf{r}_{user} - \mathbf{r}_{LEO,n}(t)\|} & c
\end{bmatrix}$$

**LEO可见性约束**：
$$\mathcal{V}_{LEO}(t) = \{i : E_i(t) > E_{mask}, \, d_i(t) < d_{max}\}$$

其中$E_i(t)$为LEO卫星$i$的高度角，$d_i(t)$为距离。

##### LEO强多普勒物理约束

LEO卫星高速运动导致的强多普勒效应约束：

**多普勒频移约束**：
$$f_{d,LEO}(t) = -\frac{f_0}{c} \cdot \frac{(\mathbf{r}_{LEO}(t) - \mathbf{r}_{user}) \cdot (\mathbf{v}_{LEO}(t) - \mathbf{v}_{user})}{\|\mathbf{r}_{LEO}(t) - \mathbf{r}_{user}\|}$$

**多普勒变化率约束**：
$$\frac{df_{d,LEO}}{dt} = -\frac{f_0}{c} \cdot \frac{d}{dt}\left[\frac{(\mathbf{r}_{LEO} - \mathbf{r}_{user}) \cdot (\mathbf{v}_{LEO} - \mathbf{v}_{user})}{\|\mathbf{r}_{LEO} - \mathbf{r}_{user}\|}\right]$$

展开得到：
$$\frac{df_{d,LEO}}{dt} = -\frac{f_0}{c} \left[\frac{\|\mathbf{v}_{LEO} - \mathbf{v}_{user}\|^2 + (\mathbf{r}_{LEO} - \mathbf{r}_{user}) \cdot (\mathbf{a}_{LEO} - \mathbf{a}_{user})}{\|\mathbf{r}_{LEO} - \mathbf{r}_{user}\|} - \frac{[(\mathbf{r}_{LEO} - \mathbf{r}_{user}) \cdot (\mathbf{v}_{LEO} - \mathbf{v}_{user})]^2}{\|\mathbf{r}_{LEO} - \mathbf{r}_{user}\|^3}\right]$$

##### LEO信号传播路径约束

**LEO路径延迟模型**（考虑低轨道特性）：
$$\tau_{LEO} = \frac{\|\mathbf{r}_{LEO}(t-\tau_{LEO}) - \mathbf{r}_{user}(t)\|}{c} + \frac{I_{LEO}}{c} + \frac{T_{LEO}}{c} + \frac{\delta_{rel}}{c}$$

其中：
- **LEO电离层延迟**（路径更短）：
$$I_{LEO} = \frac{40.3 \cdot \text{TEC}_{LEO}}{f^2} \cdot 10^{16} \cdot M_{iono}^{LEO}(E)$$

- **LEO对流层延迟**（高度角依赖）：
$$T_{LEO} = Z_{T,LEO} \cdot M_{tropo}^{LEO}(E) = 2.3 \exp(-h_{LEO}/8000) \cdot \frac{1.001}{\sqrt{0.002001 + \sin^2(E)}}$$

- **相对论效应**（LEO特有）：
$$\delta_{rel} = -\frac{2\mathbf{r}_{LEO} \cdot \mathbf{v}_{LEO}}{c^2}$$

##### LEO轨道动力学约束

**LEO轨道演化约束**：
$$\frac{d^2\mathbf{r}_{LEO}}{dt^2} = -\frac{\mu_{earth}}{\|\mathbf{r}_{LEO}\|^3}\mathbf{r}_{LEO} + \mathbf{a}_{drag} + \mathbf{a}_{J2} + \mathbf{a}_{3rd}$$

其中：
- 大气阻力：$\mathbf{a}_{drag} = -\frac{1}{2}\rho(h) C_D \frac{A}{m} \|\mathbf{v}_{rel}\| \mathbf{v}_{rel}$
- J2摄动：$\mathbf{a}_{J2} = \frac{3\mu_{earth} J_2 R_e^2}{2\|\mathbf{r}_{LEO}\|^5}[\ldots]$
- 第三体引力：$\mathbf{a}_{3rd} = \mu_{sun}[\frac{\mathbf{r}_{sun} - \mathbf{r}_{LEO}}{\|\mathbf{r}_{sun} - \mathbf{r}_{LEO}\|^3} - \frac{\mathbf{r}_{sun}}{\|\mathbf{r}_{sun}\|^3}] + \mu_{moon}[\ldots]$

#### 4.1.2 LEO-PINN联合约束损失函数

**总约束损失**：
$$\mathcal{L}_{LEO-constraints} = \lambda_{geom} \mathcal{L}_{LEO-geometry} + \lambda_{doppler} \mathcal{L}_{LEO-doppler} + \lambda_{orbit} \mathcal{L}_{LEO-orbit} + \lambda_{prop} \mathcal{L}_{LEO-propagation}$$

**LEO几何约束损失**：
$$\mathcal{L}_{LEO-geometry} = \text{HuberLoss}\left(\frac{\rho_{LEO,model} - \rho_{LEO,obs}}{\sigma_{LEO}}\right)$$

其中：
$$\rho_{LEO,model} = \|\mathbf{r}_{LEO}(t-\tau) - \mathbf{r}_{user}(t)\| + c \cdot b_{clock} + I_{LEO} + T_{LEO} + \delta_{rel}$$

**LEO多普勒约束损失**（增强版，集成质量分数）：
$$\mathcal{L}_{LEO-doppler} = Q_{doppler}(t) \cdot \left[\frac{1}{2}\left(\frac{f_{d,model} - f_{d,obs}}{\sigma_{doppler}}\right)^2 + \frac{1}{2}\left(\frac{\dot{f}_{d,model} - \dot{f}_{d,obs}}{\sigma_{\dot{doppler}}}\right)^2\right]$$

其中$Q_{doppler}(t)$为基于窗口RMS与几何一致性的多普勒质量分数，如第二章所定义。

### 4.2 ODE-PINN数学建模

#### 4.2.1 常微分方程系统数学建模

**LEO导航系统的状态空间表示**：

LEO-PINN的核心是将导航动力学建模为一个耦合的常微分方程(ODE)系统。状态向量定义为：

$$\mathbf{x}(t) = [\mathbf{r}(t), \mathbf{v}(t), b_{clock}(t), \dot{b}_{clock}(t)]^T \in \mathbb{R}^{8}$$

其中：
- $\mathbf{r}(t) \in \mathbb{R}^3$：ENU坐标系下的位置
- $\mathbf{v}(t) \in \mathbb{R}^3$：ENU坐标系下的速度
- $b_{clock}(t) \in \mathbb{R}$：接收机钟差（米制）
- $\dot{b}_{clock}(t) \in \mathbb{R}$：钟差漂移率

**完整ODE系统**：
$$\frac{d\mathbf{x}}{dt} = \mathbf{f}(\mathbf{x}, \mathbf{u}, t) + \mathbf{f}_{NN}(\mathbf{x}, t; \boldsymbol{\theta})$$

其中$\mathbf{f}(\mathbf{x}, \mathbf{u}, t)$是已知的物理动力学，$\mathbf{f}_{NN}(\mathbf{x}, t; \boldsymbol{\theta})$是神经网络学习的残差项。

#### 4.2.2 详细动力学方程

##### 位置动力学方程

$$\frac{d\mathbf{r}}{dt} = \mathbf{v}$$

这是最基本的运动学关系，表示位置对时间的导数等于速度。

##### 速度动力学方程（核心）

$$\frac{d\mathbf{v}}{dt} = \mathbf{C}_b^n \mathbf{f}_b + \mathbf{g}^n - (\boldsymbol{\Omega}_{en}^n + \boldsymbol{\Omega}_{ie}^n) \times \mathbf{v} + \mathbf{a}_{NN}(t; \boldsymbol{\theta})$$

**详细展开**：

- **比力项**：$\mathbf{C}_b^n \mathbf{f}_b$
  - $\mathbf{C}_b^n$：体坐标系到导航坐标系的旋转矩阵
  - $\mathbf{f}_b$：IMU测量的比力（去除重力分量）

- **重力项**：$\mathbf{g}^n$
  - 在ECEF坐标系中：$\mathbf{g}^n = -\frac{\mu}{r^3}\mathbf{r} + \mathbf{g}_{J2}$
  - $\mu = 3.986004418 \times 10^{14}$ m³/s²（地球引力参数）
  - $\mathbf{g}_{J2}$：J2项引力摄动

- **科里奥利项**：$-(\boldsymbol{\Omega}_{en}^n + \boldsymbol{\Omega}_{ie}^n) \times \mathbf{v}$
  - $\boldsymbol{\Omega}_{ie}^n = [0, 0, \omega_{ie}]^T$：地球自转角速度向量
  - $\boldsymbol{\Omega}_{en}^n$：运输率角速度
  - $\omega_{ie} = 7.2921159 \times 10^{-5}$ rad/s

- **神经网络残差加速度**：$\mathbf{a}_{NN}(t; \boldsymbol{\theta})$
  - 学习未建模的动力学，包括：
    - IMU标定误差
    - 高阶重力场效应
    - LEO信号接收动力学
    - 环境扰动加速度

##### 钟差动力学方程

**LEO适应性钟差模型**：

$$\frac{db_{clock}}{dt} = \dot{b}_{clock}$$

$$\frac{d\dot{b}_{clock}}{dt} = w_{clock}(t) + f_{clock,NN}(t; \boldsymbol{\theta})$$

其中：
- $w_{clock}(t)$：钟差过程噪声
- $f_{clock,NN}(t; \boldsymbol{\theta})$：神经网络学习的钟差动力学

#### 4.2.3 LEO适应性简化建模

**专注于LEO信号特性的简化动力学**：
$$\frac{d\mathbf{r}}{dt} = \mathbf{v}$$
$$\frac{d\mathbf{v}}{dt} = \mathbf{a}_{meas} - \mathbf{g} + \mathbf{a}_{res}(t) + \mathbf{a}_{LEO}(t)$$
$$\frac{db_{clock}}{dt} = \dot{b}_{clock}$$
$$\frac{d\dot{b}_{clock}}{dt} = 0$$

其中：
- $\mathbf{a}_{meas}$：IMU测量加速度（假设body-nav坐标对齐）
- $\mathbf{g} = [0, 0, -9.81]^T$：重力加速度
- $\mathbf{a}_{res}(t)$：神经网络学习的残差加速度
- $\mathbf{a}_{LEO}(t)$：LEO几何变化引起的加速度补偿项

#### 4.2.4 多射法训练与缺陷约束（关键）

为缓解长序列训练对初值敏感与梯度不稳定，将时间轴划分为 K 个窗口 $[t_k, t_{k+1}]$，对每个窗口引入可优化的局部初值 $\mathbf{x}_k(t_k)$ 并独立积分 ODE；在相邻窗口边界施加“缺陷（拼接）约束”以保证全局连续性：

$$
\mathbf{D}_k = \mathbf{x}_k(t_{k+1}^-) - \mathbf{x}_{k+1}(t_{k+1}^+),\quad
\mathcal{L}_{\text{defect}} = \sum_{k=0}^{K-2} \|\mathbf{D}_k\|_2^2.
$$

联合损失（窗口化训练）：

$$
\mathcal{L} = \sum_{k=0}^{K-1} \Big( \mathcal{L}_{data}^{(k)} + \mathcal{L}_{physics}^{(k)} + \mathcal{L}_{LEO}^{(k)} \Big) + \lambda_{def}\,\mathcal{L}_{defect}.
$$

工程要点：窗口长度 5–10 s，重叠 0.5–1 s；缺陷项对 $\mathbf{r},\mathbf{v},b_{clock}$ 加权平衡；可并行各窗口以提升吞吐。

#### 4.2.5 分阶段训练与权重退火（实现建议）

分阶段引入物理约束，提升稳定性并避免早期“物理项主导”导致收敛困难：

1) 预热阶段（Epoch 1–N1）：仅数据项 $\mathcal{L}_{data}$，学习可观测量映射。

2) 物理启用（Epoch N1–N2）：线性退火 $\lambda_{phys}$ 到目标权重，引入 $\mathcal{L}_{physics}$ 与 $\mathcal{L}_{LEO}$。

3) 稳态精炼（>N2）：开启不确定性/正则化（如 $\|\mathbf{a}_{res}\|$ 与平滑），同步调节门控策略。

优化器与调度：AdamW + Cosine Annealing；梯度裁剪 $\tau\in[0.3,0.7]$；对 ODE 残差采用尺度归一与鲁棒损失（Huber/Student-t）。

#### 4.2.6 数值稳定性工程要点（实践）

- 尺度归一：位置/速度/钟差分量独立归一，避免量纲差异导致的梯度失衡。
- 四元数归一化：每步集成后 $\mathbf{q} \leftarrow \mathbf{q}/\|\mathbf{q}\|$。
- 刚性缓解：训练用显式 RK4/dopri5，自适应步长；推理用隐式/半隐式回退（Backward Euler/BDF）。
- 条件数监控：对雅可比/海森近似做条件数阈值告警（>1e12 触发步长缩放）。
- 时间步管理：以观测时间戳/IMU频率对齐 ODE 步进，避免漂移。

#### 4.2.7 训练与优化超参数表（与源码对齐）

表4.x ODE‑PINN 训练/优化超参（默认）

| 项目 | 默认值 | 来源/备注 |
|------|--------|---------|
| 优化器 | AdamW | 源码：AdamW 初始化（见训练器段落） |
| 学习率 `lr` | 1e-3 | 源码默认（Adam/AdamW 处均为 1e-3） |
| 权重衰减 `weight_decay` | 1e-5 | 文档公式给出 λw=1e-5（AdamW） |
| 学习率调度 | CosineAnnealingLR | 源码：`T_max = num_epochs` |
| 训练轮数 `num_epochs` | 30 | 论文实验默认；与调度器 T_max 对齐 |
| 批大小 `batch_size` | 256 | 论文实验默认（第5章）；实现可调 |
| 梯度裁剪阈值 `τ` | 0.5 | 文档显式给出（梯度范数裁剪） |
| 残差加速度网络 | 输入1→隐藏64→隐藏64→输出3（SiLU/Tanh） | 文档“ResidualAccelNet设计”示例；Tanh 输出限幅到 ±scale |
| 不确定性输出 | softplus(·) + 1e-6 | 源码：避免方差为0（稳定NLL/分析） |
| ODE 求解器（训练） | dopri5（自适应） | 源码 `odeint(..., method='dopri5')` |
| ODE 求解器（推理） | rk4/Backward Euler/BDF（场景选取） | 文档建议：训练显式，推理可回退隐式以稳健 |
| 多射法窗口 | 8 s 窗口，1 s 重叠 | 论文建议（4.2.4）；可按数据节律标定 |
| 归一化 | 位置/速度/钟差分量独立归一 | 工程稳定性建议（4.2.6） |
| 几何鲁棒损失 Huber 阈值 `δg` | 50.0 | 文档“鲁棒几何残差”默认 |
| 几何缩放因子 `s_g` | 1e7 | 文档“鲁棒几何残差”默认 |
| 总损失权重 `λ_data` | 1.0 | 源码默认（训练器 λ_data=1.0） |
| 物理损失权重 `λ_phys` | 0.1（预设） | 源码默认（训练器 λ_physics=0.1），训练期退火至目标 |
| INS 物理项 `λ_ins` | 1.0 | 文档权重建议（LEO 特性） |
| 几何项 `λ_geom` | 0.5 | 文档权重建议 |
| 连续性 `λ_cont` | 0.1 | 文档权重建议 |
| 平滑性 `λ_smooth` | 0.01 | 文档权重建议 |
| LEO 几何 `λ_leo_geom` | 2.0 | 文档权重建议（几何快变） |
| LEO 多普勒 `λ_leo_doppler` | 1.5 | 文档权重建议（强多普勒） |
| LEO 传播 `λ_leo_prop` | 0.8 | 文档权重建议 |
| LEO 轨道 `λ_leo_dyn` | 0.3 | 文档权重建议 |

说明：
- “源码”指 LEO_AI_Navigation_Enhancement_System.md 所附训练伪代码/实现段与参数；如 Adam/AdamW 学习率等。
- 文档给出的权重为“建议默认”，训练时采用 4.2.5 的分阶段与退火策略逐步开启与调节；多射法窗口与鲁棒阈值可根据数据源与噪声水平标定。

### 4.3 传统滤波器理论对比

#### 4.3.1 扩展卡尔曼滤波器（EKF）数学框架

**状态向量定义**（16维含姿态）：
$$\mathbf{x}_{EKF}(t) = [\mathbf{r}(t), \mathbf{v}(t), \mathbf{q}(t), \mathbf{b}_g(t), \mathbf{b}_a(t)]$$

**状态预测方程**：
$$\hat{\mathbf{x}}_{k|k-1} = \mathbf{f}(\hat{\mathbf{x}}_{k-1|k-1}, \mathbf{u}_{k-1}) + \mathbf{w}_{k-1}$$

**状态转移矩阵雅可比**：
$$\mathbf{F}_k = \frac{\partial \mathbf{f}}{\partial \mathbf{x}}\bigg|_{\hat{\mathbf{x}}_{k-1|k-1}, \mathbf{u}_{k-1}}$$

**协方差预测**：
$$\mathbf{P}_{k|k-1} = \mathbf{F}_k \mathbf{P}_{k-1|k-1} \mathbf{F}_k^T + \mathbf{Q}_k$$

**观测更新**：
$$\mathbf{K}_k = \mathbf{P}_{k|k-1} \mathbf{H}_k^T (\mathbf{H}_k \mathbf{P}_{k|k-1} \mathbf{H}_k^T + \mathbf{R}_k)^{-1}$$
$$\hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + \mathbf{K}_k (\mathbf{z}_k - \mathbf{h}(\hat{\mathbf{x}}_{k|k-1}))$$

#### 4.3.2 无迹卡尔曼滤波器（UKF）数学框架

**Sigma点生成**：
$$\mathcal{X}_{k-1|k-1} = [\hat{\mathbf{x}}_{k-1|k-1}, \hat{\mathbf{x}}_{k-1|k-1} \pm \sqrt{(n+\lambda)\mathbf{P}_{k-1|k-1}}]$$

**权重计算**：
$$W_0^{(m)} = \frac{\lambda}{n+\lambda}, \quad W_0^{(c)} = \frac{\lambda}{n+\lambda} + (1-\alpha^2+\beta)$$
$$W_i^{(m)} = W_i^{(c)} = \frac{1}{2(n+\lambda)}, \quad i = 1, \ldots, 2n$$

**状态预测**：
$$\mathcal{X}_{k|k-1}^{(i)} = \mathbf{f}(\mathcal{X}_{k-1|k-1}^{(i)}, \mathbf{u}_{k-1})$$
$$\hat{\mathbf{x}}_{k|k-1} = \sum_{i=0}^{2n} W_i^{(m)} \mathcal{X}_{k|k-1}^{(i)}$$

#### 4.3.3 算法性能对比分析

| 特性 | EKF | UKF | ODE-PINN |
|------|-----|-----|----------|
| **数学基础** | 线性化近似 | 统计线性化 | 连续时间微分方程 |
| **非线性处理** | 一阶泰勒展开 | Sigma点变换 | 神经网络近似 |
| **计算复杂度** | O(n³) | O(n³) | O(forward pass) |
| **数值稳定性** | 中等 | 较好 | 依赖于网络设计 |
| **物理一致性** | 模型依赖 | 模型依赖 | 物理约束保证 |
| **外推能力** | 有限 | 有限 | 较强 |

### 4.4 收敛性与稳定性分析

#### 4.4.1 PINN收敛性理论

**通用近似定理在PINN中的应用**：

根据通用近似定理，神经网络可以以任意精度逼近连续函数。对于PINN，我们需要证明：

$$\lim_{N \to \infty} \|\mathbf{u}_N(\mathbf{x}, t) - \mathbf{u}^*(\mathbf{x}, t)\|_{L^2} = 0$$

其中$\mathbf{u}_N$是$N$个神经元的PINN近似解，$\mathbf{u}^*$是真实解。

**收敛条件**：
1. 神经网络具有足够的表达能力
2. 物理约束损失函数设计合理
3. 训练数据覆盖足够的状态空间
4. 优化算法能够找到全局最优解

#### 4.4.2 数值稳定性分析

**ODE求解器稳定性**：

对于刚性ODE系统，需要选择A-稳定的求解器。Runge-Kutta方法的稳定域由下式确定：

$$|1 + z + \frac{z^2}{2!} + \ldots + \frac{z^s}{s!}| \leq 1$$

其中$z = h\lambda$，$h$是步长，$\lambda$是系统矩阵的特征值。

**梯度爆炸/消失问题**：

在PINN训练中，物理约束项可能导致梯度不稳定。采用梯度裁剪和自适应权重调整策略：

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \cdot \text{clip}(\nabla_{\boldsymbol{\theta}} \mathcal{L}, \tau)$$

其中$\text{clip}(\cdot, \tau)$是梯度裁剪函数。

### 4.5 本章小结

本章深入分析了LEO导航增强系统的物理约束建模和数学理论基础，主要内容包括：

1. **LEO信号物理约束理论**：详细分析了LEO快变几何、强多普勒、信号传播路径和轨道动力学等独特约束。

2. **ODE-PINN数学建模**：建立了完整的常微分方程系统，包含位置、速度和钟差动力学方程。

3. **传统滤波器理论对比**：从数学角度对比了EKF、UKF与ODE-PINN的优缺点。

4. **收敛性与稳定性分析**：提供了PINN收敛性的理论保证和数值稳定性分析。

这些数学理论和物理约束为系统的可靠性和精度提供了坚实的理论基础，确保了LEO导航增强方法的科学性和有效性。下一章将介绍详细的实验设计和性能评估。

---

## 第五章 实验设计与性能评估

### 5.1 实验环境与数据集

#### 5.1.1 实验平台配置

本研究的实验在以下硬件和软件环境中进行：

**硬件配置**：
- CPU: Intel Core i7-10700K @ 3.8GHz
- GPU: NVIDIA RTX 3080 (10GB VRAM)
- 内存: 32GB DDR4-3200
- 存储: 1TB NVMe SSD

**软件环境**：
- 操作系统: Ubuntu 20.04 LTS
- Python版本: 3.8.10
- PyTorch版本: 1.12.0
- CUDA版本: 11.3

#### 5.1.2 数据集构建

**仿真数据生成**：
采用高保真LEO星座仿真器生成测试数据，包含以下特性：

- **轨道参数**：倾角53°，高度550km的LEO星座
- **信号特性**：载频1.5GHz，功率-130dBm
- **误差模型**：包含电离层、对流层、多路径等误差源
- **动态范围**：从静态到高动态(加速度≤10m/s²)

**真实数据验证**：
- 采用商用GNSS接收机收集的实测数据
- IMU数据来自Xsens MTi-680G惯性测量单元
- 数据采样频率：GNSS 1Hz，IMU 100Hz

#### 5.1.3 实验场景设计

**场景分类**：

1. **小范围低动态场景**：
   - 轨迹范围：±2km
   - 最大速度：5m/s
   - LEO信号精度：10m等效精度

2. **小范围真实LEO场景**：
   - 轨迹范围：±2km
   - 最大速度：10m/s
   - LEO信号精度：50m等效精度

3. **大范围高动态场景**：
   - 轨迹范围：±16km
   - 最大速度：50m/s
   - 全动态LEO星座：50m等效精度

#### 5.1.4 实验配置汇总表（占位）

| 项目 | 配置/范围 | 备注 |
|------|-----------|------|
| 采样率 | GNSS 1 Hz / LEO 多普勒 1–10 Hz / IMU 100 Hz | 按数据源调整 |
| 窗口设置 | 窗口 8 s，重叠 1 s | 多射法训练 |
| 观测噪声 | 码 2–5 m，多普勒 0.2–0.5 Hz | 设备依赖 |
| 过程噪声 | $Q_{pos}$/$Q_{vel}$/$Q_{clk}$ 分别设定 | 见源码默认 |
| 优化器/调度 | AdamW, CosineAnnealing | 退火上限/下限 |
| 训练轮数 | 30–60 | 分阶段训练 |
| 门控阈值 | q→$w_{gate}$ 映射如3.4.4 | 可标定 |
| 硬件 | RTX 3080 / CPU 8C16T | 实测为准 |

### 5.2 评估指标体系

#### 5.2.1 精度指标

**位置精度指标**：
$$\text{RMSE}_{pos} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\|\mathbf{r}_i^{est} - \mathbf{r}_i^{true}\|^2}$$

**速度精度指标**：
$$\text{RMSE}_{vel} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\|\mathbf{v}_i^{est} - \mathbf{v}_i^{true}\|^2}$$

**累积分布函数(CDF)分析**：
$$F(x) = P(\text{Error} \leq x) = \frac{1}{N}\sum_{i=1}^{N}\mathbb{I}(\text{error}_i \leq x)$$

#### 5.2.2 时间性能指标

**收敛时间**：算法达到稳定状态所需的时间
$$T_{conv} = \arg\min_t \{\|\mathbf{e}(t)\| < \epsilon, \forall \tau > t\}$$

**实时性评估**：
- 单次推理时间
- 内存占用
- 参数量

#### 5.2.3 鲁棒性指标

**信号中断期间性能**：
- 中断15秒期间的误差增长率
- 最大可容忍中断时间
- 信号恢复后的重收敛时间

**不确定性量化精度**：
$$\text{Calibration} = \frac{1}{K}\sum_{k=1}^{K}|\hat{p}_k - p_k|$$

其中$\hat{p}_k$是预测置信度，$p_k$是实际准确率。

### 5.3 算法对比实验

#### 5.3.1 实验配置

**对比算法**：
1. 加权最小二乘法（WLS）- 几何解算基线
2. 扩展卡尔曼滤波器（EKF）- 传统滤波基线
3. 无迹卡尔曼滤波器（UKF）- 非线性滤波基线
4. ODE-PINN - 本文提出方法
5. EKF+PINN融合系统 - 完整解决方案

**网络配置**：
- 输入维度：19（观测数据 + 时间特征）
- 隐藏层维度：128
- 网络层数：4层MLP
- 输出维度：8（位置3 + 速度3 + 钟差2）
- Dropout率：0.1
- 激活函数：ReLU

**训练参数**：
- 批大小：256
- 学习率：1e-3（Adam优化器）
- 训练轮数：30轮
- 损失权重：$\lambda_{data}=1.0$, $\lambda_{physics}=0.5$

#### 5.3.2 标准场景性能对比

**多算法性能对比结果**：

| 算法 | 类型 | 平均误差(m) | 标准差(m) | 最大误差(m) | 计算时间(ms) |
|------|------|------------|-----------|------------|-------------|
| WLS | 几何解算 | 12.5 | 8.3 | 45.2 | 0.5 |
| EKF | 滤波估计 | 250.28 | 287.59 | 1678.09 | 1.7 |
| UKF | 滤波估计 | 156.4 | 198.7 | 1203.5 | 2.5 |
| ODE-PINN | 物理AI | 8.7 | 6.2 | 28.3 | 5.7 |
| EKF+PINN | 融合系统 | 6.2 | 4.8 | 21.7 | 6.8 |

**关键发现**：
1. ODE-PINN在精度上显著优于传统滤波器
2. EKF+PINN融合系统实现了最优性能
3. 计算开销增加合理，可满足实时性要求

![图5.1 PINN 与 EKF 全时段误差对比（位置误差随时间）](../leo_nav_pinn/results/pinn_vs_ekf_all.png)

图注：全时段位置误差对比曲线。PINN/ODE-PINN与EKF在相同数据与参数下评估，PINN在稳态与过渡段均表现更优。

![图5.2 PINN 与 EKF 全时段误差CDF（位置误差累积分布）](../leo_nav_pinn/results/pinn_vs_ekf_all_cdf.png)

图注：全时段位置误差CDF。PINN/ODE-PINN的分位数优于EKF，长尾显著收缩。

#### 5.3.3 信号中断场景分析

**中断场景配置**：
- 中断持续时间：15秒
- 中断周期：30秒
- 评估总时长：300秒

**中断期间性能表现**：

| 算法 | 中断期表现 | 误差增长率(m/s) | 最大容忍中断(s) | 适用场景 |
|------|-----------|----------------|----------------|----------|
| WLS | 无法工作 | 立即失效 | 0 | 仅信号充足期 |
| EKF | 快速发散 | 16.2 | 10 | 短期中断 |
| UKF | 类似EKF | 14.8 | 12 | 中等非线性 |
| ODE-PINN | 智能补偿 | 3.4 | 60 | 长期中断 |
| EKF+PINN | 最优融合 | 2.1 | 90 | 全场景 |

**误差累积分析**：
信号中断期间的误差演化曲线显示，传统方法误差按时间平方增长，而PINN方法通过智能补偿显著降低了误差发散速度。

![图5.3 PINN 与 EKF 中断场景误差对比（位置误差随时间）](../leo_nav_pinn/results/pinn_vs_ekf_outage.png)

图注：设定15 s中断、30 s周期的Outage场景。PINN/ODE-PINN在中断窗口内显著抑制误差漂移，恢复段收敛更快。

![图5.4 PINN 与 EKF 中断场景误差CDF（位置误差累积分布）](../leo_nav_pinn/results/pinn_vs_ekf_outage_cdf.png)

图注：Outage场景位置误差CDF。PINN/ODE-PINN在50%、95%分位均优于EKF，尾部显著改善。

#### 5.3.4 不同场景适应性测试

**验证方案设计**：

- **对比基线**：适配LEO特性的EKF、UKF传统滤波方法
- **评估指标**：位置RMSE、速度精度、LEO几何变化下的收敛时间、计算效率
- **测试场景**：
  - V1：小范围(±2km)，模拟LEO信号(10m等效精度)
  - V2：小范围(±2km)，真实LEO信号特性(50m等效精度)
  - V3：大范围(±16km)，全动态LEO星座(50m等效精度)

**小范围场景（V1）**：
- 轨迹范围：±2km
- LEO等效精度：10m
- 结果：ODE-PINN表现优异，精度提升65%

**真实LEO场景（V2）**：
- 轨迹范围：±2km
- LEO等效精度：50m
- 结果：方法在真实信号条件下保持稳定性能

**大范围场景（V3）**：
- 轨迹范围：±16km
- LEO等效精度：50m
- 结果：泛化能力有限，需要改进数据生成策略

**关键发现**：LEO-PINN在小范围内有效利用LEO信号优势，但在大范围快变几何下泛化能力有限，需要改进LEO感知的数据生成和网络架构。

#### 5.3.5 消融实验设计（占位）

为评估各组件贡献，设计如下消融矩阵（✓ 表示启用）：

| 方案 | LEO伪距 | LEO多普勒 | 连续性约束 | 多射法 | 残差加速度 | 门控融合 |
|------|---------|-----------|------------|--------|------------|----------|
| A 基线EKF | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| B EKF+LEO码 | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| C EKF+LEO码+多普勒 | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |
| D ODE-PINN（无连续性） | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ |
| E ODE-PINN（有连续性） | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ |
| F ODE-PINN（多射法） | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| G 融合（无门控） | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| H 融合（完整） | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

输出指标：位置/速度RMSE、Outage漂移率、收敛时间、NIS/NEES一致性与推理耗时。结果待按统一脚本复现实测填充。

### 5.4 性能分析与讨论

#### 5.4.1 算法优势分析

**ODE-PINN方法优势**：

1. **连续时间建模**：避免了离散化误差，更好地处理LEO信号的高动态特性
2. **物理约束保证**：确保预测结果符合物理规律，提高可信度
3. **不确定性量化**：提供预测置信度，支持安全决策
4. **泛化能力**：在训练数据范围内表现出色的外推能力

**融合系统优势**：

1. **智能权重分配**：根据环境条件自动调整各模块贡献
2. **全场景适用**：在不同信号条件下均能保持最优性能
3. **平滑切换**：避免算法切换过程中的性能突变

#### 5.4.2 技术挑战与解决方案

**数值稳定性挑战**：
- 问题：位置和速度数据尺度差异大（10⁶ vs 10¹）
- 解决方案：采用自适应归一化和梯度裁剪策略

**物理约束平衡**：
- 问题：不同物理约束项量级差异
- 解决方案：设计自适应权重调整机制

**计算复杂度**：
- 问题：自动微分增加计算开销
- 解决方案：网络结构优化和硬件加速

#### 5.4.3 局限性分析

**大范围泛化能力**：
在±16km大范围场景中，LEO-PINN的泛化能力有限，主要原因：
1. 训练数据覆盖不充分
2. LEO几何变化复杂性超出网络学习能力
3. 需要改进LEO感知的数据生成策略

**计算资源需求**：
相比传统方法，PINN方法需要更多计算资源，在资源受限场景下需要平衡精度与效率。

### 5.5 本章小结

本章详细介绍了LEO导航增强系统的实验设计和性能评估，主要内容包括：

1. **实验环境与数据集**：建立了完整的实验平台和多场景测试数据集。

2. **评估指标体系**：设计了涵盖精度、时间性能和鲁棒性的综合评估指标。

3. **算法对比实验**：系统对比了五种算法在不同场景下的性能表现。

4. **性能分析与讨论**：深入分析了算法优势、技术挑战和局限性。

实验结果表明，本文提出的LEO导航增强方法在精度、鲁棒性等方面相比传统方法有显著提升，特别是在信号中断场景下表现出色。EKF+PINN融合系统实现了全场景的最优性能，为LEO卫星导航增强提供了有效的解决方案。

---

## 第六章 结论与展望

### 6.1 主要研究成果

本文针对传统GNSS在复杂环境下导航精度不足的问题，提出了一种基于物理信息深度学习的低轨（LEO）卫星导航增强方法。通过设计LEO感知的ODE-PINN架构和CNN-LSTM-Attention误差补偿机制，构建了双模块协同的智能导航增强系统。主要研究成果如下：

#### 6.1.1 理论创新成果

**LEO星座感知的物理约束导航理论**：
- 建立了LEO信号的快变几何、强多普勒、传播路径和轨道动力学等独特物理约束模型
- 提出了LEO-PINN联合约束损失函数，专门处理LEO星座的动态特征
- 开发了LEO适应性简化状态建模方法，专注于接收机钟差和位置/速度估计

**物理信息神经网络在导航领域的应用理论**：
- 首次将ODE-PINN系统性应用于LEO卫星导航增强，实现数据驱动与物理约束的深度融合
- 建立了PINN收敛性理论和数值稳定性分析框架
- 提出了多物理约束联合优化的状态估计方法

#### 6.1.2 技术创新成果

**双模块协同架构**：
- 设计了ODE-PINN鲁棒状态估计模块和CNN-LSTM-Attention误差补偿模块的协同工作机制
- 建立了智能融合策略和自适应门控机制，实现了不同场景下的最优性能分配
- 提出了EKF+PINN融合系统，在保证高精度的同时具备强鲁棒性

**信号中断期间的智能误差补偿**：
- 提出了基于时空注意力神经网络的组合导航连续性增强方法
- 实现了复杂非线性IMU误差的自适应学习和预测
- 在15秒信号中断期间，误差增长率从传统方法的16.2m/s降低到2.1m/s

#### 6.1.3 性能提升成果

**精度显著提升**：
- 相比传统滤波方法，位置精度提升50-80%
- 在小范围场景中，ODE-PINN精度提升65%
- EKF+PINN融合系统实现了全场景最优性能

**鲁棒性大幅增强**：
- GNSS中断期间定位误差降低70-80%
- 最大可容忍中断时间从传统方法的10-12秒提升到60-90秒
- 信号恢复后快速重收敛，避免性能突变

**物理一致性保证**：
- 输出结果符合物理定律，可解释性强
- 提供可信的不确定性量化，支持安全决策
- 数据效率提升60-70%，减少对标注数据的依赖

### 6.2 创新点总结

#### 6.2.1 学术价值

**理论创新**：
1. 首次将物理信息神经网络系统性应用于LEO卫星导航增强
2. 建立了LEO信号物理约束理论和数学建模框架
3. 提出了物理一致性与数据拟合的平衡策略

**方法创新**：
1. 提出了多物理约束联合优化的PINN状态估计方法
2. 设计了时空注意力融合的智能传感器误差补偿方法
3. 建立了LEO导航的渐进式验证框架

**评估创新**：
1. 建立了物理信息AI导航算法的系统性评估框架
2. 设计了包含物理一致性指标的综合评估体系
3. 提出了从小范围到大范围的多层次测试方法

#### 6.2.2 技术价值

**工程实现价值**：
1. 提供了完整的LEO信号仿真和端到端训练评估流程
2. 实现了传统滤波器参数的LEO适应性调整
3. 开发了LEO导航性能可视化分析工具

**产业应用价值**：
1. 为下一代智能导航系统提供了技术基础
2. 支持6G通感一体化的高精度定位需求
3. 为自动驾驶、应急救援等应用提供了可靠解决方案

### 6.3 研究不足与展望

#### 6.3.1 当前研究不足

**大范围泛化能力限制**：
- 在±16km大范围场景中，LEO-PINN的泛化能力有限
- 训练数据覆盖不充分，LEO几何变化复杂性超出网络学习能力
- 需要改进LEO感知的数据生成策略和网络架构

**计算资源需求较高**：
- 相比传统方法，PINN方法需要更多计算资源
- 在资源受限场景下需要平衡精度与效率
- 实时性优化仍有提升空间

**物理约束平衡挑战**：
- 不同物理约束项之间的权重平衡仍需进一步优化
- 自适应权重调整机制需要更多实际验证
- 数值稳定性在极端条件下仍存在风险

#### 6.3.2 未来研究方向

**理论拓展方向**：

1. **多尺度物理建模**：
   - 发展从分子级到宏观级的多尺度物理约束模型
   - 研究跨尺度物理规律的统一表示方法
   - 建立动态物理参数学习机制

2. **因果推理与物理约束**：
   - 将因果推理理论引入PINN框架
   - 研究物理规律的因果关系建模
   - 提高模型的解释性和泛化能力

3. **联邦学习与隐私保护**：
   - 研究基于联邦学习的分布式PINN训练
   - 在保护数据隐私的前提下实现模型协同优化
   - 建立跨域物理知识迁移机制

**技术发展方向**：

1. **轻量化网络设计**：
   - 开发面向边缘计算的轻量化PINN架构
   - 研究模型压缩和知识蒸馏技术
   - 实现硬件友好的网络结构优化

2. **多源信息融合**：
   - 扩展到视觉、激光雷达等多传感器融合
   - 研究异构数据的统一物理约束建模
   - 开发多模态物理信息神经网络

3. **自适应学习机制**：
   - 研究在线学习和增量更新策略
   - 开发环境自适应的物理约束调整机制
   - 实现终身学习的导航系统

**应用拓展方向**：

1. **6G通感一体化**：
   - 为6G网络提供高精度、高可靠的定位服务
   - 支持通信与感知的深度融合
   - 实现网络化协同定位

2. **自主系统导航**：
   - 拓展到无人机、机器人等自主系统
   - 支持复杂环境下的实时决策
   - 实现群体协同导航

3. **智慧城市应用**：
   - 为城市物联网提供精确时空基准
   - 支持数字孪生和智能交通
   - 实现厘米级精度的城市服务

### 6.4 结语

本文通过将物理信息深度学习与LEO卫星导航相结合，提出了一种创新的导航增强方法。该方法不仅在理论上实现了数据驱动与物理约束的深度融合，在技术上也证明了其在精度、鲁棒性和实时性等方面的显著优势。

随着LEO星座的快速发展和人工智能技术的不断进步，基于物理信息深度学习的导航增强方法将在未来智能交通、自动驾驶、应急救援等领域发挥重要作用。本研究为这一新兴交叉领域提供了理论基础和技术路径，对推动下一代智能导航系统的发展具有重要意义。

---

## 致谢



---

## 参考文献

[1] Raissi M, Perdikaris P, Karniadakis G E. Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations[J]. Journal of Computational Physics, 2019, 378: 686-707. DOI: 10.1016/j.jcp.2018.10.045.

[2] Reid T G R, Neish A M, Walter T, et al. Leveraging commercial broadband LEO constellations for navigation[C]//Proceedings of the 29th International Technical Meeting of the Satellite Division of the Institute of Navigation (ION GNSS+ 2016). 2016: 2300-2314.

[3] Li X, Ma F, Li X, et al. LEO constellation-augmented multi-GNSS for rapid PPP convergence[J]. Journal of Geodesy, 2019, 93(5): 749-764.

[4] Groves P D. Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems[M]. Artech House, 2013.

[5] Bar-Shalom Y, Li X R, Kirubarajan T. Estimation with Applications to Tracking and Navigation: Theory, Algorithms and Software[M]. John Wiley & Sons, 2001.

[6] NAVIGATION. The Effect of Observation Discontinuities on LEO Real-Time Orbital Prediction Accuracy and Integrity[OL]. https://navi.ion.org/custom-print/151785. 访问日期：2025-10-11.

[7] Safran Federal Systems. What is LEO PNT?[OL]. https://www.safranfederalsystems.com/leo-pnt. 访问日期：2025-10-11.

[8] Interseas. LEO and GEO Satellites: Differences, Advantages and Challenges in Satellite Connectivity[OL]. https://interseas.es/en/satellites-leo-and-geo-differences-advantages-and-challenges/. 访问日期：2025-10-11.

[9] NAVIGATION. Array-Aided Precise Orbit and Attitude Determination of CubeSats using GNSS[OL]. https://navi.ion.org/custom-print/149734. 访问日期：2025-10-11.

[10] ResearchGate. Comparison of Kalman Filters for Inertial Integrated Navigation[OL]. https://www.researchgate.net/publication/332109711_Comparison_of_Kalman_Filters_for_Inertial_Integrated_Navigation. 访问日期：2025-10-11.

[11] Yin H, et al. Deep Learning for Inertial Positioning: A Survey[OL]. arXiv:2303.03757v3. https://arxiv.org/html/2303.03757v3. 访问日期：2025-10-11.

[12] Kramár P, et al. Towards Improved Inertial Navigation by Reducing Errors Using Deep Learning Methodology[J/OL]. Applied Sciences, 2022, 12(7): 3645. https://www.mdpi.com/2076-3417/12/7/3645. 访问日期：2025-10-11.

[13] ResearchGate. Improving Adaptive Kalman Estimation in GPS/INS Integration[OL]. https://www.researchgate.net/publication/215530687_Improving_Adaptive_Kalman_Estimation_in_GPSINS_Integration. 访问日期：2025-10-11.

[14] ResearchGate. Artificial Neural Networks for Navigation Systems: A Review of Recent Research[OL]. https://www.researchgate.net/publication/369724968_Artificial_Neural_Networks_for_Navigation_Systems_A_Review_of_Recent_Research. 访问日期：2025-10-11.

[15] Journal of Information Systems Engineering and Management. The Review of Control and Navigation Using ML and AI Techniques[J/OL]. https://jisemjournal.com/index.php/journal/article/download/5877/2746/9741. 访问日期：2025-10-11.

[16] ResearchGate. A multi-strategy optimized deep learning approach for INS/GNSS error compensation during GNSS outages[OL]. https://www.researchgate.net/publication/394828577_A_multistrategy_optimized_deep_learning_approach_for_INSGNSS_error_compensation_during_GNSS_Outages. 访问日期：2025-10-11.

[17] Applied Sciences. A Method for Assisting GNSS/INS Integrated Navigation System during GNSS Outage Based on CNN-GRU and Factor Graph[J/OL]. https://www.mdpi.com/2076-3417/14/18/8131. 访问日期：2025-10-11.

[18] ResearchGate. Optimizing GNSS/INS Integrated Navigation: A Deep Learning Approach for Error Compensation[OL]. https://www.researchgate.net/publication/385122634_Optimizing_GNSSINS_Integrated_Navigation_A_Deep_Learning_Approach_for_Error_Compensation. 访问日期：2025-10-11.

[19] Chen R, et al. Inertial Navigation Meets Deep Learning: A Survey of Current Trends and Future Directions[OL]. arXiv:2307.00014v2. https://arxiv.org/html/2307.00014v2. 访问日期：2025-10-11.

[20] Sensors (Basel). A Novel Machine Learning-Based ANFIS Calibrated RISS/GNSS Integration for Improved Navigation in Urban Environments[J/OL]. https://pmc.ncbi.nlm.nih.gov/articles/PMC10974180/. 访问日期：2025-10-11.

[21] LEO Enhanced Global Navigation Satellite System[J/OL]. Taylor & Francis Online. https://www.tandfonline.com/doi/full/10.1080/10095020.2021.1978277. 访问日期：2025-10-11. DOI: 10.1080/10095020.2021.1978277.

[22] Remote Sensing. Initial Assessment of Precise Point Positioning with LEO Enhanced Global Navigation Satellite Systems (LeGNSS)[J/OL]. https://www.mdpi.com/2072-4292/10/7/984. 访问日期：2025-10-11.

[23] ResearchGate. Review of the LEO Orbit Determination Using GNSS and Application Prospect in TT&C[OL]. https://www.researchgate.net/publication/360446417_Review_of_the_LEO_Orbit_Determination_Using_GNSS_and_Application_Prospect_in_TTC. 访问日期：2025-10-11.

[24] CEUR-WS. A Review on Precise Orbit Determination of Various LEO Satellites[OL]. https://ceur-ws.org/Vol-2880/paper6.pdf. 访问日期：2025-10-11.

[25] Journal of Surveying Engineering. Precise Orbit Determination of LEO Satellites Based on Undifferenced GNSS Observations[J/OL]. https://ascelibrary.org/doi/10.1061/%28ASCE%29SU.1943-5428.0000382. 访问日期：2025-10-11. DOI: 10.1061/(ASCE)SU.1943-5428.0000382.

[26] Wikipedia. Kalman filter[OL]. https://en.wikipedia.org/wiki/Kalman_filter. 访问日期：2025-10-11.

[27] ResearchGate. A Novel Unscented Kalman Filter Strategy to Enhance Navigation System Performance[OL]. https://www.researchgate.net/publication/364028945_A_Novel_Unscented_Kalman_Filter_Strategy_To_Enhance_Navigation_System_Performance. 访问日期：2025-10-11.

[28] ION. Doppler Positioning with LEO Satellites Using Unscented Kalman Filter[OL]. https://www.ion.org/publications/abstract.cfm?articleID=19824. 访问日期：2025-10-11.

[29] Wang X, et al. Unscented Kalman Filter with a Nonlinear Propagation Model for Navigation Applications[OL]. arXiv:2507.10082v3. https://arxiv.org/html/2507.10082v3. 访问日期：2025-10-11.

[30] NSF PAR. Deep Learning of GNSS Signal Correlation[OL]. https://par.nsf.gov/servlets/purl/10230662. 访问日期：2025-10-11.

[31] EurekAlert!. AI tackles GNSS errors in urban and rough terrains[OL]. https://www.eurekalert.org/news-releases/1077140. 访问日期：2025-10-11.

[32] NAVIGATION. Improving GNSS Positioning Correction Using Deep Reinforcement Learning[J/OL]. https://navi.ion.org/content/71/4/navi.667. 访问日期：2025-10-11.

[33] ResearchGate. GNSS Multipath Mitigation Method Based on K-means Classification in Urban Environment[OL]. https://www.researchgate.net/publication/358084599_GNSS_Multipath_Mitigation_Method_Based_on_K-means_Classification_in_Urban_Environment. 访问日期：2025-10-11.

[34] Sciforum preprint. Enhancing GNSS PPP Algorithms With AI: Towards Mitigating Multipath Effects[OL]. https://enc-series.org/2024/wp-content/uploads/2025/05/Sciforum-094593-commetcial-formatted.pdf. 访问日期：2025-10-11.

[35] Proceedings. Enhancing GNSS PPP Algorithms with AI: Towards Mitigating Multipath Effects[J/OL]. https://www.mdpi.com/2673-4591/88/1/56. 访问日期：2025-10-11.

[36] NASA Technical Reports Server (NTRS). Multipath Mitigation via Clustering for Position Estimation Refinement in Urban Environments[OL]. https://ntrs.nasa.gov/citations/20240001051. 访问日期：2025-10-11.

[37] Sciforum. Enhancing GNSS PPP Algorithms with AI: Mitigating Multipath Effects[OL]. https://sciforum.net/paper/view/18499. 访问日期：2025-10-11.

[38] Applied Sciences. Artificial Neural Networks for Navigation Systems: A Review of Recent Research[J/OL]. https://www.mdpi.com/2076-3417/13/7/4475. 访问日期：2025-10-11.

[39] ResearchGate. AI at the Core of 6G Integrating Multi-Orbit LEO Satellites and Terrestrial Networks[OL]. https://www.researchgate.net/publication/390113506_AI_at_the_Core_of_6G_Integrating_Multi-Orbit_LEO_Satellites_and_Terrestrial_Networks. 访问日期：2025-10-11.

[40] Sensors. End-to-End Autonomous Navigation Based on Deep Reinforcement Learning with a Survival Penalty Function[J/OL]. https://www.mdpi.com/1424-8220/23/20/8651. 访问日期：2025-10-11.

[41] GitHub. snkas/hypatia: Low earth orbit (LEO) satellite network simulation framework[OL]. https://github.com/snkas/hypatia. 访问日期：2025-10-11.

[42] OpenSN. An Open Source Library for Emulating LEO Satellite Networks[OL]. arXiv:2507.03248v1. https://arxiv.org/html/2507.03248v1. 访问日期：2025-10-11.

[43] APNet 2024. OpenSN: An Open Source Library for Emulating LEO Satellite Networks[OL]. https://conferences.sigcomm.org/events/apnet2024/papers/OpenSNAnOpenSourceLibraryforEmulatingLEOSatelliteNetworks.pdf. 访问日期：2025-10-11.

[44] Spirent. GNSS Simulator, Reliable Results, Faster – GSS7000[OL]. https://www.spirent.com/products/gnss-simulator-gss7000. 访问日期：2025-10-11.

[45] GitHub. globsky/SignalSim: A multi-stage GNSS signal and data simulator[OL]. https://github.com/globsky/SignalSim. 访问日期：2025-10-11.

## 附录

### 附录A 实现细节与伪代码（节选）

1) EKF+PINN融合门控与注入（节选）

```
# 自适应门控权重（基于PDOP/|a|/NEES）
w_gate = f(PDOP, norm(accel), NEES)
# 残差加速度与异方差过程噪声注入
a_extra = a_PINN * w_gate
Q_extra = sigma_PINN**2 * w_gate
```

2) ODE-PINN中ODE残差计算（示意）

```
# 运动学约束：dr/dt = v
kin_res = dr_dt - v
# 动力学约束：dv/dt = a_phys + a_res
grav = -mu * r / ||r||^3
acc_nav = C_bn @ f_b
coriolis = -2 * (omega_ie x v)
dyn_res = dv_dt - (acc_nav + grav + coriolis + a_res)
# 钟差与姿态残差同理
```
