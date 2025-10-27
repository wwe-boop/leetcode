# 真实GNSS数据获取指南

由于网络访问限制，我无法直接为你下载数据文件，但我已经创建了完整的下载工具和处理脚本。以下是获取真实GNSS数据的几种方法：

## 方法1: 使用我创建的下载脚本

运行下载脚本：
```bash
cd /Users/mac/leo2
python scripts/download_real_gnss_data.py
```

如果网络允许，这将自动下载IGS站点和Android GNSS数据。

## 方法2: 手动下载推荐数据源

### 1. Android GNSS Logger数据 (最容易获取)

**步骤**:
1. 在Android手机上安装"GNSS Logger"应用
2. 收集几分钟的数据
3. 导出数据文件

**或者下载示例数据**:
```bash
# 尝试这些直接链接
curl -O https://raw.githubusercontent.com/google/gps-measurement-tools/master/GNSSLogger/pseudoranges/src/main/assets/log_2016_06_10_22_33_23.txt

# 或访问GitHub仓库
# https://github.com/google/gps-measurement-tools/tree/master/GNSSLogger
```

### 2. IGS RINEX数据

**访问网站手动下载**:
- **CDDIS**: https://cddis.nasa.gov/Data_and_Derived_Products/GNSS/
- **IGS Central Bureau**: https://igs.org/data/
- **SOPAC**: http://sopac-csrc.ucsd.edu/

**推荐站点和文件**:
```
站点: ALGO (加拿大高精度站)
文件: algo0010.24o (观测文件)
      algo0010.24n (导航文件)
```

### 3. 学术数据集

**Multi-GNSS数据**:
- **EU数据门户**: https://data.europa.eu/
- **UNAVCO**: https://www.unavco.org/data/
- **研究机构开放数据**

## 方法3: 使用改进的合成数据

我可以为你创建一个更真实的数据生成器，解决当前合成数据的问题：

### 问题分析
当前合成数据问题：
1. **数值尺度不匹配**: 卫星距离(~20,000km) vs 用户轨迹(~1km)
2. **归一化不当**: 固定缩放因子1e7不合适
3. **物理不一致**: 伪距和几何距离不匹配

### 解决方案
我可以创建一个基于真实卫星星历的改进数据生成器：

```python
# 改进的数据生成策略
1. 使用真实的GPS星历数据 (可从网上获取)
2. 物理一致的伪距计算
3. 合理的噪声模型
4. 正确的坐标系转换
5. 适当的数据归一化
```

## 推荐的immediate解决方案

**优先级顺序**:

1. **Android GNSS Logger** (最容易)
   - 真实数据，容易获取
   - 包含原始观测值
   - 适合移动场景

2. **改进合成数据生成器** (我可以立即创建)
   - 基于真实卫星轨道
   - 物理一致性保证
   - 可控的测试环境

3. **手动下载IGS数据** (高质量)
   - 科研级精度
   - 全球覆盖
   - 需要一些手动操作

## 下一步建议

我建议以下两个parallel approach:

1. **立即**: 我为你创建一个改进的、物理一致的合成数据生成器
2. **同时**: 你尝试获取一些真实的Android GNSS数据

这样你可以:
- 立即开始训练（用改进的合成数据）
- 逐步验证（用真实数据）

你希望我先创建改进的合成数据生成器吗？这样你就可以立即开始训练了。