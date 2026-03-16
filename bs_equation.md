## 本代码所用 Black-Scholes 方程介绍

设 $S$ 为标的资产价格，$t$ 为日历时间，$V(S,t)$ 为期权价格，$r$ 为无风险利率，$\sigma$ 为波动率，$K$ 为行权价。为避免数值不稳定性，本文对输入进行 moneyness 化处理 $m = S/K$，使问题在无量纲空间中求解。代码中针对美式期权实现了正问题（定价）和反问题（波动率校准）两类方程。

### 正问题：美式期权定价

美式期权允许持有者在到期日之前的任意时刻行权，其定价问题本质上是一个线性互补问题（LCP）。令 $\phi(S)$ 为期权内在价值（看涨期权 $\phi(S) = \max(S-K, 0)$，看跌期权 $\phi(S) = \max(K-S, 0)$），则美式期权价格 $V(S,t)$ 满足：

$$\mathcal{L}V \leq 0, \quad V(S,t) \geq \phi(S), \quad \mathcal{L}V \cdot \big(V(S,t) - \phi(S)\big) = 0$$

其中 $\mathcal{L}$ 为 Black-Scholes 微分算子。本文针对不同标的资产支持两种 PDE 模型：

对于股票型标的资产：

$$\mathcal{L}V = \frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + rS\frac{\partial V}{\partial S} - rV$$

对于期货型标的资产（Black 1976 模型），由于期货合约无持有成本，漂移项消失：

$$\mathcal{L}V = \frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} - rV$$

本文在处理 INE 原油期货期权时采用 Black 1976 模型。在传统数值方法中，美式期权需要显式求解自由边界 $S_f(t)$，这对 PINN 框架提出了挑战。本文采用硬约束输出变换来规避自由边界：令神经网络实际输出为辅助变量 $\tilde{u}(S,t)$，期权价格通过如下变换构造：

$$V(S,t) = \phi_{norm}(S) + \operatorname{softplus}\big(\tilde{u}(S,t)\big)$$

其中 $\operatorname{softplus}(x) = \ln(1+e^x) > 0$。该变换自动且严格地保证 $V \geq \phi(S)$，无需引入自由边界或额外的互补条件惩罚项，将美式期权的 LCP 问题转化为标准 PDE 约束的神经网络优化问题。训练数据由 CRR（Cox-Ross-Rubinstein）二叉树方法生成作为参考解。

终端条件与边界条件为：

$$V(S,T) = \phi(S), \quad V(0,t) = \phi(0), \quad V(S_{\max},t) \approx \phi(S_{\max})$$

### 反问题：隐含波动率曲面校准

在反问题设定中，波动率 $\sigma$ 不再是已知常数，而是关于 $(S,t)$ 的未知函数 $\sigma(S,t)$，需要从有噪声的市场期权价格数据中同时反演。此时 PDE 变为：

$$\frac{\partial V}{\partial t} + \frac{1}{2}\sigma(S,t)^2 S^2 \frac{\partial^2 V}{\partial S^2} + rS\frac{\partial V}{\partial S} - rV = 0$$

神经网络同时输出两个场：期权价格 $V(S,t)$ 和隐含波动率 $\sigma(S,t)$，网络输出经过标准化处理 $V_{norm} = (V - \mu_V)/\sigma_V$、$\sigma_{norm} = (\sigma - \mu_\sigma)/\sigma_\sigma$。PDE 残差以特征尺度 $c = \frac{1}{2}\bar{\sigma}^2 \bar{S}^2$ 进行归一化，以平衡不同损失项之间的量级差异。

损失函数由五部分加权组成：

$$\mathcal{L}_{total} = w_u \mathcal{L}_{data\_u} + w_f \mathcal{L}_{data\_f} + w_b \mathcal{L}_{data\_b} + w_{pde} \mathcal{L}_{pde} + w_{prior} \mathcal{L}_{prior}$$

其中 $\mathcal{L}_{data\_u}$ 为期权价格数据拟合损失，$\mathcal{L}_{data\_f}$ 为波动率数据拟合损失，$\mathcal{L}_{data\_b}$ 为边界条件损失，$\mathcal{L}_{pde}$ 为 PDE 残差损失，$\mathcal{L}_{prior}$ 为网络权重的高斯先验正则项。通过最小化加权总损失，网络在满足 Black-Scholes 方程物理约束的同时拟合市场观测数据，从而实现对整个隐含波动率曲面 $\sigma(S,t)$ 的反演。

与传统确定性方法不同，本文采用 Hamiltonian Monte Carlo（HMC）从后验分布 $p(\theta|\mathcal{D}) \propto \exp(-\mathcal{L}_{total})$ 中采样网络权重 $\theta$。每组采样权重对应一个不同的预测函数，多组样本的均值和标准差分别给出后验预测的点估计和置信区间。这一贝叶斯框架不仅能给出波动率校准的最优估计，还能量化校准结果的不确定性，为风险管理和交易决策提供概率化的信息支持。
