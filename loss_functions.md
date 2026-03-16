## 损失函数

代码中每一项损失都由 MSE（均方误差）和负对数似然（Log-Likelihood）两种形式组成。MSE 用于监控训练，负对数似然用于 HMC 采样。设观测噪声方差为 $\beta_k^{-1} = \sigma_k^2$，则负对数似然统一形式为：

$$\mathcal{L}_k = \frac{N_k}{2}\left(\beta_k \cdot \text{MSE}_k - \ln \beta_k\right)$$

### 期权价格数据拟合损失 $\mathcal{L}_{data\_u}$

在 $N_u$ 个观测点 $\{(S_i, t_i)\}_{i=1}^{N_u}$ 处，网络预测价格 $\hat{V}$ 与市场价格 $V^*$ 的拟合：

$$\text{MSE}_u = \frac{1}{N_u}\sum_{i=1}^{N_u}\left(\hat{V}(S_i, t_i) - V_i^*\right)^2, \quad \mathcal{L}_{data\_u} = \frac{N_u}{2}\left(\frac{\text{MSE}_u}{\sigma_u^2} - \ln\frac{1}{\sigma_u^2}\right)$$

### 波动率数据拟合损失 $\mathcal{L}_{data\_f}$

在 $N_f$ 个观测点处，网络预测波动率 $\hat{\sigma}$ 与市场隐含波动率 $\sigma^*$ 的拟合：

$$\text{MSE}_f = \frac{1}{N_f}\sum_{i=1}^{N_f}\left(\hat{\sigma}(S_i, t_i) - \sigma_i^*\right)^2, \quad \mathcal{L}_{data\_f} = \frac{N_f}{2}\left(\frac{\text{MSE}_f}{\sigma_f^2} - \ln\frac{1}{\sigma_f^2}\right)$$

### 边界条件损失 $\mathcal{L}_{data\_b}$

在 $N_b$ 个边界点处，网络预测满足 Dirichlet 边界条件：

$$\text{MSE}_b = \frac{1}{N_b}\sum_{i=1}^{N_b}\left(\hat{V}(S_i^b, t_i^b) - V_b(S_i^b, t_i^b)\right)^2, \quad \mathcal{L}_{data\_b} = \frac{N_b}{2}\left(\frac{\text{MSE}_b}{\sigma_b^2} - \ln\frac{1}{\sigma_b^2}\right)$$

其中 $V_b$ 为已知的边界值（如 $V(S,T)=\phi(S)$，$V(0,t)=\phi(0)$ 等）。

### PDE 残差损失 $\mathcal{L}_{pde}$

在 $N_r$ 个配置点处，Black-Scholes 方程残差应趋于零：

$$r_i = \frac{\partial \hat{V}}{\partial t}\bigg|_i + \frac{1}{2}\hat{\sigma}_i^2 S_i^2 \frac{\partial^2 \hat{V}}{\partial S^2}\bigg|_i + rS_i\frac{\partial \hat{V}}{\partial S}\bigg|_i - r\hat{V}_i$$

$$\text{MSE}_{pde} = \frac{1}{N_r}\sum_{i=1}^{N_r} r_i^2, \quad \mathcal{L}_{pde} = \frac{N_r}{2}\left(\frac{\text{MSE}_{pde}}{\sigma_r^2} - \ln\frac{1}{\sigma_r^2}\right)$$

### 先验正则项 $\mathcal{L}_{prior}$

假设网络权重 $\theta$ 服从高斯先验 $\theta \sim \mathcal{N}(0, \sigma_\theta^2 I)$，其中 $\sigma_\theta = \sqrt{50/n_{neurons}}$：

$$\text{MSE}_{prior} = \frac{1}{|\theta|}\sum_{j=1}^{|\theta|}\theta_j^2, \quad \mathcal{L}_{prior} = \frac{|\theta|}{2}\left(\frac{\text{MSE}_{prior}}{\sigma_\theta^2} - \ln\frac{1}{\sigma_\theta^2}\right)$$

### 加权总损失

HMC 采样基于负对数似然的加权总和：

$$\mathcal{L}_{total} = w_u \mathcal{L}_{data\_u} + w_f \mathcal{L}_{data\_f} + w_b \mathcal{L}_{data\_b} + w_{pde}\mathcal{L}_{pde} + w_{prior}\mathcal{L}_{prior}$$

HMC 从后验分布 $p(\theta|\mathcal{D}) \propto \exp(-\mathcal{L}_{total})$ 中采样。各噪声参数 $\sigma_k$ 在配置文件的 uncertainty 段中指定，损失权重 $w_k$ 在 loss_weights 段中指定。
