# BCC V 的 EXAFS 预测模型与百万原子平均谱算法

更新日期：2026 年 10 月 29 日。

本文说明当前 v15 模型怎样从原子坐标得到单个吸收位点的 EXAFS 谱，以及怎样把这一计算扩展到百万原子构型。内容按实际计算顺序展开：先建立局域结构与光谱的联系，再解释模型各分支及其训练方法，随后说明全体系编码、环境分类、代表位点选择和平均谱计算，最后给出精度检验、运行参数和代码对应关系。

当前使用的权重是 `outputs/v15/v15_stage2/best.pt`。它把 MACE 提取的局域结构特征与显式的原子距离、散射路径几何结合起来，输出 V K 边的原始振荡谱 χ(k)。百万原子算法对全部原子计算 MACE 特征，只减少后续需要完整计算谱的位点数量。因此，体系规模扩大后，主要近似来自代表位点对平均谱的代替。

当前实现提供两种环境压缩方式：省略 `--reference` 时，对当前帧全部环境统一聚类；提供正常 BCC 参考时，先区分正常与畸变环境，再分别处理。根目录 `config.yaml` 管理聚类与推理的 13 项超参数。本文把这两种流程、配置规则和 2026 年 10 月 28 日的服务器验收结果放在各自对应的章节中。

## 1 从单个吸收原子到整个构型

设构型包含 N 个 V 原子，第 i 个原子的坐标为 **r**ᵢ。把其中一个原子 a 指定为吸收原子后，模型预测它周围环境对应的光谱：

$$
\widehat{\boldsymbol\chi}_a
=F_\theta\bigl(a,\{Z_i,\mathbf r_i\},\mathbf H,\mathrm{PBC}\bigr)
\in\mathbb R^{201}.
$$

这里，Zᵢ 是原子序数，H 是晶胞矩阵，PBC 表示周期边界设置，θ 表示训练得到的模型参数。当前模型的波数网格为

$$
k_n=0.05n\;\mathrm{\AA}^{-1},\qquad n=0,1,\ldots,200.
$$

模型直接输出 χ(k)，没有预先乘 k²。用于比较和绘图的 k²χ(k) 在输出之后计算。

如果需要整个构型的平均谱，定义为所有实际存在的吸收原子谱的算术平均：

$$
\overline\chi_{\mathrm{model}}(k)
=\frac1N\sum_{a=1}^{N}\widehat\chi_a(k).
$$

含空位构型中的 N 是删除空位后剩余的原子数。空位本身不是吸收原子，不占平均谱的分母。对一组随时间变化的构型，还可以在得到每帧平均谱后继续做时间平均；当前命令行主流程每次读取输入文件的第一帧。

直接对百万个位点分别计算全部谱分支，重复的邻域准备和路径枚举会带来较大开销。为减少这部分计算，程序先得到全部原子的结构特征，再将相似环境归类，从每类中选出若干真实位点并确定权重。完整关系如下。

```mermaid
flowchart TD
    A[完整构型、晶胞与 PBC] --> B[全体系 MACE 编码]
    A --> C[计算 20 维近邻几何量]
    C --> D{是否提供 reference}
    D -->|否| E[全部原子作为统一环境集合]
    D -->|是| F[参考阈值划分正常与畸变组]
    E --> G[抽样、标准化与 PCA]
    F --> G
    B --> G
    G --> H[按所选模式建立类别并分配全部原子]
    H --> I[逐类选择真实代表并求非负权重]
    I --> J[完整 MACE 特征与 9 Å 谱头计算]
    J --> K[按有效人口加权得到平均谱]
    K --> L[k² 加权与傅里叶变换]
```

下面先解释图中的单个位点模型。理解这一部分后，代表位点选择的目的和误差来源就更容易说明。

## 2 为什么模型同时使用学习特征和显式几何

EXAFS 来自光电子从吸收原子出发、被周围原子散射后返回所产生的干涉。在常用的配位壳近似下，可以写成

$$
\chi(k)\approx\sum_s
\frac{N_sS_0^2F_s(k)}{kr_s^2}
\exp\!\left[-\frac{2r_s}{\lambda_s(k)}\right]
\exp(-2k^2\sigma_s^2)
\sin\bigl(2kr_s+\phi_s(k)\bigr).
$$

Nₛ 是第 s 个配位壳的配位数，rₛ 是平均距离，σₛ² 描述距离分布的宽度，Fₛ(k) 和 φₛ(k) 分别描述散射幅度与相位。这个表达式说明：邻居数量影响幅度，距离影响振荡相位，结构无序会改变不同 k 处的衰减程度。多重散射还会把键角和多段路径长度引入光谱。[EXAFS 方程说明](https://dictionary.iucr.org/Extended_X-ray_absorption_fine_structure_(EXAFS))

当前模型据此采用两种互补的信息。MACE 把复杂的局域结构压缩成可训练特征；显式几何分支直接使用原子距离、路径长度和角度，让这些量能够直接影响光谱中的振荡。模型中的各个谱分支最终相加，共同拟合 FEFF 总谱。它们的系数由总谱标签学习，因此不逐项解释为 FEFF 输出的某一条物理路径幅度。

为避免把不同距离范围混在一起，先明确三个长度：

| 长度 | 当前值 | 在计算中的作用 |
|---|---:|---|
| MACE 每层邻居截断 | 6 Å | 决定一条图连接允许的原子间距离 |
| 谱头几何范围 | 9 Å | 决定显式径向特征和散射路径的搜索范围 |
| MACE 分块边界邻域 | 12 Å | 覆盖两层、每层 6 Å 的消息传递所需结构 |

其中，三腿和四腿路径要求有效半路径长度不超过 9 Å，即总路径长度不超过 18 Å。这与“每一段路径都可以长到 18 Å”含义不同。

图 1 把单个位点的计算分成“提取结构信息”和“生成光谱”两步。左侧的结构信息进入右侧六个谱分支，每个分支输出相同的 201 点网格，因此可以逐点相加。第 3–6 节依次展开这些组成部分。

![图 1：MACE 特征、径向几何和散射路径共同生成单个位点 EXAFS 谱](docs/assets/exafs_model/01_model_flow.svg)

*图 1　单个位点模型结构。原子位置为示意；分支名称和特征维数对应当前 v15 模型。*

## 3 MACE 怎样描述一个原子周围的结构

### 3.1 由原子坐标建立邻居图

MACE 将原子作为图的节点，将距离小于 6 Å 的原子对作为连接。周期结构中的相对位置包含晶胞平移：

$$
\mathbf r_{ij}=\mathbf r_j-\mathbf r_i+\mathbf n_{ij}\mathbf H,
\qquad
r_{ij}=\|\mathbf r_{ij}\|,
\qquad r_{ij}<r_c=6\;\mathrm{\AA}.
$$

整数向量 nᵢⱼ 指定需要使用的周期镜像。原子的初始特征由元素编号经过线性映射得到：

$$
\mathbf h_i^{(0)}=W_Z\,\operatorname{onehot}(Z_i).
$$

基础 MACE 权重具有多元素编码能力；当前 EXAFS 径向核只训练了 V，百万原子入口也明确要求纯 V。

### 3.2 把距离和方向转换成可计算的特征

距离部分采用 10 个 Bessel 基函数。当前 checkpoint 同时使用 Agnesi 距离变换，实际输入 Bessel 函数的是变换后的数值 ξ(r)：

$$
\xi(r)=\left[
1+\frac{a_A(r/r_0)^{q_A}}{1+(r/r_0)^{q_A-p_A}}
\right]^{-1},
\qquad
r_0=\frac{r_{\mathrm{cov}}(Z_i)+r_{\mathrm{cov}}(Z_j)}2.
$$

基础实现的参数为 a_A=1.0805、q_A=0.9183、p_A=4.5791。Bessel 特征与截断函数相乘：

$$
b_n(r)=\sqrt{\frac2{r_c}}
\frac{\sin\bigl(n\pi\xi(r)/r_c\bigr)}{\xi(r)}\,f_c(r),
\qquad n=1,\ldots,10.
$$

截断函数使用原始距离，而不是 ξ(r)。令 x=r/r_c，当前多项式阶数 p_c=5，则

$$
f_c(r)=
\begin{cases}
1-\dfrac{(p_c+1)(p_c+2)}2x^{p_c}
+p_c(p_c+2)x^{p_c+1}
-\dfrac{p_c(p_c+1)}2x^{p_c+2},&r<r_c,\\
0,&r\ge r_c.
\end{cases}
$$

方向部分采用球谐函数 Yₗₘ(r̂ᵢⱼ)，最高角动量阶数为 l=3。可以把它理解为：距离特征回答“邻居离多远”，球谐特征回答“邻居在哪个方向”。

### 3.3 通过邻居交换信息并组合多原子关系

每层计算先根据距离生成连接权重，再把邻居特征与方向特征组合并求和。省略内部通道编号后，当前密度归一化交互层可以概括为

$$
\mathbf A_i^{(t)}=
\frac{1}{1+\rho_i^{(t)}}\,
\mathcal L_t\!\left[
\sum_{j\in\mathcal N(i)}
\operatorname{TP}_{\mathbf w_t(\mathbf b(r_{ij}))}
\bigl(\mathcal U_t\mathbf h_j^{(t)},\mathbf Y(\widehat{\mathbf r}_{ij})\bigr)
\right],
$$

$$
\rho_i^{(t)}=
\sum_{j\in\mathcal N(i)}
\tanh\!\left[d_t(\mathbf b(r_{ij}))^2\right].
$$

这里 TP 表示按照旋转变换规则组合两个特征，wₜ 和 dₜ 是从距离特征计算权重的神经网络，Uₜ、Lₜ 是线性变换。第一层还使用元素信息调制邻居求和结果。分母中的 1+ρᵢ 根据局域邻居环境调节数值尺度。

在邻居求和之后，MACE 再组合多个 A 特征：

$$
\mathbf h_i^{(t+1)}=
\mathcal W_t\!\left[
\sum_{\nu=1}^{3}
\mathcal C_{t,\nu,Z_i}
\bigl(\underbrace{\mathbf A_i^{(t)}\otimes\cdots\otimes\mathbf A_i^{(t)}}_{\nu\text{ 个因子}}\bigr)
\right]+\mathbf s_i^{(t)}.
$$

C 表示保持旋转规律的张量组合。当前最高相关阶数 ν=3，使一层中的描述能够包含多个邻居之间的关系；sᵢ 是自连接项，当前第二层使用该项。整个编码器有两层交互，因此第二层能够接收“邻居的邻居”的信息。[MACE 原始论文](https://arxiv.org/abs/2206.07697)

这组公式说明 MACE 的计算结构；具体通道组合由 checkpoint 中的旋转表示和代码中的张量积规则确定。它保留了结构整体旋转时应有的变换关系，不需要通过随机旋转训练样本来学习这一性质。

### 3.4 提取供光谱使用的 256 个标量

两层输出依次为 `128x0e+128x1o` 和 `128x0e`。前者有 128 个标量和 128 个三分量向量，共 512 个数；后者有 128 个标量。因此拼接后的完整节点特征有 640 维。

光谱分支取两层输出中的 `0e` 标量部分：

$$
\mathbf h_a=
\operatorname{concat}\bigl(
\mathbf h_{a,0e}^{(1)},\mathbf h_{a,0e}^{(2)}
\bigr)\in\mathbb R^{256}.
$$

这些标量在整体旋转后保持不变。它们仍包含前面通过方向和多原子组合得到的角度信息；“取标量”并不等于只保留距离。原 MACE 的能量、力和应力读出不作为 EXAFS 输出。

## 4 从 MACE 特征建立基础谱 S1

S1 由三个可相加的分支组成：一个从 MACE 特征直接输出谱，一个补充近距离几何信息，还有一个显式使用原子距离控制振荡。

$$
\widehat{\boldsymbol\chi}_{a,\mathrm{S1}}
=f_{\mathrm{MLP}}(\mathbf h_a)
+f_{\mathrm{geo}}(\mathbf h_a,\mathbf g_{6,a})
+f_{\mathrm{radial}}(\mathbf h_a,\mathbf g_{9,a};\{r_{aj}\}).
$$

### 4.1 直接谱分支

直接谱分支使用三层线性映射，隐藏层采用 SiLU 激活：

$$
f_{\mathrm{MLP}}(\mathbf h)
=W_3\,\operatorname{SiLU}\!\left[
W_2\operatorname{SiLU}(W_1\mathbf h+\mathbf b_1)+\mathbf b_2
\right]+\mathbf b_3,
$$

$$
\operatorname{SiLU}(x)=\frac{x}{1+e^{-x}},
\qquad 256\rightarrow256\rightarrow256\rightarrow201.
$$

每个输出分量对应一个 k 网格点。该分支学习结构特征与整条光谱之间的关系。

### 4.2 6 Å Fourier 几何分支

为了让近邻距离分布直接进入谱预测，对每个邻居定义 xⱼ=rₐⱼ/6，并构造

$$
\boldsymbol\phi_6(x)=
\bigl[1,x,\{\sin(2\pi nx),\cos(2\pi nx)\}_{n=1}^{16}\bigr].
$$

将其乘以 6 Å 截断函数和 8 维元素向量，再对邻居求和：

$$
\mathbf g_{6,a}=
\sum_{j\ne a}f_c(r_{aj})\,
\boldsymbol\phi_6(r_{aj}/6)\otimes\mathbf e(Z_j)
\in\mathbb R^{272}.
$$

这里的 Fourier 指对距离进行正弦、余弦展开，与后面将 χ(k) 变换到 R 空间是两项不同操作。几何谱分支为

$$
f_{\mathrm{geo}}=
W_{g,2}\operatorname{SiLU}\!\left(
W_{g,1}[\mathbf h_a;\mathbf g_{6,a}]+\mathbf b_{g,1}
\right)+\mathbf b_{g,2},
\qquad 528\rightarrow128\rightarrow201.
$$

加入该分支时，最后一层初始化为零，使新增分支从零修正开始学习。

### 4.3 9 Å 共享径向核

径向核让每个邻居的真实距离直接决定正弦和余弦的相位：

$$
\chi_{a,\mathrm{radial}}(k)=
\sum_{j:r_{aj}<9}
\frac{f_9(r_{aj})}{r_{aj}^2}
\sum_{\ell=1}^{8}b_\ell(r_{aj})
\left[
A_{a,Z_j,\ell}(k)\sin(2kr_{aj})
+B_{a,Z_j,\ell}(k)\cos(2kr_{aj})
\right].
$$

bₗ 是 0–9 Å 上 8 个等距控制点对应的分段线性插值函数；A 和 B 则由 0–10 Å⁻¹ 上 16 个控制点线性插值得到。对一组等距控制点 xₜ，所用插值函数的统一形式为

$$
I_t(x)=\max\!\left(1-\frac{|x-x_t|}{x_{t+1}-x_t},0\right).
$$

9 Å 截断在 8.5–9 Å 之间平滑下降。令

$$
u(r)=\operatorname{clip}\!\left(\frac{r-8.5}{0.5},0,1\right),
\qquad
f_9(r)=(1-u)^3(1+3u+6u^2).
$$

每个吸收位点的核系数由共享系数和环境修正相加得到：

$$
C_a=C_0+\Delta C(\mathbf z_a),
\qquad
\Delta C(\mathbf z)=W_{c,2}\operatorname{SiLU}(W_{c,1}\mathbf z+\mathbf b_{c,1})+\mathbf b_{c,2}.
$$

对单元素 V，C 的形状为 1×2×8×16，即 256 个系数。环境修正网络的隐藏层为 64 维。S1 使用的环境输入是 MACE 特征和 9 Å 径向描述子：

$$
\mathbf g_{9,a}=\sum_{j:r_{aj}<9}f_9(r_{aj})
\left[x_j,\{\sin(2\pi nx_j),\cos(2\pi nx_j)\}_{n=1}^{24}\right],
\qquad x_j=r_{aj}/9.
$$

g₉ 有 49 维，所以 S1 的环境输入共有 256+49=305 维。到这里，模型已经既能使用学习特征，也能通过真实距离改变光谱振荡。接下来的 v15 分支进一步加入多重散射路径的长度和角度信息。

## 5 怎样把多重散射路径转换成模型输入

### 5.1 路径长度和重复计数

一条闭合路径从吸收原子 a 出发，经过若干散射顶点后返回 a。当前新增分支使用三腿和四腿路径：

$$
\mathcal P_3:a\rightarrow i\rightarrow j\rightarrow a,
\qquad
\mathcal P_4:a\rightarrow i\rightarrow j\rightarrow l\rightarrow a.
$$

“腿”表示路径中的一段原子间连接。设第 p 条路径各段长度为 ℓₚᵥ，其有效半路径长度为

$$
R_p=\frac12\sum_v\ell_{pv},\qquad R_p\le9\;\mathrm{\AA}.
$$

枚举时只保留一条路径与其反向路径中的一个。三腿路径的重复因子 dₚ=2；四腿路径在 i=l 时与反向相同，dₚ=1，否则 dₚ=2。四腿路径允许中间顶点 j=a，也允许 i=l，但不允许相邻顶点重合形成零长度连接。

图 2 展示了三种具体走法。沿箭头数连接段，就得到路径腿数；将各段长度相加再除以 2，就得到进入振荡相位的 Rₚ。

![图 2：三腿、四腿以及再次经过吸收原子的闭合散射路径](docs/assets/exafs_model/02_scattering_paths.svg)

*图 2　闭合散射路径示意。右图把往返箭头稍微错开以便辨认，它们对应同一对原子之间的直线段。*

### 5.2 用少量几何量概括一条路径

令 μₚᵥ 为路径在散射顶点处入射方向与出射方向的余弦，cₚ 为吸收原子连接首末散射顶点的夹角余弦。路径形状向量定义为

$$
\mathbf s_p=
\left[
1,\;\operatorname{mean}_v\mu_{pv},\;
\prod_v\mu_{pv},\;
\frac{\operatorname{std}_v\ell_{pv}}{\operatorname{mean}_v\ell_{pv}},\;c_p
\right].
$$

这五项依次描述路径总量、平均转向、连续转向的组合、各段长度的差异以及吸收原子处的夹角。路径环境输入使用前四项；条件路径相位分支使用全部五项。

为避免对每一条路径都建立大规模可训练网络，程序把 Rₚ 线性分配到 0–9 Å 的 256 个等距网格点。若 Rₚ 位于 Rᵣ 和 Rᵣ₊₁ 之间，两点的权重分别为 1−η 和 η：

$$
\eta=\frac{R_p-R_r}{R_{r+1}-R_r},
\qquad J_r(R_p)=1-\eta,\qquad J_{r+1}(R_p)=\eta.
$$

不同用途使用两种路径权重：

$$
w_p^{\mathrm{env}}=\frac{d_p}{R_p^2},
\qquad
w_p^{\mathrm{phase}}=\frac{d_p}{\prod_v\ell_{pv}}.
$$

前者用于概括路径环境，后者用于条件相位与顶点分支。二者在代码中分别计算，不能互换。

### 5.3 392 维路径环境描述子

先按三腿、四腿分别累积前四个形状通道：

$$
H^{\mathrm{env}}_{a,t,c,r}
=\sum_{p\in\mathcal P_t(a)}
w_p^{\mathrm{env}}s_{pc}J_r(R_p),
\quad t\in\{3,4\},\quad c=1,\ldots,4.
$$

再沿半路径长度方向投影到 49 个距离基函数：

$$
\psi_f(R)=
\left[R/9,\{\sin(2\pi nR/9),\cos(2\pi nR/9)\}_{n=1}^{24}\right]_f,
$$

$$
p^{\mathrm{raw}}_{a,t,c,f}=\sum_rH^{\mathrm{env}}_{a,t,c,r}\psi_f(R_r).
$$

由此得到 2×4×49=392 个量。每一列除以训练集上的均方根，并移除在训练集上恒为零的列。当前训练实际保留了全部 392 列。最终提供给新增分支的输入为

$$
\mathbf z_a=[\mathbf h_a;\mathbf g_{9,a};\mathbf p_a]
\in\mathbb R^{256+49+392}=\mathbb R^{697}.
$$

这些归一化尺度在训练准备阶段计算一次并随模型保存。它们与后面环境聚类时针对当前构型重新计算的标准化尺度不同。

## 6 v15 的三个新增谱分支

完整模型的输出为

$$
\widehat{\boldsymbol\chi}_a
=\widehat{\boldsymbol\chi}_{a,\mathrm{S1}}
+\Delta\boldsymbol\chi_{a,\mathrm{basis}}
+\Delta\boldsymbol\chi_{a,\mathrm{phase}}
+\Delta\boldsymbol\chi_{a,\mathrm{vertex}}.
$$

三个新增分支分别学习整条光谱的剩余误差、随环境改变的路径贡献，以及连续散射顶点之间的角度组合。它们在训练时共同优化，最后一层或输出系数均从零开始，使新增模型的初始输出保持为 S1。

### 6.1 全谱残差分支

先将 697 维环境输入变成 64 维隐藏向量，再输出 201 个谱基系数：

$$
\mathbf u_a=\operatorname{SiLU}(W_u\mathbf z_a+\mathbf b_u),
\qquad
\Delta\boldsymbol\chi_{a,\mathrm{basis}}
=B(W_o\mathbf u_a+\mathbf b_o).
$$

B 是 201×201 的固定谱基矩阵。它没有把光谱限制在少数几个方向中，而是保留完整的 201 维输出空间，并把与较远 R 区间误差有关的方向排在前面。

具体做法是将后面第 7 节的单样本训练损失写为二次型 eᵀQe，将远距离误差写为 eᵀQ_far e，然后求解

$$
\lambda_{\mathrm{far}}Q_{\mathrm{far}}\mathbf v_j
=\eta_jQ\mathbf v_j.
$$

按 ηⱼ 从大到小排列所有特征向量，得到 B。模型学习的是这些固定方向上的组合系数。

隐藏层初始化自 S1 的环境网络。加入路径输入时，原有输入列保留，新增 392 列初始化为零。最终 v15 训练会更新残差分支中的这些列；S1 自身则固定，因此 S1 中新增的路径输入列仍保持零权重。

### 6.2 具有两个环境调节量的路径相位分支

该分支使用三腿、四腿路径以及五个形状通道：

$$
H^{\mathrm{phase}}_{a,t,c,r}
=\sum_{p\in\mathcal P_t(a)}
w_p^{\mathrm{phase}}s_{pc}J_r(R_p).
$$

令 C_s(R,k)=sin(2kR)、C_c(R,k)=cos(2kR)，并继续使用 8 个 R 控制点和 16 个 k 控制点，则一个几何谱方向可以写为

$$
\Gamma_{a,\lambda}(k)
=I_v^{(k)}(k)
\sum_r H^{\mathrm{phase}}_{a,t,c,r}
I_\ell^{(R)}(R_r)C_q(R_r,k),
\qquad \lambda=(t,c,\ell,q,v).
$$

候选方向共有 2×5×8×2×16=2560 个。训练集上数值恒为零的方向被移除，当前保留 1920 个。

这些方向的系数会随吸收环境改变。先由上一分支的隐藏向量生成两个调节量：

$$
\mathbf g_a=W_{\mathrm{gate}}\mathbf u_a+\mathbf b_{\mathrm{gate}}
\in\mathbb R^2.
$$

再计算各方向的系数：

$$
a_{a,\lambda}=\frac1{s_\lambda}
\left[c_\lambda+\sum_{q=1}^{2}
g_{a,q}\frac{d_{q\lambda}}{t_{q\lambda}}\right],
\qquad
\Delta\chi_{a,\mathrm{phase}}(k)
=\sum_{\lambda\in\mathcal A}a_{a,\lambda}\Gamma_{a,\lambda}(k).
$$

其中 A 是保留方向的集合，c 和 d 是训练参数。sλ 根据几何谱方向在训练损失中的均方大小确定，tqλ 则进一步平衡两个调节量对应的数值尺度：

$$
s_\lambda^2=\frac1{N_{\mathrm{tr}}}
\sum_a\boldsymbol\Gamma_{a,\lambda}^{\mathsf T}Q\boldsymbol\Gamma_{a,\lambda},
$$

$$
t_{q\lambda}^2=
\frac{\sum_a g_{a,q}^2\boldsymbol\Gamma_{a,\lambda}^{\mathsf T}Q\boldsymbol\Gamma_{a,\lambda}}
{N_{\mathrm{tr}}s_\lambda^2}.
$$

两个调节量的初值来自训练隐藏向量协方差最大的两个特征方向，并按对应方差缩放；训练过程中其线性映射继续更新。常说的“rank-2”指这里用两个环境调节量改变路径系数，不是把输出光谱压缩成两个数。当前共享系数有 1920 个，条件系数有 3840 个，调节网络有 130 个参数。

### 6.3 共享复数顶点乘积分支

前一分支用少量形状统计量描述整条路径。这一分支进一步把每个散射顶点的角度响应相乘，让连续转向以更直接的方式进入路径贡献。

对一个转向余弦 μ，使用三个 Legendre 多项式：

$$
P_0(\mu)=1,\qquad P_1(\mu)=\mu,
\qquad P_2(\mu)=\frac{3\mu^2-1}{2}.
$$

顶点响应写成复数形式：

$$
V_s(\mu,k)=\sum_{l=0}^{2}u_{s,l}(k)P_l(\mu),
\qquad u_{s,l}(k)\in\mathbb C.
$$

s 区分普通散射顶点和四腿路径中再次经过吸收原子的中间顶点。每个复系数的实部、虚部都通过 16 个 k 控制点插值得到。

以有效半路径长度的网格插值表示传播相位：

$$
E_p(k)=\sum_rJ_r(R_p)e^{2ikR_r}.
$$

将几何权重、吸收原子处夹角和各顶点响应组合，可把本分支写成

$$
Z_{a,t}(k)=\sum_{p\in\mathcal P_t(a)}
\frac{d_pc_p}{\prod_v\ell_{pv}}
\left[\prod_{v\in\mathrm{vertices}(p)}V_{s_v}(\mu_{pv},k)\right]E_p(k),
$$

$$
\Delta\chi_{a,\mathrm{vertex}}(k)
=\sum_{t\in\{3,4\}}
\left[A_t(k)\operatorname{Im}Z_{a,t}(k)
+B_t(k)\operatorname{Re}Z_{a,t}(k)\right].
$$

Aₜ、Bₜ 也通过 16 个 k 控制点表示，并使用训练阶段确定的尺度。实际代码预先累积路径的角度多项式乘积，再与顶点系数相乘，避免在每次训练更新时重新枚举路径。几何项对正反路径做对称平均。

三腿路径有 3²=9 个角度组合，四腿路径有 3³=27 个；四腿再分为中途经过吸收原子和不经过两组，总计 9+27+27=63 个几何通道。顶点系数有 2×3×2×16=192 个实参数，输出组合有 2×2×16=64 个参数。

三个新增分支合计 63,883 个训练参数，与当前 checkpoint 的训练记录一致。

## 7 模型怎样训练并选择最终权重

### 7.1 训练数据与输出约定

一个训练样本由 `feff.inp` 和 `chi.dat` 组成。前者提供元素、坐标和唯一的吸收原子，后者前两列提供 k 与 χ(k)。当前数据划分为训练集 24,917 个样本、验证集 981 个样本、测试集 1,000 个样本，使用固定目录划分。

当前训练样例的 FEFF 设置包括 V K 边、`COREHOLE FSR`、`S02 1.0`、`EXAFS 10.0`、`RPATH 9`、`NLEG 4` 和 `SIG2 0.0`。原子坐标已经可以包含热运动或缺陷位移；`SIG2 0.0` 表示该项没有再额外施加统一的路径无序参数。

训练程序要求各样本使用一致的 k 网格和计算协议。训练用的尺度、谱基和方向筛选均由训练集确定；验证集负责选择权重和停止时机；测试集在全部训练阶段完成后评估。

### 7.2 同时约束 k 空间和 R 空间

令第 a 个样本的预测误差为 eₐₙ=χ̂ₐ(kₙ)−χₐ(kₙ)。先从训练标签计算两个尺度：

$$
s_0^2=\frac1{N_{\mathrm{tr}}N_k}\sum_{a,n}\chi_a(k_n)^2,
\qquad
s_2^2=\frac1{N_{\mathrm{tr}}N_k}\sum_{a,n}\bigl[k_n^2\chi_a(k_n)\bigr]^2.
$$

k 空间损失为

$$
\mathcal L_k=
\frac12\operatorname{mean}_{a,n}\left(\frac{e_{an}}{s_0}\right)^2
+\frac12\operatorname{mean}_{a,n}\left(\frac{k_n^2e_{an}}{s_2}\right)^2.
$$

第一项约束原始 χ，第二项提高高 k 振荡在训练中的权重。两项先按训练信号尺度归一化，再等权相加。

R 空间采用同一套固定线性变换：

$$
\widetilde\chi_a(R_m)=\sum_nT_{mn}\chi_a(k_n),
\qquad
T_{mn}=\frac{w_n k_n^2 W_n}{\sqrt{2\pi}}e^{2ik_nR_m}.
$$

其中 wₙ 为梯形积分权重，Wₙ 为 Hann 窗：

$$
W_n=\frac12\left[1-\cos\left(\frac{2\pi n}{N_k-1}\right)\right].
$$

对非均匀 k 网格，首点权重是第一段网格间距的一半，末点权重是最后一段网格间距的一半，中间点权重为 (kₙ₊₁−kₙ₋₁)/2。当前网格均匀，内部积分权重为 0.05 Å⁻¹，端点为其一半。

训练 R 网格为 0–10 Å、步长 0.01 Å，并使用较近距离权重 ω(R)=2^(−R/2)：

$$
s_R^2=\frac1{N_{\mathrm{tr}}}\sum_a
\frac{\sum_m\omega(R_m)|\widetilde\chi_a(R_m)|^2}
{\sum_m\omega(R_m)},
$$

$$
\mathcal L_R=\frac1{N_b}\sum_a
\frac{\sum_m\omega(R_m)|(T\mathbf e_a)_m|^2}
{s_R^2\sum_m\omega(R_m)}.
$$

N_b 是本次计算损失的批量大小。这里比较的是复数变换误差，实部和虚部都进入损失，因而同时约束幅度与相位。基础损失为

$$
\mathcal L_{\mathrm{base}}=0.9\mathcal L_R+0.1\mathcal L_k.
$$

### 7.3 加强较远距离区间的误差约束

由于基础 R 权重随距离减小，v15 又分别统计 [5,7) Å 和 [7,9) Å 两个区间。对区间 b，先计算训练标签的平均变换功率 D_b：

$$
D_b=\frac1{N_{\mathrm{tr}}}\sum_a\sum_{m:R_m\in b}
|\widetilde\chi_a(R_m)|^2.
$$

远距离损失和完整训练损失为

$$
\mathcal L_{\mathrm{far}}
=\frac12\sum_{b\in\{[5,7),[7,9)\}}
\frac{\operatorname{mean}_a\sum_{m:R_m\in b}|(T\mathbf e_a)_m|^2}{D_b},
$$

$$
\mathcal L=\mathcal L_{\mathrm{base}}
+\lambda_{\mathrm{far}}\mathcal L_{\mathrm{far}}.
$$

λ_far 由 S1 在训练集上的两项误差之比确定，使新增远距离项在初始时与基础项具有相同量级。当前 λ_far=0.1023528725；其余保存的尺度为 s₀=0.3899902、s₂=1.8328133、s_R=0.7186353、D_[5,7)=39.7115135、D_[7,9)=4.6790228。

### 7.4 分阶段训练

训练按下面顺序逐步增加模型能力。每个阶段从前一阶段选择出的权重继续训练。

| 阶段 | 主要训练内容 | 主要学习率 |
|---|---|---:|
| frozen | 固定 MACE，训练直接谱网络 | 1×10⁻³ |
| full | 更新 MACE 节点特征路径和直接谱网络 | 编码器 1×10⁻⁵，谱网络 1×10⁻⁴ |
| geometry | 加入 6 Å 几何分支，继续更新编码器与谱分支 | 编码器 1×10⁻⁵，谱分支 1×10⁻⁴ |
| shared_kernel | 固定编码器，加入共享径向核并更新可训练谱分支 | 1×10⁻⁴ |
| environment | 固定已有谱分支和共享核系数，训练环境修正网络 | 1×10⁻⁴ |
| s1 | 在环境修正网络中加入 49 维径向输入并训练 | 1×10⁻⁴ |
| v15_stage1 | 固定 S1，训练全谱残差、条件路径相位和顶点乘积三个分支 | 1×10⁻⁴ |
| v15_stage2 | 继续训练上述三个分支 | 1×10⁻⁵ |

优化器为 AdamW，权重衰减为 1×10⁻⁵。正式配置每阶段最多 300 轮，连续 15 轮未满足改进条件时停止。图训练批量为 16，固定特征训练批量为 64，当前梯度累积步数为 1。固定编码器的阶段可以缓存特征和路径几何，减少重复计算。

### 7.5 最终权重的选择标准

对一个 R 区间 b，定义整个验证集上的相对误差：

$$
E_b=\sqrt{
\frac{\sum_a\sum_{m:R_m\in b}|(T\mathbf e_a)_m|^2}
{\sum_a\sum_{m:R_m\in b}|\widetilde\chi_a(R_m)|^2}}
,
\qquad
E_{\mathrm{far}}=\frac{E_{[5,7)}+E_{[7,9)}}2.
$$

S1 和 v15 阶段按验证集 E_far 选择权重。候选权重同时需要满足：0–3 Å 相对误差和 k²χ 的 RMSE 都不超过所用参考值的 1.02 倍。最终两个阶段使用 S1 验证结果作为参考。E_far 还需要比已保存值降低至少 0.001，才计为一次有效改进并保存。

程序也记录初始模型误差最大的训练样本前 10%，用来跟踪较难样本的变化。这是诊断统计，当前训练损失没有因此额外提高这些样本的权重。最终 v15_stage2 选中第 12 轮的权重。

## 8 将 MACE 编码扩展到百万原子

单个位点模型建立之后，大体系计算首先需要解决显存问题。如果一次建立全部原子的图，节点和连接会同时进入 GPU。当前算法利用 MACE 的有限作用范围，将整个体系分成空间块，依次计算并保存核心原子的特征。

### 8.1 核心区与边界邻域

设一个核心块的目标宽度为 b，MACE 有 L 层交互、每层截断 r_c，则为保留核心原子的全部输入依赖，需要的边界宽度为

$$
H\ge Lr_c.
$$

当前 L=2、r_c=6 Å，因此 H=12 Å。计算一个块时，程序同时载入核心区和周围 12 Å 的原子。边界原子用于传递信息，最后只保存核心原子的结果。

图 3 中，外层原子先影响核心附近的邻居，后者再影响核心原子。为核心块补齐两层邻域，便能保留这种两次传递。

![图 3：24 Å 核心块和 12 Å 边界邻域保留两层 MACE 信息传递](docs/assets/exafs_model/03_chunk_halo.svg)

*图 3　分块编码的二维剖面示意。橙色箭头展示一条两跳信息传递链，每一跳均短于 6 Å；实际程序在三维构型中补充邻域和周期镜像。*

每个原子只作为核心输出一次，并按原始编号写回磁盘。这样，块边界不会成为模型中的人工表面。最外层原子只需提供初始特征，程序还删除了不能在剩余层数内影响核心的入边，以减少无效计算。

### 8.2 周期晶胞与倾斜晶胞

对周期结构，先求分数坐标 sᵢ=(rᵢH⁻¹) mod 1。第 d 个晶胞方向对应的面间距为

$$
h_d=\frac1{\|\mathbf H^{-1}_{:,d}\|}.
$$

程序在 qᵢd=sᵢd h_d 这个坐标中划分块，并按 H/h_d 的分数宽度补充周期镜像。q 的每个分量表示沿相应晶胞面法向的位置；即使晶胞倾斜，长度不超过 H 的真实位移也不会使任一分量变化超过 H。因此扩展区域能够覆盖所需的邻域。

每个方向的块数为

$$
n_d=\max\!\left(\left\lfloor\frac{h_d}{b}\right\rfloor,1\right),
\qquad b_d=\frac{h_d}{n_d}.
$$

所以 `core-size=24` 是目标宽度，实际宽度 b_d 随晶胞尺寸略有调整。当前实现支持三个方向均周期的正交或倾斜晶胞，以及完全非周期结构；不支持只在部分方向周期的输入。

### 8.3 大体系实际保存什么

每个块先得到完整的 640 维节点特征，再选出供谱模型使用的 256 个标量，写入 `scalar_features.npy`：

$$
\mathbf H_{\mathrm{scalar}}\in\mathbb R^{N\times256}.
$$

FP32 下，百万原子的这部分数据约为

$$
10^6\times256\times4\;\mathrm{byte}
=1.024\;\mathrm{GB}\approx0.954\;\mathrm{GiB}.
$$

文件使用内存映射写入和读取。GPU 上同时存在的图只对应当前块，其大小主要由块宽、边界宽度和原子密度决定。固定这些量后，增加总原子数主要增加块数和磁盘特征数量。

对均匀体系，边界重复计算的粗略体积比例为

$$
\eta_{\mathrm{halo}}\approx\left(\frac{b+2H}{b}\right)^3.
$$

这个表达式解释了参数取舍：减小块宽能够降低单块显存，但会增加重叠区域的重复计算。实际耗时还受到邻居图构建、边裁剪和 GPU 利用率影响。

### 8.4 与普通单点入口的关系

百万原子入口直接使用完整体系的 MACE 特征，然后在代表位点周围建立 9 Å 几何环境供谱分支使用。它没有在这个 9 Å 小环境内重新运行 MACE。

普通 `pace_net.cli.eval_spectrum` 读取非周期 `feff.inp` 时，则在文件实际提供的原子集合上建立 MACE 图；如果调用模型接口输入周期结构，会按模型保存的 9 Å `cluster_radius` 提取局域结构。文件边界与完整体系给出的邻域可能不同，因此比较两种入口的谱时，需要同时考虑输入邻域。分块精度测试采用同一个完整构型的整图编码作为对照，比较的是计算方式本身带来的差异。

全体系编码完成后，接下来要决定哪些位点值得运行较昂贵的路径谱分支。无参考时按当前帧的环境相似性统一聚类；提供正常参考时，先区分正常热扰动与明显结构偏离，再分组聚类。

## 9 几何描述与可选的正常参考分类

### 9.1 每个位点的 20 个几何量

对每个原子，取最近的 14 个邻居，按距离从近到远排列。选择 14 是因为理想 BCC 的前两层近邻分别有 8 个和 6 个。几何向量由以下部分组成：

| 分量 | 数量 | 描述的结构信息 |
|---|---:|---|
| 排序后的近邻距离 r₁…r₁₄ | 14 | 前两层近邻的距离分布 |
| Q₂、Q₄、Q₆ | 3 | 邻居方向的排列 |
| 中心对称性量 C | 1 | 邻居是否接近相反方向成对出现 |
| BCC 径向残差 ε | 1 | 距离比例与理想 BCC 的差异 |
| 局域晶格常数 a_loc | 1 | 邻域整体的伸缩程度 |

令 vⱼ 为中心原子指向第 j 个邻居的向量，uⱼ=vⱼ/|vⱼ|。方向有序参数由 Legendre 多项式计算：

$$
Q_l=\sqrt{\max\!\left(
\frac1{14^2}\sum_{i=1}^{14}\sum_{j=1}^{14}
P_l(\mathbf u_i\cdot\mathbf u_j),0\right)},
\qquad l\in\{2,4,6\}.
$$

中心对称性量先枚举 91 个不同邻居对，计算 |vᵢ+vⱼ|²，再取最小的 7 项：

$$
C=\frac{\sum_{q=1}^{7}d_{(q)}}{\sum_{j=1}^{14}|\mathbf v_j|^2},
\qquad
\{d_{(q)}\}=\operatorname{sort}\{\|\mathbf v_i+\mathbf v_j\|^2:i<j\}.
$$

这是当前实现使用的简化对称性量：最小的 7 对允许共享邻居，并没有另外求解“每个邻居恰好配对一次”的匹配问题。

为了将整体伸缩与比例失真分开，定义理想 BCC 距离比例向量

$$
\mathbf t=[\underbrace{\sqrt3/2,\ldots,\sqrt3/2}_{8},
\underbrace{1,\ldots,1}_{6}].
$$

用最小二乘得到局域晶格常数，并计算归一化距离残差：

$$
a_{\mathrm{loc}}=\frac{\mathbf r\cdot\mathbf t}{\mathbf t\cdot\mathbf t},
\qquad
\epsilon_{\mathrm{BCC}}=
\sqrt{\frac1{14}\sum_{j=1}^{14}\left(\frac{r_j}{a_{\mathrm{loc}}}-t_j\right)^2}.
$$

这些量同时描述距离、方向和对称性，使程序能够识别删去邻居、局部剪切以及较强位移等不同变化。

### 9.2 无参考模式直接描述当前帧

省略 `--reference` 时，程序只计算输入构型的几何量，不执行正常 BCC 阈值分类。20 维几何量与 MACE 特征共同决定环境之间的距离；其中 BCC 径向残差和局域晶格常数作为连续数值使用。压缩、剪切和热位移造成的差异由当前帧的特征分布体现。

对于缺少同状态正常构型的冲击轨迹，可将需要分析的帧分别交给这一入口。每帧独立拟合标准化尺度、PCA 和聚类原型，类编号只对应本帧。当前入口读取第一帧，批量轨迹选择仍由调用方完成。

### 9.3 有参考模式的热扰动阈值

仅提供 `--reference` 时执行本节分类。正常参考结构提供相同温压条件下允许的波动范围。先取参考结构局域晶格常数的中位数 a_ref，再构造六个偏离量：

$$
\mathbf d_i=
\left[
Q_{2,i},\;
|Q_{4,i}-Q_4^{\mathrm{BCC}}|,\;
|Q_{6,i}-Q_6^{\mathrm{BCC}}|,\;
C_i,\;\epsilon_{\mathrm{BCC},i},\;
\left|\frac{a_{\mathrm{loc},i}}{a_{\mathrm{ref}}}-1\right|
\right].
$$

其中，前 14 个理想 BCC 邻居的 Q₄=0.0363696484，Q₆=0.5106882309。对每个偏离量，默认取正常参考中的 99.5% 分位值并乘 1.4，分别由 `thermal_quantile` 和 `threshold_factor` 配置。记二者为 q_th 与 f_th，则：

$$
\tau_j=f_{\mathrm{th}}\operatorname{Quantile}_{q_{\mathrm{th}}}
\{d_{i,j}^{\mathrm{reference}}\}.
$$

位点的畸变分数为

$$
s_i=\max_j\frac{d_{i,j}}{\tau_j},
\qquad
\mathrm{distorted}_i=\mathbb 1(s_i>1).
$$

只要其中一项超出阈值，该位点就进入畸变组。后续正常组和畸变组始终分开处理，避免数量众多的正常原子把缺陷附近位点吸收到正常类中。

这个标记表示“相对参考晶格发生明显偏离”。缺陷的具体类型由生成记录或额外结构分析确定。例如，螺位错与刃位错的身份使用 DXA 检查；聚类编号本身没有“空位类”或“刃位错类”的固定物理含义。正常参考也可能有少量热波动尾部位点超过阈值。

## 10 怎样把相似环境归为一类

### 10.1 将两种结构描述放在可比较的尺度上

MACE 特征和几何量的数值尺度不同。直接计算距离，会使数值较大的分量主导分类。无参考时，从全体原子均匀无放回抽取最多 `fit_samples` 个样本，默认 16,384 个。有参考时，按正常组和畸变组人口比例抽样，各非空组至少取 256 个、至多取该组全部原子，总目标为 `fit_samples`。用这批样本确定标准化尺度和分类原型。

对于第 q 个 MACE 标量通道，采用

$$
\widetilde h_{iq}=\frac{h_{iq}-\mu_q}{\sigma_q^*},
\qquad
\sigma_q^*=\max\!\left[
\operatorname{std}(h_{\cdot q}),\;
10^{-3}\sqrt{\operatorname{mean}_{i,q}(h_{iq}^2)}
\right].
$$

尺度下限防止理想晶格中接近零的通道把浮点噪声放大。再对这些标准化特征做主成分分析，默认保留累计方差至少 99.5% 的方向，由 `pca_variance` 配置。若保留矩阵为 P，模型特征部分为 Pᵀh̃ᵢ。

20 维几何向量 qᵢ 也逐列标准化，其尺度下限为该列平均绝对值的 10⁻³ 加 10⁻⁸。最终用于计算环境距离的向量是

$$
\mathbf x_i=
\left[
\frac{P^{\mathsf T}\widetilde{\mathbf h}_i}{\sqrt{256}};
\frac{\widetilde{\mathbf q}_i}{\sqrt{20}}
\right].
$$

这里仍除以原始 MACE 标量数 √256，而不是保留主成分数的平方根。该处理用于平衡两组描述的整体尺度。分类距离是这些无量纲特征的欧氏距离，不是原子间距离。

### 10.2 有参考时正常组保留一个统计类

有参考模式中，通过正常阈值的 BCC 位点合为一个正常类。该正常类仍包含热位移造成的连续结构差异，后面用多个代表覆盖这部分变化。因此，“只有一个正常类”并不意味着只计算一个正常位点的谱。无参考模式中，全部位点按下一节的方法参与聚类。

### 10.3 按环境差异分簇

无参考时全部样本、有参考时畸变组样本使用 BIRCH 得到原型。该方法用数量、向量和以及平方和概括一个子簇：

$$
\mathrm{CF}=(n,\mathbf L,S),
\qquad \mathbf L=\sum_i\mathbf x_i,
\qquad S=\sum_i\|\mathbf x_i\|^2.
$$

子簇中心和均方根半径为

$$
\boldsymbol\mu=\frac{\mathbf L}{n},
\qquad
R_{\mathrm{rms}}^2=\frac Sn-\|\boldsymbol\mu\|^2.
$$

`cluster-radius` 控制形成这些子簇时的半径阈值。默认值为 0.8，最新无参考验收使用这一数值；已有有参考百万缺陷基准使用 1.6。阈值越小，通常分得越细；阈值过大，则可能把需要分别表示的畸变环境合在一起。[BIRCH 原始论文](https://doi.org/10.1145/233269.233324)

得到原型后，程序还按原型之间的距离合并相近者：使用完全连接层次聚类，在 `cluster-radius/2` 处切分，再对每组原型取算术平均。随后对全部 N 个原子计算 xᵢ，无参考时在全部中心中、有参考时在所属正常或畸变组中分配给最近的中心；无参考模式的表达式为：

$$
c(i)=\arg\min_c
\|\mathbf x_i-\boldsymbol\mu_c\|^2.
$$

有参考模式在上式中将候选中心限制到与原子相同的正常或畸变组。`cluster_radius` 控制原型形成时的半径，不等于每个最终成员到中心距离的最大值。少见的环境在全部原子分配阶段可能离现有中心更远；报告中的最大分配距离和簇内均方半径用于观察这一情况。

到这一步，我们知道每个类有哪些原子、人口 N_c 是多少，但还没有决定用哪些位点计算谱。这正是下一步的任务。

## 11 从一个类中选择多个代表并确定权重

### 11.1 先形成候选集合

对第 c 类，从其 N_c 个原子中等概率无放回抽取 M_c 个候选：

$$
M_c=\min(N_c,M_{\max}).
$$

程序默认 M_max=2048；下文已有百万缺陷基准使用 4096。所有代表最终都从这些真实原子中选择，使用的是这些原子在完整构型中的坐标和已算好的 MACE 特征。

为了表达候选之间的相似程度，计算高斯核矩阵

$$
K_{ij}=\exp\!\left(-\frac{\|\mathbf x_i-\mathbf x_j\|^2}{\beta_c}\right),
$$

记 `equivalence_radius` 为 δ_eq，默认 0.03。β_c 是大于 δ_eq² 的候选两两平方距离的中位数。如果整个候选集合的最大距离小于 δ_eq，就只保留一个代表。

### 11.2 逐次选择能够补充已有代表的位点

先计算每个候选与整个候选分布的平均相似度：

$$
\mu_j=\frac1{M_c}\sum_{i=1}^{M_c}K_{ij}.
$$

已选择 t 个代表 r₁…rₜ 后，下一个代表按下面的分数选择：

$$
r_{t+1}=\arg\max_{j\in\mathcal U_t}
\left[(t+1)\mu_j-\sum_{s=1}^{t}K_{r_sj}\right].
$$

Uₜ 是仍可选择的候选集合。第一项偏向能够反映整体分布的位点，第二项扣除已有代表覆盖的部分。因此新的代表会补充尚未覆盖的环境，而不是反复选择同一类中心附近的原子。该做法采用核均值选点思想，通常称为 kernel herding。[方法来源](https://proceedings.mlr.press/r8/chen10a.html)

每选中一个位点，还会移除与它距离小于 δ_eq 的近等价候选。达到数量上限或没有剩余候选时停止。默认每类上限为 `representatives_per_cluster=128`。有参考模式可用 `normal_representatives` 单独设置正常类上限，未设置时同样为 128。已有有参考基准分别使用正常类 1024、其余每类 256；这些都是数量上限。

### 11.3 用非负权重恢复类内人口分布

代表位置确定后，它们不一定应当等权。例如某种环境在类内常见，另一种只占少量，二者对平均谱的贡献应该不同。程序通过非负最小二乘求权重：

$$
\boldsymbol\alpha^*=\arg\min_{\boldsymbol\alpha\ge0}
\left\{
\|K_{:,\mathcal R}\boldsymbol\alpha-\boldsymbol\mu\|_2^2
+M_c(\mathbf1^{\mathsf T}\boldsymbol\alpha-1)^2
\right\}.
$$

R 是已选代表的下标集合。第一项使代表集合尽量复现候选分布的相似度，第二项使权重和接近 1。求解后再次归一化，删除归一化权重不超过 10⁻⁸ 的代表，并对剩余权重重新归一化，因此最终

$$
\alpha_{cj}\ge0,\qquad\sum_j\alpha_{cj}=1.
$$

第 c 类中代表 j 的全体系权重为

$$
w_{cj}=\frac{N_c}{N}\alpha_{cj},
\qquad\sum_c\sum_jw_{cj}=1.
$$

`representative_masses` 保存 N_cα_cj，它是代表的有效人口，可以是非整数；`weights` 保存归一化后的 w_cj。

### 11.4 为什么一个统计类需要多个代表

统计类只是把一段相近的环境分布放在一起。类内仍可能存在不同的热位移、键长和角度组合。多个代表及其权重用于保留这段分布，从而减少为每一种细微差异单独建立类别的需要。

在已有有参考百万原子基准中，39 个统计类包含 1 个正常类和 38 个畸变类，最终有 7709 个非零权重代表。正常类用了 804 个代表，畸变类合计 6905 个。这两个数量分别回答“环境分布分成几组”和“实际要计算多少个位点谱”。

图 4 将这两个层次画在一起：左图中的每片点云是一类相似环境，右图在同一片点云内保留多个代表。代表的圆面积不同，表示它们承担的人口权重不同。

![图 4：一个统计类包含多个具有不同权重的真实代表位点](docs/assets/exafs_model/04_representatives.svg)

*图 4　分类与选代表的关系。图中点云、点数和权重为方法示意；实际计算在 PCA 与几何量组成的多维特征空间中完成。图中的正常／畸变分组对应有参考模式；无参考模式沿用类内选代表和赋权过程。*

## 12 代表谱计算和平均谱的形成

### 12.1 代表位点继续使用完整体系特征

对代表位点 a，程序读取已保存的 hₐ，同时从完整构型及周期镜像中收集 9 Å 内的坐标。直接谱分支使用 hₐ，6 Å 几何分支使用相应截断，径向核和路径分支使用 9 Å 几何范围。

路径环境、条件路径相位和顶点分支需要相同的三腿、四腿枚举。因此百万原子推理中使用 Numba 将这些统计合并在一次路径循环里，得到三组数组：

| 数组 | 每个位点的形状 | 用途 |
|---|---|---|
| 路径环境直方图 | 2×4×256 | 形成 392 维路径输入 |
| 条件相位直方图 | 2×5×256 | 形成条件路径谱方向 |
| 顶点角度直方图 | 63×256 | 形成顶点乘积项 |

CPU 线程并行准备不同代表的环境；GPU 按默认每批 32 个位点运行谱头。批量由 `prediction_batch_size` 或 `--prediction-batch-size` 设置，CPU 线程数由 `workers` 控制。

### 12.2 按真实人口求平均

最终代表平均谱为

$$
\overline\chi_{\mathrm{rep}}(k)
=\sum_c\frac{N_c}{N}
\sum_{j\in\mathcal R_c}\alpha_{cj}\widehat\chi_{cj}(k).
$$

在有参考模式下计算畸变子群平均谱时，只保留畸变类，并用畸变原子总数重新归一化：

$$
\overline\chi_{\mathrm{dist}}(k)
=\frac{\sum_{c\in\mathcal D}N_c\sum_j\alpha_{cj}\widehat\chi_{cj}(k)}
{\sum_{c\in\mathcal D}N_c}.
$$

计算整体平均谱时，不能把“正常环境平均谱”和“畸变环境平均谱”直接各占一半，除非两组人口确实相等。

图 5 使用已有有参考百万原子计算结果展示这一过程。正常组人口占 52.3283%，畸变组占 47.6717%；先在组内按代表权重求平均，再按这两个比例相加，就恢复了保存的全体系代表平均谱。

![图 5：正常组、畸变组和整个百万原子构型的 k² 加权 k 空间与 R 空间谱](docs/assets/exafs_model/05_weighted_average.svg)

*图 5　来自 `prediction_verified/spectra.npz` 与 `clusters.npz` 的实际预测结果。蓝线是该含缺陷构型内被判为正常的位点组平均，橙线是畸变组平均，深色线是全体系平均。R 空间先对原始 χ 做加权平均与复数变换，再取幅值；其计算公式见第 14 节。*

### 12.3 平均谱近似的误差来自哪里

令 μ_c(k) 是第 c 类所有位点的模型平均谱，μ̂_c(k) 是该类代表平均谱，则

$$
\overline\chi_{\mathrm{rep}}(k)-\overline\chi_{\mathrm{model}}(k)
=\sum_c\frac{N_c}{N}\bigl[\widehat\mu_c(k)-\mu_c(k)\bigr].
$$

再引入候选集合的平均谱 μ_c,cand，可以把类内误差分成两部分：

$$
\widehat\mu_c-\mu_c
=\underbrace{\widehat\mu_c-\mu_{c,\mathrm{cand}}}_{\text{代表对候选分布的近似}}
+\underbrace{\mu_{c,\mathrm{cand}}-\mu_c}_{\text{有限候选对整类的抽样误差}}.
$$

增加代表数量主要改善第一部分，增加候选数量主要改善第二部分。将差异很大的环境分成不同类，则减少了每个类需要表达的变化范围。核相似度由结构特征定义，最终平均谱精度仍由实际谱对照来检验。

这一目标是恢复总体平均谱，而不是为每个未预测原子指定一条完全相同的代表谱。一个代表可以帮助恢复某个类的平均贡献，同时类内单个位点之间仍有明显差异。

## 13 怎样检验计算是否准确

### 13.1 分开检查编码误差、代表近似误差和模型误差

整个流程包含三种不同的比较：

| 检验内容 | 对照对象 | 回答的问题 |
|---|---|---|
| 分块编码 | 同一完整构型的整图 MACE 特征 | 分块是否保留了核心原子所需的信息 |
| 代表平均 | 同一模型逐位点计算得到的平均谱 | 减少谱头计算位点后，平均结果改变多少 |
| 模型预测 | 相同局域结构的 FEFF 标签 | 模型学到的结构与光谱关系有多准确 |

前两项检验计算组织方式，第三项检验谱模型本身。把这三项分别记录，可以直接定位误差是在编码、平均近似，还是光谱预测中产生。

分块编码测试在小体系上比较每个原子的特征，包括周期、倾斜晶胞和非周期情形。对于平均谱，使用 k² 加权相对 L2 误差：

$$
\varepsilon_{\mathrm{mean}}=
\frac{\left\|\mathbf k^2\odot
(\overline{\boldsymbol\chi}_{\mathrm{rep}}-
\overline{\boldsymbol\chi}_{\mathrm{ref}})\right\|_2}
{\left\|\mathbf k^2\odot\overline{\boldsymbol\chi}_{\mathrm{ref}}\right\|_2}.
$$

这里 ⊙ 表示逐分量相乘。小体系可以把全部位点谱都计算出来，作为精确的模型平均参考；百万原子则通过独立抽样估计参考平均，并同时估计抽样误差。

### 13.2 无参考与有参考结果的独立抽样审计

审计根据预测结果是否含有 `distorted` 数组选择抽样方式。无参考模式从整个输入构型均匀无放回抽取 n=min(`--samples`, N) 个原子，默认 `--samples=65536`。只估计整体平均谱及其误差，不需要缺陷标签。

令 yᵢ=k²χ̂ᵢ，S_y 为抽样谱的样本协方差，无参考审计使用

$$
\widehat{\boldsymbol\mu}=\frac1n\sum_{i\in S}\mathbf y_i,
\qquad
\widehat\Sigma=\left(1-\frac nN\right)\frac{S_y}{n}.
$$

有参考模式沿用受控缺陷的分层审计，输入中需带有 `defect_tags` 和 `normal_control`。将总体划为若干层 h，第 h 层有 N_h 个原子，从中等概率无放回抽取 n_h 个。对于受控缺陷基准，分层同时使用缺陷生成标签、正常对照标记、几何判别和畸变强度，使少量缺陷核心也获得足够参考位点。各非空层按人口比例分配抽样数，并至少取 512 个；人口不足时取全层，所以实际样本数可超过 `--samples`。生成标签只在这一步用于验证，没有进入聚类和代表选择。

令 yᵢ=k²χ̂ᵢ 是抽样位点的模型谱，则参考平均为

$$
\widehat{\boldsymbol\mu}=
\sum_h\frac{N_h}{N}\overline{\mathbf y}_h,
\qquad
\overline{\mathbf y}_h=\frac1{n_h}\sum_{i\in S_h}\mathbf y_i.
$$

设样本协方差为 S_h，则参考均值协方差为

$$
\widehat\Sigma=
\sum_h\left(\frac{N_h}{N}\right)^2
\left(1-\frac{n_h}{N_h}\right)\frac{S_h}{n_h},
$$

$$
S_h=\frac1{n_h-1}\sum_{i\in S_h}
(\mathbf y_i-\overline{\mathbf y}_h)
(\mathbf y_i-\overline{\mathbf y}_h)^{\mathsf T}.
$$

因子 1−n_h/N_h 是有限总体修正。如果某层全部取样，其参考均值没有抽样误差，贡献为零。

程序从均值为零、协方差为 Σ̂ 的高斯分布抽取 4000 个扰动，获得误差区间。设这些扰动 L2 范数的 95% 分位值为 r₉₅，代表预测的加权向量为 μ_rep，则使用

$$
\varepsilon_{95}^{\mathrm{upper}}=
\frac{\|\boldsymbol\mu_{\mathrm{rep}}-\widehat{\boldsymbol\mu}\|_2+r_{95}}
{\|\widehat{\boldsymbol\mu}\|_2-r_{95}}
$$

作为保守近似上界。分母不为正时，上界记为无穷大，本次审计不能通过。无参考模式要求整体上界 ≤1%；有参考模式还要求畸变组上界 ≤2%。报告保存验收结果，未通过时以非零状态退出。区间反映位点抽样带来的不确定性，FEFF 对照误差按第 13.1 节的第三项另行评估。

### 13.3 参考分类与分簇粒度的检查

有参考模式的受控构型可以明确知道哪些原子靠近空位、剪切中心或强随机位移区，也可以标出远离缺陷的正常区域。对应指标为

$$
\mathrm{Recall}=\frac{\text{被标为畸变的缺陷核心原子数}}{\text{缺陷核心原子总数}},
\qquad
\mathrm{FPR}=\frac{\text{被标为畸变的正常对照原子数}}{\text{正常对照原子总数}}.
$$

分簇粒度则结合类别数量、簇人口、中心间距、簇内结构差异和实际谱误差一起判断。已有半径对照表明：在两组小体系上，半径 0.8 产生 402、403 类，半径 1.6 产生 23、30 类；继续增大到 2.0 时，校准体系的畸变子群平均谱误差达到 3.718%。这些结果对应已有有参考基准的 1.6 参数选择。无参考模式以整体谱误差选择聚类半径和代表预算，最新验收结果见第 15.2 节。

“所有正常原子合成一类”只是算法设计，是否覆盖了正常热扰动，还要由类内代表数和平均谱误差来检验。

## 14 从平均谱得到 k 空间和 R 空间结果

平均谱输出之后，k 空间曲线直接计算为 y(k)=k²χ̄(k)。R 空间使用与训练一致的 Hann 窗和积分约定：

$$
\widetilde{\overline\chi}(R)=
\frac1{\sqrt{2\pi}}\int
k^2\overline\chi(k)W(k)e^{2ikR}\,\mathrm dk.
$$

通常绘制复数变换的幅值 |χ̃̄(R)|。变换没有做散射相位校正，因此峰所在的 R 位置不能直接当作真实原子间距。复数变换还保留了相位信息，判断细微谱差异时可以同时检查实部和虚部。[傅里叶变换说明](https://millenia.cars.aps.anl.gov/xraylarch/xafs_fourier.html)

平均应在取模之前完成，因为

$$
T\left(\sum_iw_i\chi_i\right)=\sum_iw_iT\chi_i,
\qquad
\left|\sum_iw_iT\chi_i\right|\ne\sum_iw_i|T\chi_i|.
$$

两种缺陷构型比较时，谱幅度降低和谱形变化可以分别量化。设 A(R) 是缺陷谱幅值，A₀(R) 是对照，先拟合一个整体幅度系数：

$$
a^*=\frac{\sum_{R\in[1,8]}A(R)A_0(R)}
{\sum_{R\in[1,8]}A_0(R)^2},
\qquad
E_{\mathrm{shape}}=
\frac{\|A-a^*A_0\|_{[1,8]}}{\|A\|_{[1,8]}}.
$$

a* 表示最佳整体缩放，剩余误差表示用一个常数仍不能解释的变化，例如不同峰的相对高度变化。主峰高度、峰位和半高宽则分别记录；当前对比脚本在 R=1.5–3.1 Å 寻找第一主峰，半高宽使用峰两侧绝对半峰高交点，不扣除基线。

四类缺陷对比使用相同父晶格位点的分层抽样，并保留各构型之间的相关性。空位被删除的父位点对总谱贡献为零，最终分母仍采用剩余吸收原子数。这样可以降低不同抽样位置对差谱的干扰。

## 15 当前计算结果及其含义

### 15.1 单个位点模型的 FEFF 测试结果

以下结果来自 1000 个留出测试样本。RMSE 是对所有样本和 k 点求均方根；R 区间误差使用第 7.5 节的复数变换相对误差。

| 指标 | 数值 |
|---|---:|
| χ 的 RMSE | 0.134062 |
| k²χ 的 RMSE | 0.466670 Å⁻² |
| R=0–3 Å 相对误差 | 3.370% |
| R=3–5 Å 相对误差 | 20.222% |
| R=5–7 Å 相对误差 | 35.006% |
| R=7–9 Å 相对误差 | 45.044% |
| E_far | 40.025% |

这组结果表明，当前模型在较近 R 区间的误差明显小于较远区间。较远峰的细微变化需要结合局域 FEFF 对照解释。下面的百万原子平均谱误差衡量另一件事：如何用较少谱头计算恢复这个模型的全位点平均。

### 15.2 最新无参考验收

2026 年 10 月 28 日的验收使用根目录默认配置：聚类半径 0.8、拟合样本上限 16,384、每类最多 128 个代表和 2048 个候选。19 项配置与聚类测试通过；相同缓存输入下，有参考模式修改前后的标签、代表、权重和统计结果完全一致。两种模式的命令行预测、配置优先级、有效配置保存及旧格式结果审计均通过。

小体系采用两组独立随机种子，每组包含热扰动 BCC、沿一个轴压缩 10%、局部剪切、空位和随机位移五种构型。先在校准组选择参数，再固定到独立组。校准组最大 k²χ 相对 L2 误差为 0.540%，独立组为 0.852%，均低于 1%。其中热扰动、单轴压缩和空位小体系保留了全部位点；剪切和随机位移构型使用较少代表。理想等价晶格只保留一个类和一个代表。

大体系使用下一节所述的同一独立随机缺陷构型，无需正常 BCC 参考：

| 指标 | 无参考验收结果 |
|---|---:|
| 原子数 | 1,000,000 |
| 类别数 | 986 |
| 代表位点数 | 83,488，占 8.35% |
| 独立均匀无放回抽样数 | 65,536 |
| 代表压缩误差点估计 | 0.413% |
| 保守近似 95% 误差上界 | 0.811% |
| 整体误差验收上限 | 1% |

本次默认配置直接通过校准组、独立组和百万体系审计。结果及配置保存在 `outputs/reference_free_20261028/`；其中 `acceptance_report.json` 汇总全部检查，`validation/report.json` 保存小体系明细，`million_audit/report.json` 保存大体系误差。

### 15.3 已有有参考百万原子基准

该基准使用聚类半径 1.6、正常类代表上限 1024、其余每类代表上限 256、候选上限 4096。在一个 80×80×80 的 BCC 周期盒中建立 1,024,000 个晶格位点，随机删除 24,000 个，剩余 1,000,000 个原子。每个原子加入独立的 0.04 Å 分量标准差位移，另有 256 个局部剪切区和 384 个额外随机位移区。缺陷和位移在整个盒中独立生成，没有平铺一个含缺陷小胞。

最近 14 个距离按 10⁻⁵ Å 分辨率量化后，有 1,000,000 个不同描述子。最终几何判别得到 476,717 个畸变位点，分类得到 39 类，选择 7709 个代表。PCA 保留 31 个方向，累计保留方差约 99.530%。

| 检验项目 | 结果 |
|---|---:|
| 独立空位核心检出率 | 100% |
| 独立剪切核心检出率 | 99.966% |
| 独立随机位移核心检出率 | 99.916% |
| 正常对照区域误报率 | 0.069% |
| 两组 5359 原子小体系的完整平均谱误差 | 0.443%、0.355% |
| 百万体系整体平均谱误差点估计 | 0.526% |
| 整体误差保守近似 95% 上界 | 0.711% |
| 畸变子群平均谱误差点估计 | 1.201% |
| 畸变子群误差保守近似 95% 上界 | 1.677% |

百万体系参考使用独立抽取的 135,716 个位点，并按实际层人口加权。整体 1%、畸变子群 2% 的平均谱近似验收阈值均已满足。两组小体系的整图与分块 MACE 标量最大绝对差异分别为 1.04×10⁻⁵ 和 1.23×10⁻⁵。

### 15.4 两种验收配置的计算代价

两次百万原子计算均使用 RTX 5090 和 FP32 模型。下表分别对应第 15.2 节的无参考默认配置和第 15.3 节的有参考基准配置，类别数和耗时同时受模式与参数影响。

| 阶段 | 无参考默认配置 | 有参考基准配置 |
|---|---:|---:|
| 全体系 MACE 编码 | 211.85 秒 | 213.44 秒 |
| 几何描述及可选参考分类 | 25.62 秒 | 27.18 秒 |
| 聚类、代表选择与权重求解 | 59.81 秒 | 83.04 秒 |
| 代表位点谱计算 | 275.36 秒 | 29.86 秒 |
| 主流程合计，包含加载与输出 | 576.62 秒 | 357.43 秒 |
| 峰值 GPU 分配内存 | 12.03 GiB | 12.03 GiB |
| 独立审计 | 244.34 秒，65,536 位点 | 464.41 秒，135,716 位点 |

无参考验收用了更多代表位点，其谱头计算时间相应增加。`core_size` 控制编码分块；代表预算控制谱头调用数量；`prediction_batch_size` 控制每批处理的代表数。类内候选核矩阵为 M_c×M_c，增加候选数会按平方关系增加这一部分的存储和计算。

### 15.5 已有四类缺陷的谱比较

另一个对比使用共同的 1,057,536 位点 BCC V 晶格，分别构造空位、局部剪切、螺位错和刃位错，并与无缺陷结构比较。空位浓度为 2.34375%；剪切区域为 264 个，半径 8–18 Å、剪切系数 0.30–0.50；两种位错密度均约为 3.53×10¹⁵ m⁻²。构型共享同一逐位点热位移，均未做能量弛豫。

为了比较较弱的位错信号，最终图使用 38,131 个共享父位点的分层参考平均。结果如下。

| 缺陷 | 第一 R 峰高变化 | 去除整体幅度后的 R 谱形差异 |
|---|---:|---:|
| 空位 | −2.426% | 3.285% |
| 局部剪切 | −9.596% | 2.947% |
| 螺位错 | −0.407% | 0.897% |
| 刃位错 | −0.599% | 1.029% |

本组条件下，局部剪切造成最大的主峰衰减，空位造成最大的剩余谱形差异。这里的“谱形”主要表现为不同峰的相对强度改变。模型预测的新肩峰、峰分裂或细微位错差异，应继续用对应局域结构的 FEFF 谱进行判断；位点抽样区间与这项模型物理对照分别记录。

## 16 运行方法和参数选择

### 16.1 单个局域构型的谱

在服务器项目目录运行：

```bash
cd /root/shared-nvme/mace_v15_20261012

.venv/bin/python -B -m pace_net.cli.eval_spectrum \
  --model outputs/v15/v15_stage2/best.pt \
  --input pred_demo/train/struc_1/feff.inp \
  --output outputs/single_site_example/chi.dat \
  --device cuda
```

此入口使用 `feff.inp` 中标识的吸收原子。加 `--evaluate` 时才会读取相邻的 `chi.dat` 标签并输出对比结果。已有 checkpoint 包含模型重建所需配置和权重，推理不需要重新运行 FEFF，也不需要原训练特征缓存。

### 16.2 无参考的单帧平均谱

在服务器项目目录运行下例。输入应保留晶胞和 PBC 信息，例如使用扩展 XYZ；程序读取文件第一帧，输出目录使用新名称。

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

.venv/bin/python -B -m scripts.eval_environment_spectrum \
  --input outputs/independent_environment_20261026/million/structure.xyz \
  --config config.yaml \
  --output outputs/exafs_reference_free_example
```

省略 `--reference` 即采用无参考模式，报告中的 `clustering_mode` 为 `reference_free`。默认模型为 `outputs/v15/v15_stage2/best.pt`，也可由 `--model` 指定。已有完整构型直接输入；`--repeat` 默认是 `1 1 1`，用于需要扩胞的周期验证。

### 16.3 config.yaml 与参数优先级

根目录 `config.yaml` 提供以下 13 项聚类与推理参数。未指定 `--config` 时，程序根据脚本位置寻找项目根目录配置；指定其他 YAML 时读取所选文件。任务的输入、输出、模型路径、参考路径与重复倍数继续使用命令行参数。

```yaml
cluster_radius: 0.8
fit_samples: 16384
pca_variance: 0.995
equivalence_radius: 0.03
representatives_per_cluster: 128
candidates_per_cluster: 2048
normal_representatives: null
seed: 20261026
thermal_quantile: 0.995
threshold_factor: 1.4
core_size: 24.0
workers: 12
prediction_batch_size: 32
```

| 配置项 | 含义 |
|---|---|
| `cluster_radius` | BIRCH 特征空间半径，无长度单位 |
| `fit_samples` | 无参考抽样上限；有参考为总目标，各非空组至少取 256 个且受组人口限制 |
| `pca_variance` | PCA 累计方差保留比例 |
| `equivalence_radius` | 类内代表去重的特征空间距离，无长度单位 |
| `representatives_per_cluster` | 每类代表数上限 |
| `candidates_per_cluster` | 每类候选数上限 |
| `normal_representatives` | 正常类单独上限；null 时使用普通每类上限 |
| `seed` | 聚类拟合与候选抽样随机种子 |
| `thermal_quantile` | 正常参考阈值所用分位数 |
| `threshold_factor` | 正常参考阈值放大因子 |
| `core_size` | MACE 核心块目标宽度，单位 Å |
| `workers` | CPU 邻域查询和谱环境准备线程数 |
| `prediction_batch_size` | 谱头每批处理的代表数 |

优先级是**显式命令行参数 > 所选 YAML > 程序内默认值**。自定义 YAML 可以只填写需要调整的项。例如 YAML 中 `cluster_radius: 0.4`，同时传入 `--cluster-radius 0.6`，实际使用 0.6。所有配置项都有将下划线改成连字符的命令行选项，例如 `--fit-samples` 和 `--prediction-batch-size`。

入口检查未知键、类型和数值范围。`fit_samples` 为至少 2 的整数，`seed` 为非负整数；PCA 比例和参考分位数须在 0 与 1 之间。数量与计算尺寸取正值。无参考时不能设置 `normal_representatives`，`thermal_quantile` 和 `threshold_factor` 不参与计算。所选配置的来源写入报告，合并后的实际值保存为 `effective_config.yaml`。

训练配置继续使用 `configs/v15/` 及各训练输出中的 YAML。这里的 `cluster_radius` 是无量纲环境距离阈值；训练配置中的 `cluster_radius: 9.0` 是单点输入的空间半径，单位 Å。6 Å 编码截断、12 Å 完整感受野、9 Å 谱头范围及内部数值容差不由本配置调整。

### 16.4 有参考模式

需要正常／畸变分组时，额外提供与输入晶格状态和热扰动匹配的正常 BCC 构型。参考文件同样读取第一帧，报告模式为 `reference_calibrated`。复现已有有参考基准可使用：

```bash
.venv/bin/python -B -m scripts.eval_environment_spectrum \
  --input outputs/independent_environment_20261026/million/structure.xyz \
  --reference outputs/independent_environment_20261026/million/normal_reference.xyz \
  --cluster-radius 1.6 \
  --normal-representatives 1024 \
  --representatives-per-cluster 256 \
  --candidates-per-cluster 4096 \
  --output outputs/exafs_reference_calibrated_example
```

`--reference` 用于几何阈值校准；`--full-reference` 则接收包含逐位点 `spectra` 的 NPZ，用于计算平均谱近似误差。后者是光谱对照，不参与环境分类。

### 16.5 调参和独立验收

先在可逐原子计算的小体系上校准聚类半径和代表预算，再固定配置用于独立构型。现有无参考验证按代表上限 128、256 的顺序分别尝试半径 0.8、0.6、0.4；达到整体误差 ≤1% 后固定配置进入独立组。该顺序只在验证脚本中执行，普通预测不自动搜索参数。

类别确定后，可增加代表数和候选数改善类内均值近似。有参考模式还能单独提高正常类代表上限。实际代表数量同时受候选人口、等价去重和非零权重筛选影响。根据可用显存调整 `core_size` 和 `prediction_batch_size`，通过 `workers` 控制 CPU 并行度。

对无参考结果进行独立审计：

```bash
.venv/bin/python -B -m scripts.audit_environment_spectrum \
  --input outputs/independent_environment_20261026/million/structure.xyz \
  --prediction outputs/exafs_reference_free_example \
  --samples 65536 \
  --output outputs/exafs_reference_free_audit
```

该命令使用实际输入构型、保存的全体系特征和模型，重新计算抽样位点的谱。无参考时只输出整体误差；有参考时沿用缺陷标签分层，并输出整体及畸变组误差。

### 16.6 输出与完整数据流程

| 文件 | 保存内容 |
|---|---|
| `average_chi.dat` | 两列 k 与平均 χ(k)，未乘 k² |
| `spectra.npz` | `k`、代表谱 `representative_spectra`、平均谱 `average` |
| `scalar_features.npy` | N×256 的全体系 MACE 标量，按原子编号排列 |
| `geometry.npy` | N×20 的几何描述子 |
| `clusters.npz` | 类别编号、类人口、代表索引、有效人口和归一化权重 |
| `effective_config.yaml` | 本次实际生效的 13 项超参数 |
| `blocks.jsonl` | 各编码块的原子数、边数和时间 |
| `report.json` | 模式、模型和配置来源、实际参数、耗时、聚类统计和内存占用 |

有参考时，`clusters.npz` 另含 `distorted` 与 `distortion_scores`，报告另含 `gate` 和正常／畸变统计；无参考结果省略这些字段。读取平均谱可以直接使用：

```python
import numpy as np
k, chi = np.loadtxt("outputs/exafs_reference_free_example/average_chi.dat").T
k2chi = k**2 * chi
```

```text
合并命令行、所选 YAML 和程序默认值，保存实际配置
读取完整构型和 v15 权重；按参数决定是否读取正常参考
按核心区与 12 Å 邻域逐块计算全部原子的 MACE 特征
将每个原子的 256 维标量写回其原始编号，计算 20 维几何量
若有参考：校准阈值，划分正常／畸变组并按组抽样
若无参考：从全部原子均匀无放回抽样
用样本确定标准化与 PCA，并按模式建立聚类原型
无参考：全部位点分配到最近中心
有参考：正常位点进入正常类，畸变位点分配到畸变类
逐类抽取候选、选择代表并求非负权重
用完整 MACE 特征与 9 Å 几何环境分批计算代表 χ(k)
按类人口和类内权重合成平均 χ(k)，保存结果与运行报告
```

## 17 代码和数据对应关系

### 17.1 主要代码入口

| 内容 | 文件与主要对象 |
|---|---|
| 完整谱模型与损失 | [spectrum.py](pace_net/modules/spectrum.py)：`AtomicSpectrumMACE`、`WeightedRSpectrumLoss` |
| MACE 编码器 | [models.py](https://github.com/ACEsuit/mace/blob/v0.3.17/mace/modules/models.py)、[blocks.py](https://github.com/ACEsuit/mace/blob/v0.3.17/mace/modules/blocks.py)、[radial.py](https://github.com/ACEsuit/mace/blob/v0.3.17/mace/modules/radial.py) |
| 共享径向核 | [spectrum_kernel.py](pace_net/modules/spectrum_kernel.py)：`SharedRadialKernel` |
| 路径枚举和条件相位 | [spectrum_path.py](pace_net/modules/spectrum_path.py)：`PathPhaseResidual` |
| 复数顶点乘积 | [spectrum_path_vertex.py](pace_net/modules/spectrum_path_vertex.py)：`PathVertexKernel` |
| 训练流程 | [retrain_v15.py](scripts/retrain_v15.py)、[run_train_spectrum.py](pace_net/cli/run_train_spectrum.py) |
| 训练谱基和路径尺度 | [prepare_v15_retrain.py](scripts/prepare_v15_retrain.py) |
| FEFF 文件与图输入 | [spectrum.py](pace_net/data/spectrum.py)：`read_feff`、`build_spectrum_graph` |
| 全体系分块编码 | [chunked_encoder.py](pace_net/modules/chunked_encoder.py)：`iter_chunked_features` |
| 可选参考分类、聚类和权重 | [environment_clustering.py](pace_net/modules/environment_clustering.py) |
| 周期局域环境与代表谱 | [environment_spectrum.py](pace_net/modules/environment_spectrum.py)：`EnvironmentIndex`、`predict_sites` |
| 合并路径统计 | [spectrum_statistics.py](pace_net/modules/spectrum_statistics.py)：`path_statistics` |
| 聚类与推理配置 | [config.yaml](config.yaml)：13 项可修改参数 |
| 配置与聚类测试 | [test_environment_clustering.py](tests/unit/test_environment_clustering.py) |
| 两种模式的小体系验收 | [validate_environment_spectrum.py](scripts/validate_environment_spectrum.py) |
| 百万原子主入口 | [eval_environment_spectrum.py](scripts/eval_environment_spectrum.py) |
| 独立抽样精度检验 | [audit_environment_spectrum.py](scripts/audit_environment_spectrum.py) |
| k 与 R 空间变换 | [eval_spectrum.py](pace_net/cli/eval_spectrum.py)：`fourier_transform` |

### 17.2 本文数字的来源

- 模型配置与训练阶段：[最终配置](outputs/v15/v15_stage2/config.yml)、[准备统计](outputs/v15/preparation.json)，以及 `best.pt` 保存的配置和训练元数据。
- 单点模型测试误差：[测试报告](outputs/v15/test_metrics.json)。
- 最新无参考实现与验收：[总报告](outputs/reference_free_20261028/acceptance_report.json)、[小体系报告](outputs/reference_free_20261028/validation/report.json)、[百万预测报告](outputs/reference_free_20261028/million/report.json)、[独立审计报告](outputs/reference_free_20261028/million_audit/report.json)。
- 已有有参考百万独立缺陷性能：[主流程报告](outputs/independent_environment_20261026/prediction_verified/report.json)。
- 已有有参考百万独立缺陷平均谱精度：[独立参考报告](outputs/independent_environment_20261026/audit_final/report.json)。
- 四类缺陷比较：[对比报告](outputs/defect_types_20261026/comparison/report.json)。
- 构型生成、DXA、运行记录与复现步骤：[服务器记录](SERVER_TRAINING.md)。

### 17.3 常用符号

| 符号 | 含义 |
|---|---|
| N、N_c | 全体系吸收原子数、第 c 类人口 |
| a、i、j | 吸收原子或普通原子编号 由所在公式说明 |
| k、R | 光电子波数、EXAFS 傅里叶变换坐标 |
| r_c、H、b | MACE 每层截断、边界邻域宽度、核心块目标宽度 |
| hₐ、g₆、g₉、pₐ | MACE 标量、6 Å 几何、9 Å 径向、路径环境特征 |
| zₐ、uₐ | 697 维组合输入、64 维残差隐藏向量 |
| R_p、d_p、ℓ_pv | 有效半路径长度、反向路径重复因子、路径段长度 |
| T、Q | 光谱傅里叶变换矩阵、训练损失二次型矩阵 |
| xᵢ | 用于环境分类的标准化组合特征 |
| q_th、f_th、δ_eq | 参考分位数、阈值因子、等价距离 |
| M_c、α_cj、w_cj | 候选数、类内代表权重、全体系代表权重 |
| μ̂、Σ̂ | 独立抽样得到的参考均值及其协方差 |

这些符号连接了两个层次的计算：Fθ 根据一个位点的环境输出谱，w_cj 则决定这些局域谱怎样组成整个构型的平均结果。
