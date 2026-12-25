# 附录　读公式时需要的几种推理

这门课假定读者学过概率、微积分和线性代数。强化学习的式子用到的数学大多在这些范围内，读起来的困难主要来自同一个式子里常有几个对象同时在变。策略决定访问到哪些数据，价值估计出现在它自己的更新目标里；到第 9 章以后，特征和参数也随学习改变。只看符号的形状，容易把真值、估计和目标混为一谈，把对一个分布的平均当成对另一个分布的平均。读每个式子时先回答三个问题：哪些量是随机的，对哪个分布求平均，这一次更新把哪些量当作固定的。

每条推导都依赖前提，例如 $\gamma<1$、查表能力或离策略覆盖条件。撤去一个前提，原证明不再成立，要换用别的工具，如差分 Bellman 方程或投影不动点方程。本附录与课件附录“主要推导”的三页对应，按这三个问题整理全课反复使用的核心推理。前三节涵盖表格方法的基础：区分真值、估计与更新目标（第 3、5 章），用条件期望把求和改写成采样平均（第 3、5 章），用重要性采样更换采样分布（第 6 章）。第四节“方程、迭代与随机更新”用算子的不动点、收缩与投影分析迭代及致命三元组（第 4、9 章）。随后两节讨论对数导数、策略梯度定理与性能差异引理（第 11–12 章），以及撤去折扣、单步、免费信息与重置前提后的持续流与探索推理（第 2、16、19、20–21、25–26 章）。再往后两节列出全课常用符号与英文缩写。

## 真值、估计与更新目标

强化学习里的每一次更新都牵涉三个数，它们的记号相近，含义不同。

::: {.definition title="真值、估计与更新目标"}
- **真值** $v_\pi(s)\triangleq\mathbb E_\pi[G_t\mid S_t=s]$ 由环境的转移分布与固定策略 $\pi$ 共同确定，是一个条件期望（第 3 章 3.3 节）。它不随学习改变。
- **估计** 是学习者当前保存的数：表格情形记 $V(s)$，函数逼近记 $\hat v(s;\mathbf w)$（第 9 章）。它随更新改变。
- **更新目标** $Y_t$ 是这一步实际算出、让估计向它靠拢的数，例如完整回报 $G_t$，或一步自举目标 $R_{t+1}+\gamma V(S_{t+1})$。它通常是随机变量。
:::

三者的关系由更新目标的条件期望决定。若 $\mathbb E[Y_t\mid S_t=s]=v_\pi(s)$，就说 $Y_t$ 是 $v_\pi(s)$ 的无偏目标，对它取样本平均可以估计真值。蒙特卡洛方法的目标 $G_t$ 满足这一条，因为这正是 $v_\pi$ 的定义（第 5 章 5.1 节）。

一步自举目标的条件期望要另算。记 Bellman 期望算子

$$(\mathcal T_\pi V)(s)\triangleq\sum_a\pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)\,[r+\gamma V(s')],$$

它把任意一张价值表 $V$ 映成另一张表。固定 $V$，在 $S_t=s$ 的条件下，$A_t$ 按 $\pi(\cdot\mid s)$ 抽取，$(S_{t+1},R_{t+1})$ 按 $p(\cdot,\cdot\mid s,A_t)$ 抽取，于是

$$\mathbb E_\pi\big[R_{t+1}+\gamma V(S_{t+1})\mid S_t=s\big]=(\mathcal T_\pi V)(s).$$

右边一般不等于 $v_\pi(s)$。$V$ 在 $s$ 的各个后继状态上等于真值时，两者相等；真值本身满足 $\mathcal T_\pi v_\pi=v_\pi$，这就是第 3 章的 Bellman 期望方程。所以，蒙特卡洛与时序差分在回归两种不同的东西：前者回归真值，后者回归用当前估计算出的一步期望。第 5 章 5.5 节的批量实验说明，在同一份有限数据上，这两种回归会停在不同的解上。

::: {.example title="泥地中的一步目标"}
第 4 章 4.1 节的泥地任务里，固定策略在状态 $\mathrm{S4}$ 总选向上，$\gamma=.9$。以概率 $.1$ 进入终点 $G$ 并得奖励 $1$，以概率 $.9$ 留在原地、奖励为 $0$。设当前估计 $V(\mathrm{S4})=.5$，终点 $V(G)=0$。

1. 成功分支的一步目标是 $1+.9\cdot0=1$。
2. 停留分支的一步目标是 $0+.9\cdot.5=.45$。
3. 目标的条件期望是 $.1\cdot1+.9\cdot.45=.505$，这就是 $(\mathcal T_\pi V)(\mathrm{S4})$。

真值要满足 $u=.1+.81u$，解得 $v_\pi(\mathrm{S4})=10/19$。一次 TD 更新使 $V(\mathrm{S4})$ 向 $.505$ 靠近，而非直接指向 $10/19$；只有反复更新、使估计本身逐步调整，序列才会收敛至真值（第 4 章 4.1、4.2 节）。
:::

::: {.pitfall title="单样本误差小不等于估计接近真值"}
一个样本的误差 $Y_t-V(S_t)$ 很小，只说明本次目标与当前预测接近。若目标本身由有偏的估计构造，两者可以都离真值很远。
:::

## 条件期望怎样把求和变成采样

设离散随机变量 $X$ 服从分布 $p$，期望定义为

$$\mathbb E_p[f(X)]=\sum_xp(x)f(x).$$

计算它有两条路。若能列出所有 $x$ 和对应的 $p(x)$，可以直接求和，这是动态规划使用模型的方式（第 4 章）。若只能从 $p$ 采样，可以取独立样本 $X_1,\ldots,X_N$ 的平均 $\frac1N\sum_if(X_i)$。它的期望等于 $\mathbb E_p[f(X)]$；方差有限时，由独立性得

$$\operatorname{Var}\Big[\frac1N\sum_{i=1}^Nf(X_i)\Big]=\frac{\operatorname{Var}_p[f(X)]}{N},$$

所以误差的标准差按 $1/\sqrt N$ 缩小。这是蒙特卡洛与时序差分不需要模型的原因：它们用实际经验中的样本代替对后果的枚举（第 5 章 5.1、5.2 节）。

多步问题的随机性是逐步产生的：先有 $X$，再在 $X$ 的条件下产生 $Y$。全期望公式

$$\mathbb E[f(X,Y)]=\mathbb E_X\big[\mathbb E[f(X,Y)\mid X]\big]$$

允许我们先对后一步取条件期望，再对前一步平均。它的证明只是把联合分布写成 $p(x,y)=p(x)p(y\mid x)$ 后交换求和次序。Bellman 方程正是这样得到的：回报写成 $G_t=R_{t+1}+\gamma G_{t+1}$，先在 $(S_t,A_t,S_{t+1},R_{t+1})$ 的条件下对 $G_{t+1}$ 取期望得到 $v_\pi(S_{t+1})$（这一步用到马尔可夫性质），再依次对环境后果和动作平均（第 3 章 3.3 节）。动态规划在每一层都精确求和；时序差分只在第一层用一个样本，后面各层用当前估计代替；蒙特卡洛在每一层都用样本。这三种做法的区别是第 5 章本章小结中统一视角的出发点。

## 重要性采样

有时我们想要 $\mathbb E_p[f(X)]$，手上的样本却来自另一个分布 $q$。典型情形是离策略学习：要评价目标策略 $\pi$，数据却由行为策略 $b$ 产生（第 6 章 6.7 节）。这需要严格的**绝对连续性（覆盖或支持条件）** $\pi \ll b$，即对任意状态–动作对，凡满足 $\pi(a\mid s)>0$（更一般地，$p(x)f(x)\ne 0$）的位置必有 $b(a\mid s)>0$（$q(x)>0$）。在此前提下有

$$\mathbb E_p[f(X)]=\sum_xp(x)f(x)=\sum_xq(x)\frac{p(x)}{q(x)}f(x)=\mathbb E_q\Big[\frac{p(X)}{q(X)}f(X)\Big].$$

比率 $p(x)/q(x)$ 称为重要性比。它的作用是更换平均所针对的分布；若样本本来就来自 $p$，直接取平均即可，不需要它。换分布不改变期望，却会改变方差，而且方向取决于 $q$ 与 $p\lvert f\rvert$ 是否相配。

::: {.pitfall title="单步 Q-learning 不依赖重要性采样"}
第 6 章的核心离策略算法 Q-learning 并不依赖重要性采样。整条轨迹的重要性比率 $\rho_{t:T-1}=\prod_{k=t}^{T-1}\frac{\pi(A_k\mid S_k)}{b(A_k\mid S_k)}$ 主要用于**离策略蒙特卡洛**与**离策略多步 TD**；单步 Q-learning 在后继状态 $S_{t+1}$ 处直接以最大化运算 $\max_{a'} Q(S_{t+1},a')$ 构造自举目标，该目标直接对应贪心目标策略而不依赖行为策略对下一步动作的抽样，因此无需重要性采样比率（但仍需行为策略 $b$ 持续访问全部状态-动作对以保证收敛）。
:::

::: {.example title="同一个期望，两种方差"}
取 $X\in\{0,1\}$，$p(0)=p(1)=1/2$，$f(x)=x$，于是 $\mathbb E_p[f]=1/2$，直接采样的方差 $\operatorname{Var}_p[f]=1/4$。

- 若 $q(1)=3/4$，则 $f=1$ 处的比率为 $2/3$。加权样本只在 $X=1$ 时非零，二阶矩为 $\tfrac34\cdot(2/3)^2=1/3$，方差 $1/3-1/4=1/12$，比直接采样小。
- 若 $q(1)=1/4$，则 $f=1$ 处的比率为 $2$。二阶矩为 $\tfrac14\cdot2^2=1$，方差 $1-1/4=3/4$，是直接采样的 3 倍。

两种 $q$ 给出的期望都是 $1/2$。$q$ 在 $f$ 大的地方放更多概率时方差变小，放更少概率时方差变大。
:::

在多步问题中，一条轨迹的比率是逐步动作比率的乘积 $\prod_k\pi(A_k\mid S_k)/b(A_k\mid S_k)$，环境的转移概率在分子分母中相消，所以不需要模型。乘积的方差会随步数增长，这是第 6 章 6.7 节与该章补充阅读讨论加权重要性采样、逐决策比率的原因。动作比率只修正动作的分布；按 $b$ 访问到的状态分布与按 $\pi$ 的不同，这一差别在第 9 章 9.3、9.4 节变得关键。

## 方程、迭代与随机更新

讨论一种算法会不会收敛时，要分开三个层次的对象。

1. **方程** $v=\mathcal T_\pi v$ 规定固定策略的价值必须满足的关系，$v_\pi$ 是它的解，即算子 $\mathcal T_\pi$ 的不动点。
2. **迭代** $V_{k+1}=\mathcal T_\pi V_k$ 是求这个解的一种计算方法，每一步用模型精确求和（第 4 章 4.1 节）。
3. **随机更新** $V(S_t)\leftarrow V(S_t)+\alpha_t\big[R_{t+1}+\gamma V(S_{t+1})-V(S_t)\big]$ 是只用有限经验实现迭代的一种方式，每一步只用一个样本、只改一个表项（第 5 章 5.2 节）。

方程有解，说明存在明确的收敛目标；迭代是否收敛到该目标，需要另行证明。随机更新是否收敛，还须进一步处理采样噪声与步长衰减条件，因此前一层的结论不能直接当作后一层的结论。常用的步长条件是 Robbins–Monro 条件：对每个状态按其更新次数 $n$ 计，$\sum_n\alpha_n=\infty$ 且 $\sum_n\alpha_n^2<\infty$。第一式使估计能从任意初值走到目标，第二式使噪声的累积方差有限。$\alpha_n=1/n$ 满足两式，对应样本平均；常数步长不满足第二式，估计在目标附近波动，但能跟踪变化的目标（第 2、5 章）。

第二层的标准工具是最大范数 $\|x\|_\infty=\max_s|x(s)|$ 下的收缩。对任意两张表 $U,V$，奖励项相消，剩下的是后继差值的加权平均再乘 $\gamma$：

$$|(\mathcal T_\pi U)(s)-(\mathcal T_\pi V)(s)|=\gamma\Big|\sum_{a,s',r}\pi(a\mid s)p(s',r\mid s,a)[U(s')-V(s')]\Big|\le\gamma\|U-V\|_\infty.$$

不等号用到权重非负且总和为 1。对所有 $s$ 取最大值，得 $\|\mathcal T_\pi U-\mathcal T_\pi V\|_\infty\le\gamma\|U-V\|_\infty$。取 $U=v_\pi$ 并反复使用，得到

$$\|\mathcal T_\pi^k V - v_\pi\|_\infty \le \gamma^k \|V - v_\pi\|_\infty.$$

这一几何收敛保障由一般完备度量空间上的 Banach 压缩映射不动点定理直接确立：

::: {.theorem title="定理 0.1 Banach 压缩映射不动点定理"}
设 $(\mathcal X, \|\cdot\|)$ 为完备赋范空间，算子 $T:\mathcal X\to\mathcal X$ 为 $\gamma$-压缩映射（$0\le\gamma<1$），即对任意 $U,V\in\mathcal X$ 满足 $\|TU - TV\|\le\gamma\|U - V\|$。则 $T$ 在 $\mathcal X$ 中存在唯一不动点 $x^*=Tx^*$，且任取初值 $x_0\in\mathcal X$，迭代序列 $x_{k+1}=Tx_k$ 满足几何收敛上界
$$\|x_k-x^*\|\le\frac{\gamma^k}{1-\gamma}\|x_1-x_0\|\xrightarrow{k\to\infty} 0.$$
:::

<details class="proof">
<summary>完整证明：定理 0.1（Banach 压缩映射不动点定理）</summary>

对任意 $k\ge 1$，由归纳法可得相邻两步差界 $\|x_{k+1}-x_k\|=\|Tx_k-Tx_{k-1}\|\le\gamma\|x_k-x_{k-1}\|\le\gamma^k\|x_1-x_0\|$。于是对任意 $m>k\ge 0$，由三角不等式与几何级数求和有

$$\|x_m-x_k\|\le\sum_{j=k}^{m-1}\|x_{j+1}-x_j\|\le\|x_1-x_0\|\sum_{j=k}^{m-1}\gamma^j\le\frac{\gamma^k}{1-\gamma}\|x_1-x_0\|.$$

因为 $0\le\gamma<1$，右端随 $k\to\infty$ 趋于 $0$，故 $\{x_k\}$ 为 Cauchy 序列。由 $\mathcal X$ 完备性，存在极限 $x^*=\lim_{k\to\infty}x_k\in\mathcal X$。又因压缩映射必一致连续，对 $x_{k+1}=Tx_k$ 两端取极限得 $x^*=Tx^*$，从而存在不动点。若存在另一不动点 $y^*=Ty^*$，则 $\|x^*-y^*\|=\|Tx^*-Ty^*\|\le\gamma\|x^*-y^*\|$，因 $1-\gamma>0$ 必有 $\|x^*-y^*\|=0$，即 $x^*=y^*$（唯一性）。最后在 Cauchy 界中固定 $k$ 并令 $m\to\infty$，由此可得 $\|x_k-x^*\|\le\frac{\gamma^k}{1-\gamma}\|x_1-x_0\|$。$\square$

</details>

由此可得迭代序列 $V_k=\mathcal T_\pi^k V_0$ 满足 $\|V_k-v_\pi\|_\infty\le\gamma^k\|V_0-v_\pi\|_\infty$。有界函数空间在 $\|\cdot\|_\infty$ 下完备；单步奖励有界时，$\mathcal T_\pi$ 把有界函数映为有界函数。于是当 $0\le\gamma<1$ 时定理 0.1 适用：误差按几何速度趋于零，且不动点唯一。第 4 章 4.2 节给出完整证明以及由相邻两轮改变量推出的停止准则。

::: {.remark title="函数逼近、投影不动点与致命三元组"}
参数共享时，$\mathcal T_\pi\hat v$ 一般不在可表示的函数集合里，需要再投影回去，线性逼近下的期望不动点满足投影 Bellman 方程 $\Phi \mathbf w = \Pi_d \mathcal T_\pi \Phi \mathbf w$。投影 $\Pi_d$ 按状态权重 $d$ 下的加权二范数定义，最大范数收缩论证不再适用。线性逼近且按同策略平稳分布加权（$d = d_\pi$）时，复合算子 $\Pi_{d_\pi}\mathcal T_\pi$ 在加权二范数 $\|\cdot\|_{d_\pi}$ 下是 $\gamma$-收缩（[Tsitsiklis 与 Van Roy，1997](https://doi.org/10.1109/9.580874)）。第 9 章用平均更新的常微分方程 $\dot{\mathbf w}=\mathbf b_0-\mathbf A\mathbf w$ 分析线性 TD：$\mathbf A+\mathbf A^\top$ 正定时，它的解趋于投影不动点 $\mathbf A^{-1}\mathbf b_0$。换成其他权重（$d \ne d_\pi$），收缩与正定都不再有保证。函数逼近、自举与离策略三者同时出现，称为**致命三元组（Deadly Triad）**。此时即便投影不动点存在，半梯度 TD 参数也可能发散至无穷大，典型反例见第 9 章 9.4 节的 **Baird 七星反例**与两状态发散反例。
:::

## 对数导数

设概率 $p_{\boldsymbol\theta}(x)$ 依赖参数向量 $\boldsymbol\theta$，对 $\boldsymbol\theta$ 可微且为正。由 $\nabla\log p=\nabla p/p$，

$$\nabla_{\boldsymbol\theta}p_{\boldsymbol\theta}(x)=p_{\boldsymbol\theta}(x)\,\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x).$$

若 $F(x)$ 不依赖 $\boldsymbol\theta$，并且微分与求和可以交换（有限个 $x$ 时总可以），

$$\nabla_{\boldsymbol\theta}\sum_xp_{\boldsymbol\theta}(x)F(x)=\sum_xp_{\boldsymbol\theta}(x)F(x)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x)=\mathbb E_{p_{\boldsymbol\theta}}\big[F(X)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)\big].$$

这个变形没有作任何近似，它只把精确梯度写成了对当前分布的期望，于是可以用当前策略产生的样本去估计。若 $F$ 本身也依赖 $\boldsymbol\theta$，右边还要加上 $\mathbb E_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta}F_{\boldsymbol\theta}(X)]$。

::: {.example title="两个结果的分布"}
取 $x\in\{0,1\}$，$p_\theta(1)=\sigma(\theta)=1/(1+e^{-\theta})$。因为 $\sigma'=\sigma(1-\sigma)$，有 $\nabla_\theta\log p_\theta(1)=1-\sigma$，$\nabla_\theta\log p_\theta(0)=-\sigma$。代入右边，

$$\sigma F(1)(1-\sigma)+(1-\sigma)F(0)(-\sigma)=\sigma(1-\sigma)\,[F(1)-F(0)],$$

与直接对 $\sigma F(1)+(1-\sigma)F(0)$ 求导的结果相同。
:::

取 $F\equiv1$ 得**评分函数条件零均值**恒等式：$\mathbb E_{a\sim\pi_{\boldsymbol\theta}(\cdot\mid s)}[\nabla_{\boldsymbol\theta}\log\pi_{\boldsymbol\theta}(a\mid s)]=\nabla_{\boldsymbol\theta}1=\mathbf 0$。这一恒等式对策略优化导出两条核心结果：

1. **策略梯度定理（Policy Gradient Theorem，第 11 章）**：对多步序贯目标 $J(\boldsymbol\theta)$ 求导时，表面上须同时对策略分布与状态访问分布 $d_{\pi_{\boldsymbol\theta}}$ 求导。递归展开后，环境转移与状态访问分布的导数恰好消去，得到精确无偏表达式
   $$\nabla_{\boldsymbol\theta} J(\boldsymbol\theta)=\frac{1}{1-\gamma}\,\mathbb E_{s\sim d_{\pi_{\boldsymbol\theta}},\,a\sim\pi_{\boldsymbol\theta}(\cdot\mid s)}\Big[\nabla_{\boldsymbol\theta}\log\pi_{\boldsymbol\theta}(a\mid s)\,\big(q_{\pi_{\boldsymbol\theta}}(s,a)-\beta(s)\big)\Big].$$
   其中 $d_{\pi_{\boldsymbol\theta}}$ 是归一化的折扣占用分布，系数 $1/(1-\gamma)$ 由归一化而来。任意仅依赖状态的基线 $\beta(s)$（为与行为策略 $b$ 区分，全书基线不记作 $b$）乘以评分函数后的条件期望恒为零，因此**加入基线不引入偏差，却能降低梯度估计方差**。特别地，取 $\beta(s)=v_{\pi_{\boldsymbol\theta}}(s)$ 便得到优势函数 $A_\pi(s,a)=q_\pi(s,a)-v_\pi(s)$，这也是行动者–评论者方法的核心构造。
2. **性能差异引理（Performance Difference Lemma，[Kakade & Langford，2002](https://homes.cs.washington.edu/~sham/papers/rl/aoarl.pdf)；第 11–12 章）**：对任意两个策略 $\pi,\pi'$，其折扣目标之差精确满足
   $$J(\pi')-J(\pi)=\frac{1}{1-\gamma}\,\mathbb E_{s\sim d_{\pi'},\,a\sim\pi'(\cdot\mid s)}\big[A_\pi(s,a)\big].$$
   该引理把第 4 章的表格策略改进定理推广到了参数化与近似情形：只要新策略在自身访问分布下使旧优势期望为正，即可保证改进。当 $\pi'$ 与 $\pi$ 的散度受限时，可用旧分布 $d_\pi$ 近似 $d_{\pi'}$，TRPO 的单调改进界由此出发；PPO 改用截断代理目标，没有同样的保证。

## 持续流与探索的四个扩展推理

撤去折扣、单步、免费信息、可重置与免费充分采样五项默认条件后，课程第二、三部分反复依赖以下四条扩展关系：

1. **单链差分 Bellman 方程（撤去 $\gamma<1$，第 16 章）**：有限状态下，单链指固定策略时只有一个常返类，可以另有暂态状态。此时平稳分布 $d_\pi$（满足 $d_\pi^\top P_\pi=d_\pi^\top$ 的概率向量）唯一，等于各状态的长期访问频率。在单链或遍历（unichain/ergodic）持续 MDP 中，所有起点共享同一标量平均奖励率 $r(\pi)$，差分价值向量 $\tilde{\mathbf v}_\pi$ 满足
   $$\tilde{\mathbf v}_\pi = \mathbf r_\pi - r(\pi)\mathbf 1 + P_\pi \tilde{\mathbf v}_\pi,$$
   其中粗体向量 $\mathbf r_\pi$ 的分量为各状态一步期望即时奖励，须与标量 $r(\pi)$ 严格区分。该方程仅将 $\tilde{\mathbf v}_\pi$ 确定到一个加性常数。
2. **选项 SMDP 一步更新（撤去每步一决策，第 20–21 章）**：执行选项（option）$o$ 持续随机步数 $K_o$ 且满足 $\mathbb E[K_o]<\infty$ 时，其差分状态-动作价值满足
   $$\tilde q_\pi(z,o)=\mathbb E\Big[\sum_{k=1}^{K_o}R_{t+k}-K_o\,r(\pi)+\tilde v_\pi(Z_{t+K_o})\,\Big|\,Z_t=z,\Omega_t=o\Big].$$
   随机持续步数 $K_o$ 必须落在期望算子之内，不能写成确定性扣除。
3. **带代价的净信息价值（撤去信息免费，第 25 章）**：由 $\max$ 的凸性与 Jensen 不等式，先观测信号 $Y$ 再决策的期望回报不低于直接决策。若获取观测信号或主动探索须付出代价 $c$，仅当净收益满足
   $$\mathbb E\big[\max_a \mathbb E[G_a\mid Y]\big] - c \ge \max_a \mathbb E[G_a]$$
   时，发起主动观测才合算。
4. **有限样本探索遗憾界与单条经验流配对差方差（第 2、26 章）**：在未知环境中探索必然付出样本损耗。$K$ 臂赌博机在 $T$ 步内面临 $\Omega(\sqrt{KT})$ 的极小极大遗憾下界，UCB 等算法可达到次线性上界 $\mathrm{Reg}_T = O(\sqrt{KT\ln T})$。这一将试错损耗计入总分的思想与第 26 章单条经验流全生命期评测相一致。在世界不可重置时，比较两个学习器 $X,Y$ 的配对差 $\Delta=X-Y$ 方差满足
   $$\operatorname{Var}(\Delta)=\operatorname{Var}(X)+\operatorname{Var}(Y)-2\operatorname{Cov}(X,Y).$$
   与独立比较相比，配对差的方差更小，当且仅当 $\operatorname{Cov}(X,Y)>0$。让两个学习器共享同一外生随机源，是得到正相关的常用办法；是否正相关，要用数据检验。

## 全课常用符号

下表汇总全课反复出现的统一记号，与 `TERMINOLOGY.md` 严格一致。各章若临时使用局部记号（例如 $\kappa$ 的局部含义），均在该章首次出现处显式定义。

| 记号 | 含义 | 容易混淆的对象与注意事项 |
|---|---|---|
| $O_t$ | 第 $t$ 步接收的观测 | 观测一般不具有马尔可夫性 |
| $H_t$ | 决策时的完整交互历史 $(O_0,A_0,R_1,\ldots,O_t)$ | 一般无法完整存储；全书差分价值记 $\tilde v_\pi$，不与历史 $H_t$ 冲突 |
| $S_t,\mathcal{S}$ | 第一、二部分的马尔可夫状态，或环境的潜在状态空间 | 环境潜在状态智能体通常不可直接观测；严格区分时智能体状态记作 $Z_t$ |
| $Z_t,\mathcal{Z}$ | 智能体状态（由智能体维护的内部状态）与有限状态空间（大世界下 $|\mathcal{Z}|\ll|\mathcal{S}|$） | 不自动具有马尔可夫性 |
| $C_{\mathrm{step}}$ | 智能体每步可用的计算预算上限 | 区别于离线训练总算力 |
| $L,\mathcal{L}$ | $L$ 为第三部分被评价的在线学习器；花体 $\mathcal{L}$ 专用于损失函数（loss） | 学习器 $L$ 区别于固定策略 $\pi$；受限学习器类记 $\mathfrak L(\kappa)$ |
| $A_t,R_{t+1}$ | 第 $t$ 步执行的动作及其后收到的标量奖励 | 奖励 $R_{t+1}$ 不是 TD 误差 $\delta_t$；动作 $A_t$ 区别于优势函数 $A_\pi(s,a)$ |
| $\pi,b$ | 目标策略 $\pi(a\mid s)$、行为策略 $b(a\mid s)$ | 前者规定要评价或优化的策略，后者规定样本由谁产生；第 14 章 $b$ 指机器人本体，行为策略局部记作 $\mu$ |
| $p(s',r\mid s,a)$ | 环境的一步状态-动作-奖励联合转移概率 | 学到的 $\hat p$ 是基于有限样本的估计模型 |
| $d_0,d$ | 初始状态分布 $d_0$；预测误差的状态权重 $d(s)$（如 $\overline{\mathrm{VE}}_d$） | $d$ 为人为选定的状态权重，不一定等于采样分布；同策略时取 $d=d_\pi$ |
| $d_\pi,d_b$ | 目标策略 $\pi$ 与行为策略 $b$ 诱导的状态访问分布 | 持续任务为平稳分布，回合任务为同策略分布（第 9 章），折扣设定为占用分布 $(1-\gamma)n_\pi$（第 4、11、12 章；第 3 章记 $d_{\pi,\gamma}$）；离策略下一般 $d_b\ne d_\pi$ |
| $\tau$ | 完整交互轨迹 $(S_0,A_0,R_1,\dots)$ | 全课唯一主语义；选项持续步数记 $K_o$，Polyak 软更新系数记 $\zeta$ |
| $G_t,Y_t$ | 未来累积回报 $G_t$（随机变量）；单步/多步更新目标 $Y_t$（如 $G_t$ 或 $R_{t+1}+\gamma V(S_{t+1})$） | $G_t$ 不是已取期望的价值；更新目标 $Y_t$ 不同于任务性能目标 $J$ |
| $\delta_t$ | 时序差分误差（TD 误差），例如 $R_{t+1}+\gamma V(S_{t+1})-V(S_t)$ | 不等于真实价值误差 $v_\pi(S_t)-V(S_t)$ |
| $v_\pi(s),q_\pi(s,a),A_\pi(s,a)$ | 固定策略的真实状态价值、状态-动作价值与优势函数（$A_\pi\triangleq q_\pi-v_\pi$） | 真值一律小写；估计量一律大写 $V,Q$ 或带帽 $\hat v,\hat q$ |
| $v_*(s),q_*(s,a)$ | 最优状态价值与最优状态-动作价值 | 区别于当前表格或网络的最大估计值 |
| $\mathcal T_\pi,\mathcal T_*,\Pi_d$ | Bellman 期望算子、Bellman 最优算子与按 $d$ 加权的投影算子 | 花体 $\mathcal T$ 区别于终止时刻 $T$；离策略下 $\Pi_d\mathcal T_\pi$ 未必收缩 |
| $\gamma$ | 回报定义中的折扣率（常用 $0\le\gamma<1$） | 属于问题定义参数，不是学习步长 |
| $\alpha$ | 表项或参数的更新步长（学习率） | 不改变待估计的真实价值 |
| $\lambda,e_t,\mathbf e_t$ | 迹衰减参数 $\lambda\in[0,1]$ 与表格资格迹 $e_t$ / 向量资格迹 $\mathbf e_t$ | 资格迹记录过去状态或参数对当前更新的资格，不是经验回放池 |
| $\mathbf w,\boldsymbol\theta$ | 价值参数向量 $\mathbf w$、策略参数向量 $\boldsymbol\theta$；近似价值记 $\hat v(s;\mathbf w)$，策略记 $\pi_{\boldsymbol\theta}(a\mid s)$，性能目标记 $J(\boldsymbol\theta)$ | 标量单参数例子用细体 $w,\theta$；目标网络参数记 $\mathbf w^-$ |
| $\rho_t,\rho_{t:T-1}$ | 单步重要性比 $\rho_t\triangleq\pi(A_t\mid S_t)/b(A_t\mid S_t)$ 与轨迹乘积比率（需覆盖 $\pi\ll b$） | 仅校正动作分布、不自动校正状态分布 $d_b$；单步 Q-learning 无需使用 |
| $\mathcal D,D_{t+1}$ | 有限数据集/经验回放池 $\mathcal D$；随机终止标志 $D_{t+1}\in\{0,1\}$（样本值记 $d_{\mathrm{term}}$） | 数据集一律用花体 $\mathcal D$；小写 $d$ 表示状态分布或状态权重（$\mathbb R^d$、$O(d)$ 中的 $d$ 是维数），不与样本终止标志 $d_{\mathrm{term}}$ 混淆 |
| $\mathfrak b$ | 信念状态（给定历史下对隐藏环境状态的后验分布） | 哥特体 $\mathfrak b$ 专与行为策略 $b$ 区分 |
| $\mathrm{Reg}_T$ | $T$ 步在线累计伪遗憾（与最优策略期望奖励之差的总和） | 将探索期全部试错损耗计入总分 |
| $r(\pi),\mathbf r_\pi,\bar R_t,\tilde v_\pi,\tilde q_\pi$ | 标量平均奖励率真值、一步期望奖励向量、在线估计、差分状态/状态-动作价值 | 标量 $r(\pi)$ 与向量 $\mathbf r_\pi$ 须严格区分；差分价值带波浪线 |
| $C_{t+1},\Gamma_{t+1}$ | 通用价值函数（GVF）的累积量与延续系数 | 外部任务奖励与常折扣 $\gamma$ 是其特例 |
| $\mathcal I_o,\pi_o,\beta_o,\Omega_t,K_o$ | 选项（option）的启动集、内部策略、终止函数、选项随机变量与随机持续步数 | $\beta_o$ 与学习步长无关；持续步数 $K_o$ 为随机变量，区别于轨迹 $\tau$ |
| $\kappa$ | 第 11 章最大熵目标中的熵温度权重 | 其他章节的 $\kappa$ 在该章首次出现处另行局部定义 |
| $\pi_{\mathrm{ref}},D_{\mathrm{KL}}$ | 参考策略与 KL 散度正则项 $D_{\mathrm{KL}}(\pi\,\|\,\pi_{\mathrm{ref}})$（第 11、13、14 章） | 有限集合上 $D_{\mathrm{KL}}(p\,\|\,q)=\sum_x p(x)\ln\frac{p(x)}{q(x)}\ge 0$，仅当 $p=q$ 时为 $0$；KL 散度非对称，须区分前向与逆向 KL |
| $\mathrm{UTD}$ | 更新-数据比（Update-To-Data ratio，每步环境交互执行的梯度更新次数） | 高 UTD 提升样本效率但放大过估计与可塑性丧失风险 |
| $P_o(s',K_o\mid s)$ | 选项 $o$ 的多步联合停时转移分布（第 20–21 章） | 同时刻画终止状态 $s'$ 与随机持续步数 $K_o$ |
| $B_{\mathrm{ver}}$ | 外部客观验证带宽或每步可验证反馈预算（第 13、24–26 章） | 区别于无客观验证的内部自举信号 |
| $J_T(L)$ | 第三部分在线学习器 $L$ 在单条 $T$ 步全生命期流上的期望全程回报 | 计入学习期全部探索与适应损耗，而非训练后固定参数评估 |

## 全课核心英文缩写速查表

下表按课程主线顺序汇总全课高频英文缩写、标准全称、中文译名及核心出现章节，便于跨章阅读时随时对照。

| 缩写 | 英文全称 | 中文译名 | 核心章节 |
|---|---|---|---|
| **MDP** | Markov Decision Process | 马尔可夫决策过程 | 第 3 章起全书 |
| **POMDP** | Partially Observable Markov Decision Process | 部分可观测马尔可夫决策过程 | 第 1、18 章 |
| **SMDP** | Semi-Markov Decision Process | 半马尔可夫决策过程 | 第 3、20–21 章 |
| **DP** | Dynamic Programming | 动态规划 | 第 4 章 |
| **MC** | Monte Carlo | 蒙特卡洛（方法） | 第 5–6 章 |
| **TD** | Temporal-Difference | 时序差分（学习） | 第 5–7、9 章 |
| **GPI** | Generalized Policy Iteration | 广义策略迭代 | 第 4 章起 |
| **SARSA** | State–Action–Reward–State–Action | 同策略单步时序差分控制算法 | 第 6 章 |
| **IS** | Importance Sampling | 重要性采样 | 第 6、12 章 |
| **OIS** | Ordinary Importance Sampling | 普通重要性采样 | 第 6 章 |
| **WIS** | Weighted Importance Sampling | 加权重要性采样 | 第 6 章 |
| **PDIS** | Per-Decision Importance Sampling | 逐决策重要性采样 | 第 6、12 章 |
| **ESS** | Effective Sample Size | 有效样本量 | 第 6、12 章 |
| **DR** | Doubly Robust | 双重稳健（估计） | 第 6、12 章 |
| **DICE** | Distribution Correction Estimation | 分布校正估计 | 第 3、6、12 章 |
| **OPE** | Off-Policy Evaluation | 离策略评估 | 第 6、12 章 |
| **FQE** | Fitted Q-Evaluation | 拟合 Q 评估 | 第 6、12 章 |
| **MLE** | Maximum Likelihood Estimation | 最大似然估计 | 第 5、8 章 |
| **GLIE** | Greedy in the Limit with Infinite Exploration | 极限贪心与无限探索条件 | 第 6 章 |
| **UTD** | Update-To-Data Ratio | 更新-数据比 | 第 10、12、22 章 |
| **MSVE** | Mean Squared Value Error | 均方价值误差（$\overline{\mathrm{VE}}_d$） | 第 9 章 |
| **MSPBE** | Mean Squared Projected Bellman Error | 均方投影 Bellman 误差（$\overline{\mathrm{PBE}}_d$） | 第 9 章 |
| **MSBE** | Mean Squared Bellman Error | 均方 Bellman 误差（$\overline{\mathrm{BE}}_d$） | 第 9–10 章 |
| **MSTDE** | Mean Squared Temporal-Difference Error | 均方时序差分误差（$\overline{\mathrm{TDE}}_d$） | 第 9 章 |
| **LSTD** | Least-Squares Temporal-Difference | 最小二乘时序差分 | 第 9 章 |
| **GTD** | Gradient Temporal-Difference | 梯度时序差分 | 第 9 章 |
| **ETD** | Emphatic Temporal-Difference | 强调时序差分 | 第 9 章 |
| **DQN** | Deep Q-Network | 深度 Q 网络 | 第 10 章 |
| **PER** | Prioritized Experience Replay | 优先经验回放 | 第 10 章 |
| **GAE** | Generalized Advantage Estimation | 广义优势估计 | 第 11 章 |
| **PPO** | Proximal Policy Optimization | 近端策略优化 | 第 11、13 章 |
| **TRPO** | Trust Region Policy Optimization | 信任域策略优化 | 第 11 章 |
| **DDPG** | Deep Deterministic Policy Gradient | 深度确定性策略梯度 | 第 11 章 |
| **TD3** | Twin Delayed Deep Deterministic Policy Gradient | 双延迟深度确定性策略梯度 | 第 11 章 |
| **SAC** | Soft Actor-Critic | 软行动者–评论者算法 | 第 11 章 |
| **CQL** | Conservative Q-Learning | 保守 Q 学习 | 第 10、12 章 |
| **IQL** | Implicit Q-Learning | 隐式 Q 学习 | 第 12 章 |
| **OOD** | Out-of-Distribution | 分布外（动作或状态） | 第 6、10、12 章 |
| **RLVR** | Reinforcement Learning with Verifiable Rewards | 可验证奖励强化学习 | 第 13 章 |
| **GRPO** | Group Relative Policy Optimization | 组相对策略优化 | 第 13 章 |
| **CBF** | Control Barrier Function | 控制障碍函数 | 第 14、25 章 |
| **GVF** | General Value Function | 通用价值函数 | 第 19 章 |
| **AIS** | Approximate Information State | 近似信息态 | 第 18 章 |
| **PSR** | Predictive State Representation | 预测状态表示 | 第 18 章 |
| **CBP** | Continual Backpropagation | 持续反向传播 | 第 22 章 |
| **EVSI** | Expected Value of Sample Information | 样本信息期望价值 | 第 25 章 |
| **SAVI** | Safe Anytime-Valid Inference | 随时有效安全推断 | 第 25 章 |
| **CRN** | Common Random Numbers | 公共随机数 | 第 24、26 章 |

## 延伸阅读

- R. S. Sutton, A. G. Barto（2018），[*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html)，第 2 版，第 3 章与第 4 章：Bellman 方程的推导、迭代策略评估与收缩性质，是本附录“真值、估计与更新目标”和“方程、迭代与随机更新”两节的标准叙述。
- [同书 §5.5](http://incompleteideas.net/book/the-book-2nd.html)：离策略预测中的重要性采样，比较普通与加权两种估计的偏差和方差，对应本附录“重要性采样”一节。
- [同书第 13 章](http://incompleteideas.net/book/the-book-2nd.html)：策略梯度定理与 REINFORCE，展示对数导数在整条轨迹上的用法，对应本附录“对数导数”一节。
- D. P. Bertsekas, J. N. Tsitsiklis（1996），[*Neuro-Dynamic Programming*](http://athenasc.com/ndpbook.html)（Athena Scientific）：系统讨论算子收缩、随机逼近与函数逼近下的收敛分析，适合想更严格地学习“方程、迭代与随机更新”一节的读者。
- R. J. Williams（1992），[Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://doi.org/10.1007/BF00992696)，*Machine Learning* 8：用对数导数估计梯度的 REINFORCE 原始论文。

## 练习

::: {.exercise}
**练习 A.1**　沿用泥地 $\mathrm{S4}$ 的设定，把当前估计改为 $V(\mathrm{S4})=10/19$。计算一步目标的两个可能取值与它的条件期望，说明此时 TD 目标的期望为什么等于真值，而单个样本的目标仍可能与真值不同。
:::

::: {.exercise}
**练习 A.2**　在重要性采样的例子中，$q(1)$ 取何值时加权估计的方差为零？写出这时的 $q$，并说明它为什么在实际问题中通常难以直接构造。提示：方差为零要求 $p(X)f(X)/q(X)$ 在 $q$ 的支撑上是常数。
:::

::: {.exercise}
**练习 A.3**　设一条轨迹有 $n$ 步，每一步目标策略与行为策略的动作比率独立同分布，期望为 1、二阶矩为 $m>1$。求整条轨迹比率乘积的二阶矩，并说明它随 $n$ 怎样增长。这与第 6 章 6.7 节观察到的普通重要性采样方差有什么关系？
:::

::: {.exercise}
**练习 A.4**　对任意两张表 $U,V$，说明 $\|\mathcal T_\pi U-\mathcal T_\pi V\|_\infty\le\gamma\|U-V\|_\infty$ 中的等号在什么情况下可以取到。提示：在没有终止状态的持续任务里，考虑 $U-V$ 在所有状态上等于同一个常数；有终止状态时，终止处两表都为 0，再看这一构造是否仍然成立。
:::

::: {.exercise}
**练习 A.5**　在两个结果的例子中，把 $F(x)$ 换成 $F(x)-c$。验证梯度的期望不变，并求使单样本估计 $[F(X)-c]\nabla_\theta\log p_\theta(X)$ 方差最小的 $c$。提示：方差是 $c$ 的二次函数。
:::
