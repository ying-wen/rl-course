/* ==========================================================================
   RL Interactive Lessons v3.1 — Flagship Lab Catalog (window.RLLabCatalog)
   Shared registry for index.html bookshelf cards and lab.html quick switcher.
   ========================================================================== */
(function (global) {
  "use strict";

  global.RLLabCatalog = [
    {
      id: "ch02-bandit-arena",
      chapter: 2,
      title: "多臂赌博机遗憾竞赛：贪心 / ε-贪心 / 乐观初值 / UCB1 / 汤普森采样",
      subtitle: "五种策略在相同随机奖励上同台竞速，点击摇臂手动采样或一键触发非平稳分布突变，直观对比贪心锁死、线性遗憾与对数收敛。",
      tag: "探索与利用 · 五法同台竞速",
      file: "labs/ch02-bandit-arena.js"
    },
    {
      id: "ch03-gridworld-builder",
      chapter: 3,
      title: "可自由画图 Gridworld MDP 与价值迭代建造器",
      subtitle: "自由绘制墙体、泥地、悬崖与终点，实时观测精确 Bellman 值迭代波前传播与有限期倒推最优策略，并可用方向键 / WASD 亲自操控。",
      tag: "有限 MDP · 可建造可操控",
      file: "labs/ch03-gridworld-builder.js"
    },
    {
      id: "ch05-blackjack-mc-td",
      chapter: 5,
      title: "可玩 21 点价值曲面与 19 态随机游走 MC / TD 实训",
      subtitle: "亲自玩 21 点或一键跑十万局真实首次访问蒙特卡洛，观察二维价值曲面从噪声中收敛；切换至 19 态随机游走对比 MC 与 TD(0) 的真实 RMSE。",
      tag: "无模型预测 · 可玩真采样",
      file: "labs/ch05-blackjack-mc-td.js"
    },
    {
      id: "ch06-cliff-doubleq",
      chapter: 6,
      title: "悬崖行走（SARSA vs Q-learning）与 Double Q 最大化偏差实训",
      subtitle: "在 4×12 悬崖网格同步对比 SARSA 安全路径与 Q-learning 贴崖捷径的训练/测试回报分歧，并切换至多动作噪声态实测 Double Q 解耦高估。",
      tag: "无模型控制 · 同/离策略与双表解耦",
      file: "labs/ch06-cliff-doubleq.js"
    },
    {
      id: "ch08-mcts-tictactoe",
      chapter: 8,
      title: "可对弈 MCTS 井字棋与实时 UCT 搜索树",
      subtitle: "与真实蒙特卡洛树搜索实时对弈，亲眼观察 UCT 在真实棋盘上逐步选择、扩展、模拟与回传，以及探索系数对分支停滞的影响。",
      tag: "模型规划 · 可对弈",
      file: "labs/ch08-mcts-tictactoe.js"
    },
    {
      id: "ch09-deadly-triad",
      chapter: 9,
      title: "致命三元组实时发散与 Baird 七星反例实验台",
      subtitle: "独立开关控制函数逼近、自举更新与离策略分布三要素：三项齐开时参数呈指数发散，关闭任意一个开关即可立即观察稳定收敛。",
      tag: "函数逼近 · 致命三元组三开关",
      file: "labs/ch09-deadly-triad.js"
    },
    {
      id: "ch10-mini-dqn",
      chapter: 10,
      title: "浏览器真·反向传播 Mini-DQN 实训（接球环境）",
      subtitle: "在真实 60 FPS 接球小游戏中实时训练 2 层神经网络：关闭经验回放或目标网络观察真实 Q 值发散，开启 Double DQN 抑制高估偏差。",
      tag: "深度价值 · 真反传 DQN",
      file: "labs/ch10-mini-dqn.js"
    },
    {
      id: "ch11-cartpole-ppo",
      chapter: 11,
      title: "真实物理 CartPole：REINFORCE / 基线 / PPO 实训",
      subtitle: "浏览器内实时 60 FPS 刚体倒立摆物理与真实策略梯度训练；调大步长可将普通策略梯度训崩，开启 PPO 裁剪则稳住信任域，支持轻推摆杆测试恢复。",
      tag: "策略优化 · 真物理真训练",
      file: "labs/ch11-cartpole-ppo.js"
    },
    {
      id: "ch12-offline-corridor",
      chapter: 12,
      title: "四门走廊离线覆盖缺口与 BC / CQL / IQL 控偏实验台",
      subtitle: "在固定离线记录上对比普通 Q-learning、行为克隆、CQL 与 IQL，调节未见门覆盖缺口、保守权重 κ 与上期望分位 υ，直击外推高估与两世界部署回报。",
      tag: "离线强化学习 · 覆盖缺口与保守控偏",
      file: "labs/ch12-offline-corridor.js"
    },
    {
      id: "ch13-llm-rlvr-tree",
      chapter: 13,
      title: "Token 级推理树：ORM / PRM、DPO / GRPO 与测试时扩展",
      subtitle: "在带真实算术验证器的自回归词元推理树上运行多步真实策略梯度更新：对比终点奖励与过程奖励、观察 Pass@1 与 Pass@K 锐化及验证误报劫持。",
      tag: "大语言模型 · 词元级真更新",
      file: "labs/ch13-llm-rlvr-tree.js"
    },
    {
      id: "ch14-diffusion-cbf",
      chapter: 14,
      title: "Diffusion 多模态去噪与键盘可操控 2D CBF 安全屏障",
      subtitle: "拖拽障碍物观察 240 个粒子沿精确得分场绕障分裂（对比 MSE 均值撞墙），或切换至 CBF 模式用方向键 / WASD 感受精确二次规划安全偏转。",
      tag: "具身控制与安全 · 真物理可操控",
      file: "labs/ch14-diffusion-cbf.js"
    },
    {
      id: "ch20-eigenoptions-grid",
      chapter: 20,
      title: "可画墙四室迷宫实时拉普拉斯谱分解（Eigenoptions）",
      subtitle: "任意绘制或打通迷宫墙体与门洞，实时计算图拉普拉斯矩阵特征向量：观察 Fiedler 向量 v₂ 零交叉自动定位瓶颈门洞并诱导跨室选项。",
      tag: "时间抽象 · 实时谱分解",
      file: "labs/ch20-eigenoptions-grid.js"
    },
    {
      id: "ch22-relu-plasticity",
      chapter: 22,
      title: "真实 2 层 ReLU 网络持续学习可塑性沙盒",
      subtitle: "在持续切换的二维非线性任务上实时反向传播，点击任意神经元查看其真实决策超平面，同步计算 Jacobi SVD 有效秩并切换 CBP / S&P / UPGD 恢复可塑性。",
      tag: "可塑性维持 · 真反传 + 真 SVD",
      file: "labs/ch22-relu-plasticity.js"
    }
  ];
})(typeof window !== "undefined" ? window : globalThis);
