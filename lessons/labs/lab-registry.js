/* ==========================================================================
   RL Interactive Lessons v3.0 — Flagship Lab Catalog (window.RLLabCatalog)
   Shared registry for index.html bookshelf cards and lab.html quick switcher.
   ========================================================================== */
(function (global) {
  "use strict";

  global.RLLabCatalog = [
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
      id: "ch08-mcts-tictactoe",
      chapter: 8,
      title: "可对弈 MCTS 井字棋与实时 UCT 搜索树",
      subtitle: "与真实蒙特卡洛树搜索实时对弈，亲眼观察 UCT 在真实棋盘上逐步选择、扩展、模拟与回传，以及探索系数对分支停滞的影响。",
      tag: "模型规划 · 可对弈",
      file: "labs/ch08-mcts-tictactoe.js"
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
