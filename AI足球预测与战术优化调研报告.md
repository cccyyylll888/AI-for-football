# AI/机器学习在足球预测与战术优化中的方法调研

生成日期：2026-05-30  
配套代码：`football_ai_demos.py`  
配套图片目录：`demo_assets/`

> 说明：本报告中的 demo 图片由本地脚本用合成数据生成，用于解释方法原理，不使用受版权限制的比赛截图。真实项目落地时，应替换为 StatsBomb/Open Data、football-data.co.uk、WyScout、Opta、Second Spectrum、SkillCorner 等真实数据源。

## 1. 总览：足球 AI 任务可以分成三类

| 任务 | 典型问题 | 常用数据 | 代表方法 |
|---|---|---|---|
| 赛果/比分预测 | 胜平负、比分分布、进球数、让球概率 | 历史赛果、赔率、Elo、阵容、伤停、赛程、天气、新闻 | Poisson/Dixon-Coles、Elo、Logistic/GBDT/XGBoost、LSTM/Transformer、多智能体 LLM |
| 事件价值评估 | 一脚射门、一脚传球、一次带球值多少钱 | 事件数据：射门、传球、带球、抢断、位置坐标 | xG、xGOT、xA、xT、EPV、VAEP |
| 战术优化 | 角球站位、压迫触发、传球路线、换人、阵型 | 事件数据 + tracking 追踪数据 + 视频/文本 | Pitch control、GNN、强化学习/多智能体强化学习、仿真环境、LLM 战术分析 |

一个比较稳妥的工程路径是：先做可解释的 Poisson/Elo 基线，再加入 xG/xT/VAEP 作为结构化特征，然后用 LSTM/Transformer 处理时间序列，最后用 RL/GNN/LLM 做“战术建议”和“定性信息融合”。Winner12 属于最后一类的多智能体 LLM + 结构化模型融合路线。

## 2. 经典赛果预测：Poisson、Dixon-Coles 与变体

### 2.1 原理

最经典的模型把主队、客队进球数视为两个 Poisson 随机变量：

```text
G_home ~ Poisson(lambda_home)
G_away ~ Poisson(lambda_away)
P(score = i:j) = P(G_home=i) * P(G_away=j)
```

进球强度通常写成：

```text
log(lambda_home) = home_advantage + attack_home - defence_away
log(lambda_away) = attack_away - defence_home
```

Maher 1982 是足球比分 Poisson 建模的早期代表；Dixon & Coles 1997 在此基础上加入了时间衰减和低比分相关性修正，因为 0-0、1-0、0-1、1-1 这类比分并不完全独立。Karlis & Ntzoufras 2003 则用双变量 Poisson 处理两队得分的相关性。

### 2.2 示例代码

```python
import numpy as np
from scipy.stats import poisson

home_lambda = 1.65
away_lambda = 1.05
max_goals = 7

home = poisson.pmf(np.arange(max_goals + 1), home_lambda)
away = poisson.pmf(np.arange(max_goals + 1), away_lambda)
score_matrix = np.outer(home, away)

p_home_win = np.tril(score_matrix, -1).sum()
p_draw = np.trace(score_matrix)
p_away_win = np.triu(score_matrix, 1).sum()

print(p_home_win, p_draw, p_away_win)
```

Dixon-Coles 低比分修正函数示意：

```python
def dc_tau(home_goals, away_goals, home_lambda, away_lambda, rho):
    if home_goals == 0 and away_goals == 0:
        return 1 - home_lambda * away_lambda * rho
    if home_goals == 0 and away_goals == 1:
        return 1 + home_lambda * rho
    if home_goals == 1 and away_goals == 0:
        return 1 + away_lambda * rho
    if home_goals == 1 and away_goals == 1:
        return 1 - rho
    return 1.0
```

### 2.3 Demo 图片

![Poisson score matrix](demo_assets/demo_poisson_score_matrix.png)

### 2.4 应用成果与局限

Poisson 模型的优势是可解释、低数据需求、容易输出完整比分分布，也方便接入赔率和 expected points。它适合作为所有复杂模型的 baseline。Dixon-Coles 论文还把模型用于识别历史博彩市场中的定价低效。

局限也很明显：独立 Poisson 会低估两队比分相关性；原始模型难以刻画红牌、临场阵容、密集赛程、风格克制和伤停新闻。现代系统通常会把 Poisson 的 `lambda` 替换成 xG、Elo、赔率、阵容可用性和最近状态的函数。

## 3. xG：从“进了几个球”到“创造了多少机会”

### 3.1 原理

xG（expected goals）是射门级二分类模型：给定射门位置、角度、身体部位、防守压力、是否反击、传球类型、门将位置等特征，预测该射门转化为进球的概率。

```text
xG_i = P(goal_i = 1 | shot_features_i)
team_xG = sum_i xG_i
```

最基础版本可用 Logistic Regression；工业系统常用 GBDT、XGBoost、CatBoost、神经网络，若有 tracking 数据还能加入门将/防守球员位置、遮挡、跑动速度等上下文。

### 3.2 示例代码

```python
from sklearn.linear_model import LogisticRegression

# X: [distance_to_goal, shot_angle, is_header, under_pressure]
# y: 0/1 是否进球
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

shot_xg = model.predict_proba(X_test)[:, 1]
team_xg = shot_xg.sum()
```

### 3.3 Demo 图片

![xG shot map](demo_assets/demo_xg_shot_map.png)

### 3.4 应用成果

xG 已经是职业足球分析的基础指标之一：  

- 比赛复盘：判断比分是否受偶然 finishing 影响。
- 球员评估：区分“创造机会能力”和“射门转化能力”。
- 赛果预测：用近期 xG 差、open play xG、set-piece xG 替代单纯进球数，通常比历史进球更稳定。
- 战术诊断：发现球队是否只在低质量区域远射，或是否能稳定进入高价值区域。

StatsBomb 的 open-data 仓库提供了公开事件数据，可用于训练教学版 xG；它们的商业 xG 还使用更丰富的 freeze-frame 特征。

## 4. xT、EPV、VAEP：把传球、带球、防守也量化

### 4.1 xT 原理

xT（expected threat）把球场划成网格，估计每个区域“下一步最终转化为进球威胁”的价值。一个简化公式是：

```text
xT(zone) =
  P(shot | zone) * xG(shot from zone)
  + P(move | zone) * sum P(next_zone | zone) * xT(next_zone)
```

因此，一脚把球从低价值区域传到高价值区域的传球，就会获得正 xT 增量。

### 4.2 VAEP 原理

VAEP（Valuing Actions by Estimating Probabilities）从事件序列预测“接下来若干动作内本方进球概率”和“对手进球概率”。某个动作的价值近似为：

```text
VAEP(action_i)
= [P_score(state_i) - P_score(state_{i-1})]
- [P_concede(state_i) - P_concede(state_{i-1})]
```

它可以同时评价传球、带球、抢断、解围、犯规等非射门动作。

### 4.3 示例代码

使用 `socceraction` 的思路通常是：事件数据转 SPADL 格式，然后训练/调用 xT 或 VAEP。

```python
# pip install socceraction
from socceraction.xthreat import ExpectedThreat

# actions: SPADL action dataframe，至少包含起点/终点、动作类型、结果等字段
model = ExpectedThreat(l=16, w=12)
model.fit(move_actions)

move_values = model.rate(move_actions)
move_actions["xT_added"] = move_values
```

### 4.4 应用成果

xT/VAEP 的价值在于把“没有形成射门但推进了局面”的动作量化，适合用于球员招募、传球路线选择、边后卫/中场推进能力评估、阵型下不同区域的价值诊断。它们也是战术优化和强化学习奖励设计的常用基础。

## 5. LSTM/GRU/Transformer：处理状态、状态变化和比赛时间序列

### 5.1 原理

足球预测不是静态表格问题。球队的状态会随时间变化：最近 5 场 xG 差、伤病、主客场、赛程密度、对手强弱、比赛内红牌/换人/比分变化，都会形成序列。

LSTM/GRU 用门控机制保留“长期状态”，常见输入有两种：

```text
赛前预测：过去 N 场球队特征序列 -> 胜/平/负概率
实时预测：比赛每 1/5/10 分钟状态序列 -> live win probability
```

### 5.2 示例代码：PyTorch LSTM 分类器骨架

```python
import torch
import torch.nn as nn

class MatchLSTM(nn.Module):
    def __init__(self, n_features, hidden=64, n_layers=2, n_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=0.2,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        # x shape: [batch, sequence_length, n_features]
        output, _ = self.lstm(x)
        last_state = output[:, -1, :]
        return self.head(last_state)

model = MatchLSTM(n_features=24)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for X_batch, y_batch in train_loader:
    logits = model(X_batch)
    loss = loss_fn(logits, y_batch)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### 5.3 Demo 图片

![LSTM sequence demo](demo_assets/demo_lstm_sequence.png)

### 5.4 应用成果与注意点

公开研究里，LSTM/GRU 常用于两类场景：赛前用历史序列预测胜平负，或赛中用逐分钟统计预测最终结果。部分研究报告 LSTM/GRU 在特定数据集上优于传统机器学习，但结论强依赖数据切分、特征、是否包含赔率、是否包含赛后才知道的信息。

实践中最容易踩的坑是数据泄漏：例如用到了赛后统计、最终阵容确认之后才可得的信息，或者随机切分导致未来比赛进入训练集。评估应使用时间序列切分，并报告 accuracy、macro-F1、Brier score、log loss 和校准曲线。

## 6. 强化学习与多智能体强化学习：从预测走向战术决策

### 6.1 原理

强化学习把足球抽象成 MDP 或 Markov Game：

```text
state: 球员位置、速度、球权、比分、时间、体能、阵型
action: 移动、传球、射门、逼抢、回撤、换位
reward: 进球、xG 增量、xT 增量、夺回球权、阻止对方推进
policy: 在给定 state 下选择 action 的策略
```

在完整 11v11 足球里，真实环境太复杂，因此研究常从小场景开始：反击、角球、防守压迫、传球路线、academy scenario。Google Research Football 是一个重要的开源强化学习环境，支持原始像素、simple115 等状态表示，也支持单智能体和多智能体设置。

### 6.2 示例代码：Google Research Football + PPO 思路

```python
# pip install gfootball stable-baselines3
import gfootball.env as football_env
from stable_baselines3 import PPO

env = football_env.create_environment(
    env_name="academy_counterattack_easy",
    representation="simple115v2",
    rewards="scoring,checkpoints",
    stacked=False,
)

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=2.5e-4,
    n_steps=2048,
    batch_size=256,
    gamma=0.997,
    verbose=1,
)

model.learn(total_timesteps=1_000_000)
```

多智能体版本通常会把每名球员或每个角色建成 agent：

```text
centralized training, decentralized execution
训练时可看全局，执行时每个 agent 只看自身观测
```

### 6.3 Demo 图片

![RL tactical value](demo_assets/demo_rl_tactical_value.png)

### 6.4 应用成果与局限

RL 的主要成果目前更多在仿真和局部场景，而不是直接替代教练。它适合用于：

- 搜索角球/任意球跑位。
- 在特定阵型下寻找压迫触发点。
- 用 xT/VAEP 设计奖励，学习推进路线。
- 做训练场景模拟，比如“后场出球遇到高压时的选择”。

难点是 sim-to-real：仿真策略在真实足球里会受到球员技术、体能、心理、战术纪律和对手适应性的限制。落地时建议把 RL 输出作为“候选方案生成器”，再由教练/分析师筛选。

## 7. GNN 与战术优化：TacticAI 是代表案例

### 7.1 原理

足球战术天然是图问题：球员是节点，球员之间的距离、朝向、速度、队友/对手关系是边。GNN 可以学习“站位结构 -> 下一事件”的映射。TacticAI 是 DeepMind 与 Liverpool FC 合作的角球战术助手，核心任务包括：

- 预测角球中谁最可能先触球。
- 预测是否会产生射门。
- 给出进攻/防守站位调整建议。

### 7.2 Demo 图片

![TacticAI corner demo](demo_assets/demo_tacticai_corner.png)

### 7.3 应用成果

TacticAI 使用英超角球数据进行训练和评估。论文与 DeepMind 介绍中提到，专家在盲评中约 90% 的情况下偏好 TacticAI 生成的战术建议，说明 AI 并不是只做赛果预测，也可以参与教练组的战术准备。

它的启发是：战术优化不一定先做全场 11v11 强化学习，可以从“结构明确、边界清晰、样本较多”的 set piece 开始，例如角球、任意球、防守站位、边线球。

## 8. 多智能体 LLM 与 Winner12

工作区已有 `Winner12/FooballAgent_Paper.pdf`。我已抽取关键信息，核心框架如下：

```text
结构化数据 -> XGBoost/LightGBM 量化 baseline
非结构化信息 -> 多个 LLM persona 分析
多智能体辩论/共识 -> 加权投票与总结
meta-learning layer -> 最终胜平负概率、置信度、可解释摘要
```

论文声称在模拟匿名数据集上回测约 485,000 场比赛，覆盖 2015-2024 年，完整 W-5 模型达到 85.9% accuracy、Brier 0.152、log loss 0.673，高于 Elo、博彩公司隐含概率、XGBoost baseline 和单个 LLM。

需要注意：该论文也承认验证数据是 simulated/anonymized dataset，无法直接复现实证。因此在调研中应把 Winner12 视为“LLM 多智能体融合架构示例”，而不是已被第三方独立验证的公开 SOTA。

## 9. 方法成果对照图

下图把若干已报告数字放在一起，但它们不是同一个 leaderboard：有的是赛果 accuracy，有的是角球 first-contact top-3 accuracy，有的是专家偏好率。

![Method results chart](demo_assets/demo_method_results_chart.png)

## 10. 推荐项目落地路线

### 第一阶段：可靠赛果预测 baseline

1. 用 football-data.co.uk 或 Kaggle 历史赛果/赔率构建数据集。
2. 实现 Elo、Poisson、Dixon-Coles。
3. 加入时间序列验证：例如 2016-2022 训练，2023 验证，2024-2025 测试。
4. 评估 accuracy、Brier score、log loss、calibration，而不是只看命中率。

### 第二阶段：加入 xG 与事件价值

1. 用 StatsBomb open-data 训练教学版 xG。
2. 聚合球队过去 N 场 open-play xG、set-piece xG、xG against、shot quality。
3. 用 xT/VAEP 评估推进能力、防守贡献和关键球员缺阵影响。
4. 将这些特征接入 GBDT/XGBoost 或 Poisson `lambda`。

### 第三阶段：序列模型与非结构化信息

1. 用 LSTM/GRU/Transformer 输入过去 5-10 场球队状态。
2. 对新闻、伤停、赛程、教练采访使用 LLM 抽取结构化标签。
3. 将 LLM 输出作为可审计特征，而不是直接让 LLM 给最终概率。

### 第四阶段：战术优化 demo

1. 先从角球/任意球/反击小场景做 GNN 或 RL。
2. 奖励函数使用 xG/xT/VAEP 增量，而不只用“最终是否进球”。
3. 输出“候选站位/传球路线 + 解释 + 风险点”，由人类分析师确认。

## 11. 可复现 demo 运行方式

在当前目录运行：

```powershell
python football_ai_demos.py
```

会生成：

```text
demo_assets/demo_poisson_score_matrix.png
demo_assets/demo_xg_shot_map.png
demo_assets/demo_lstm_sequence.png
demo_assets/demo_rl_tactical_value.png
demo_assets/demo_tacticai_corner.png
demo_assets/demo_method_results_chart.png
```

## 12. 参考资料

- Maher, M. J. 1982. Modelling association football scores. Applied Statistics. https://doi.org/10.2307/2347145
- Dixon, M. J., Coles, S. G. 1997. Modelling Association Football Scores and Inefficiencies in the Football Betting Market. https://doi.org/10.1111/1467-9876.00065
- Karlis, D., Ntzoufras, I. 2003. Analysis of sports data by using bivariate Poisson models. https://doi.org/10.1111/1467-9884.00366
- Google Research Football paper. https://arxiv.org/abs/1907.11180
- Google Research Football GitHub. https://github.com/google-research/football
- TacticAI, Nature Communications 2024. https://www.nature.com/articles/s41467-024-45965-x
- DeepMind TacticAI overview. https://deepmind.google/discover/blog/tacticai-ai-assistant-for-football-tactics/
- StatsBomb Open Data. https://github.com/statsbomb/open-data
- StatsBomb xG explanation/resources. https://statsbomb.com/soccer-metrics/expected-goals-xg-explained/
- Karun Singh, Introducing Expected Threat. https://karun.in/blog/expected-threat.html
- Decroos et al. Actions Speak Louder than Goals: Valuing Player Actions in Soccer. https://dl.acm.org/doi/10.1145/3292500.3330758
- socceraction documentation. https://socceraction.readthedocs.io/
- mplsoccer plotting package. https://mplsoccer.readthedocs.io/
- football-data.co.uk historical results and odds. https://www.football-data.co.uk/
- Local Winner12 paper: `Winner12/FooballAgent_Paper.pdf`
