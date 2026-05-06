# SMP Velocity G1 Training Metrics Guide

这份说明专门解释仓库里 `smp_velocity_g1` 训练日志应该怎么看，尤其适合继续训练某个 checkpoint 时对照使用。

示例命令：

```bash
python mimickit/run.py \
    --mode train \
    --arg_file args/smp_velocity_g1_args.txt \
    --model_file output/smp_velocity_g1_3k_continue/int_models/model_0000004400.pt \
    --out_dir output/smp_velocity_g1_4400_debug \
    --save_int_models true \
    --max_samples 26214400
```

## 先看上下文

- `args/smp_velocity_g1_args.txt` 里设置了 `num_envs=4096`。
- `data/agents/smp_velocity_g1_agent.yaml` 里设置了 `steps_per_iter=32`，所以每个 iteration 会采样 `4096 * 32 = 131072` 个样本。
- `data/engines/isaac_lab_engine.yaml` 里设置了 `control_freq=30`。
- `data/envs/smp_velocity_g1_env.yaml` 里设置了 `episode_length=20.0`，所以一个完整 episode 大约是 `20 * 30 = 600` 步。
- `mimickit/envs/task_velocity_env.py` 里的 task reward 是 `0.7 * vel_reward + 0.3 * face_reward`，所以单步 task reward 通常上限就在 `1.0` 左右。
- `data/agents/smp_velocity_g1_agent.yaml` 里还设置了 `task_reward_weight=0.5` 和 `smp_reward_weight=0.5`，但这个加权和只用于策略学习，不是打印出来的 `Train_Return` / `Test_Return`。

## 这套实现里最容易看错的地方

下面这 5 点最重要：

1. `Train_Return` 和 `Test_Return` 只统计环境里的 task reward，不包含后面 `SMPAgent._compute_rewards()` 额外加进去的 SMP reward。
2. `Test_*` 不是每个 iteration 都重新评估。它只会在 output iteration 刷新，频率由 agent 配置里的 `iters_per_output` 控制。这个配置里是 `200`，所以很多连续日志会打印同一份旧测试值。
3. `Train_Return`、`Train_Episode_Length`、`Train_Episodes` 不是“当前 iteration 的统计”，而是从上一次 output/reset 之后累计到现在的窗口统计。
4. `Iteration` 和 `Samples` 会在 `train_model()` 启动时重新从头计数。`--model_file` 只恢复网络参数，不恢复上一个进程里的 iteration/sample 计数。
5. `Test_Episodes` 可能远大于配置的 `test_episodes`。因为这里用了 `4096` 个并行环境，即使你只要求 `32` 个 test episode，代码也会等到每个环境都至少跑够要求，所以出现 `4096+` 是正常现象。

## 指标逐项解释

| Metric | 它实际表示什么 | 建议怎么读 |
| --- | --- | --- |
| `Iteration` | 这次训练进程里的循环计数。 | 它只是本次进程内的局部计数。如果你是从 `model_0000004400.pt` 继续训，这里不是“全局 4400+”。 |
| `Wall_Time` | 从当前 `train_model()` 启动到现在的小时数。 | 主要看吞吐和时长，不直接代表训练好坏。 |
| `Samples` | 当前进程累计采到的样本数。 | 这个配置下每个 iteration 应该加 `131072`。 |
| `Test_Return` | 测试 episode 的平均 task reward。 | 对 velocity task 来说越高越好，要结合 `Test_Episode_Length` 一起看。 |
| `Test_Episode_Length` | 测试 episode 的平均步数。 | 接近 `600` 说明大多数 episode 都快活满了。 |
| `Test_Episodes` | 这次测试实际跑完的 episode 数。 | 因为评估是并行的，所以它经常远大于你配置的 `test_episodes`。 |
| `Train_Return` | 当前 logging 窗口内，训练过程中已完成 episode 的平均 task reward。 | 越高越好，但它是一个窗口均值，不是“本 iteration 单独的 reward”。 |
| `Train_Episode_Length` | 当前 logging 窗口内，训练 episode 的平均步数。 | 接近 `600` 一般更好；如果明显下降，通常代表更多 early termination。 |
| `Train_Episodes` | 从上一次 output/reset 到现在累计完成的训练 episode 数。 | 会一直涨，直到下一个 output iteration 才重置。 |
| `Critic_Loss` | critic 预测值和 TD-lambda target 的 MSE。 | 一般越低越好；突然变大通常说明 value function 没跟上。 |
| `Actor_Loss` | PPO 的 actor surrogate loss。 | 单看正负号意义不大，更适合当优化器诊断量。 |
| `Clip_Frac` | PPO ratio 被 clip 的样本占比。 | 适中通常正常；太高说明策略更新过猛。 |
| `Imp_Ratio` | PPO importance ratio 的均值。 | 靠近 `1` 说明新旧策略没有偏离太多。 |
| `Action_Bound_Loss` | actor mode 超出归一化动作边界时的惩罚。 | 接近 `0` 最好；大了说明动作容易顶边界。 |
| `Adv_Mean` | advantage 归一化前的均值。 | 更像当前 batch 的健康度信号。 |
| `Adv_Std` | advantage 归一化前的标准差。 | 太大可能意味着 target 噪声大，或者 critic 还没跟上。 |
| `Smp_Reward_Mean` | 训练时额外加进去的 SMP prior reward 均值。 | 越高通常代表越符合 prior/style。 |
| `Smp_Reward_Std` | SMP prior reward 的标准差。 | 越低通常代表不同样本上的 prior 匹配更一致。 |
| `Sds_Loss_Mean` | prior 模型给出的原始 SDS loss 均值。 | 越低越好，通常和 `Smp_Reward_Mean` 反向变化。 |
| `Sds_Loss_Std` | 原始 SDS loss 的标准差。 | 越低说明 prior loss 更稳定一致。 |
| `Obs_Norm_Mean` | observation normalizer 的均值绝对值平均。 | 主要用来排查稳定性问题，突然跳变比绝对值更值得关注。 |
| `Obs_Norm_Std` | observation normalizer 的标准差平均。 | 可以帮助发现归一化漂移或 observation 爆掉。 |
| `Exp_Prob` | 训练时选 sampled action 而不是 actor mode 的概率。 | `1` 代表完全按随机采样动作探索，还没有退火到更贪心。 |

## 你的这段日志该怎么读

下面针对 `57-61` 这几轮：

1. `Samples` 从 `7602176 -> 8126464`，每轮正好加 `131072`，和 `4096` 个环境、每轮 `32` 步完全对上。
2. `Test_Return=565`、`Test_Episode_Length=593` 已经很强。因为 episode 上限大约是 `600` 步，这相当于单步平均 task reward 约为 `565 / 593 = 0.953`，已经很接近 task reward 上限。
3. `Test_Return`、`Test_Episode_Length`、`Test_Episodes` 在 `57-61` 完全没变，基本可以判断这几轮里并没有重新做 fresh evaluation，只是在重复打印上一次测试结果。
4. `Train_Return` 稳定在 `559-561`，`Train_Episode_Length` 稳定在 `588-590`，说明 task policy 没崩，而且已经处在比较高、比较平的平台区。
5. `Critic_Loss` 从 `3.45` 掉到大约 `0.14`，`Adv_Std` 从 `1.88` 掉到大约 `0.36`，这通常说明 critic 正在快速追上当前数据分布。
6. `Smp_Reward_Mean` 从 `0.151` 升到 `0.180`，同时 `Sds_Loss_Mean` 从 `0.322` 降到 `0.239`，这说明策略生成出来的状态越来越符合 SMP prior。
7. `Clip_Frac` 大约在 `0.078-0.111`，`Imp_Ratio` 基本在 `1.0` 左右，PPO 更新幅度看起来是受控的，不像发散。
8. `Action_Bound_Loss` 已经降到 `1e-6` 量级，说明动作顶边界现在不是主要瓶颈。

## 对这段训练的直接结论

这几行日志看起来是稳定的，不像坏掉了。

- task 表现已经很高。
- prior/style 一致性还在继续变好。
- critic 正在收敛。
- 这几轮里没有明显 PPO 不稳定迹象。

真正要小心的是：这几行本身并不能证明 test 表现又涨了，因为打印出来的 `Test_*` 很可能只是上一次评估的旧值。

## 后面该重点盯什么

如果你的目标是 task 表现更高：

- 只拿 fresh evaluation 的 `Test_Return` 做横向比较。
- 重点看 `Test_Episode_Length`，接近 `600` 说明大多数 episode 都能稳定存活。
- 用 `--mode test` 跑保存下来的 checkpoint，再结合视频看，不要只盯标量日志。

如果你的目标是动作更自然、和 prior 更一致：

- 希望 `Smp_Reward_Mean` 往上走。
- 希望 `Sds_Loss_Mean` 往下走。
- 优先调 `smp_reward_weight`、`sds_loss_scale`、`diffusion_steps`，`docs/README_SMP.md` 里已经给了调参优先级。

如果你的目标是训练更稳：

- 让 `Imp_Ratio` 尽量贴近 `1`。
- 让 `Clip_Frac` 保持适中，不要突然飙升。
- 盯住 `Critic_Loss` 是否突然爆掉，以及 `Obs_Norm_*` 是否突然跳变。

## 相关代码位置

- `mimickit/learning/base_agent.py`
- `mimickit/learning/ppo_agent.py`
- `mimickit/learning/smp_agent.py`
- `mimickit/learning/return_tracker.py`
- `mimickit/envs/task_velocity_env.py`
- `data/agents/smp_velocity_g1_agent.yaml`
- `data/envs/smp_velocity_g1_env.yaml`
- `data/engines/isaac_lab_engine.yaml`
