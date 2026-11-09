# CP + SWA + conv 基线方案研究（d1_14l, 4×910B, 32K→128K）

日期：2026-11-09。前置：32K 方案矩阵（dp4 唯一可行，CP/TP 被守卫拦）、sm4+压缩band 切换
（s 层 kernel 11×，32K dp4 27.5k → 35.9k tok/s/NPU，[S,S] mask 显存归零）。

## 0. 结论速览

1. **算法全部可行**，且三种算子的通信需求由"依赖半径"决定，谱系如下——SWA 与 conv 同构
   （都是因果带宽算子），不需要 ring 的 online-softmax 机制，**halo 即精确**（非近似）。
2. 用户提案的基线（进层前恢复全序列：conv→all-gather、swa→all2all 按头）实测开销
   **~93ms/iter（+10%）@32K/CP4/MBS4** —— 比预想便宜得多，作为正确性参照完全合格。
3. 高效变体（c/s 用 halo、f 保持 ulysses）可压到 **~40ms（+4.4%）**，差距仅 ~5 个点——
   基线的"最大 overhead"直觉在 32K 量级并不成立；真正的开销大头是 f 层（全局注意力，
   任何方案都躲不掉）。
4. **CP 的定位（探针后定论）**：同 tokens/iter 同芯片数下 CP4 不省任何一项——每 rank
   token 数相同（激活相同、**logits S×V 尖峰也相同**）、再叠加 comm 与 kernel 损失。
   实测：dp4 64K+full-recompute 解锁 = 22,613 tok/s/NPU（墙=logits 7.88GB 尖峰+56GB 激活，
   见 §6）。**训练吞吐走 dp4+recompute(+chunked-CE)**；CP 真实场景收窄为 GBS<卡数、
   单样本超卡、长上下文 eval。64K 迭代 f 层（O(S²)）占 ~36%——长序列吞吐的结构杠杆
   是 f 层数量/窗口化，不是并行方案。

## 1. 三种算子的局部性谱系（通信下界）

| 层 | 依赖半径 | 性质 | CP 下最小通信 | 实测单位成本 |
|---|---|---|---|---|
| c (k7 causal conv) ×8 | 左 6 token | 严格局部 | 左 halo 6 token ≈12KB | p2p 0.70ms（延迟地板） |
| s (SWA W=256 causal) ×3 | 左 255 token | 严格局部（带宽W） | 左 halo W 的 KV ≈256KB | p2p 0.56ms（延迟地板） |
| f (full causal) ×3 | 全序列 | 全局 | ulysses all2all 或 ring KV 分块 | all2all 0.343ms/16MB |

关键洞察：**SWA 的每行 softmax 只见窗口内 key，自包含**——与 full attention 的 ring 方案
需要跨块 online-softmax 重标定不同，SWA 在 CP 下给左邻最后 W 个 token 的 KV（RoPE 已按
绝对位置施加）即可精确计算本片全部行，反向再把 halo KV 的梯度 accumulate 回属主。

## 2. 基线矩阵（用户提案：进入层前恢复全序列）

| 层×数 | 方法 | 每层通信/rank (MBS4) | 冗余FLOPs | 正确性 | 时间/iter |
|---|---|---|---|---|---|
| c×8 | all-gather 32K 全序列 | 4×16MB=64MB → ~3.9ms | 4×（算全序列只用本片） | 精确 | ~31ms |
| s×3 | ulysses all2all 按头 | qkv+out ~480MB → ~10.3ms | 0（16Q/4KV 按 CP4 = 4Q+1KV 头/rank 合法） | 精确 | ~31ms |
| f×3 | ulysses all2all 按头 | 同上 | 0 | 精确（现有 CP 实现） | ~31ms |
| 合计 | | | | | **~93ms (+10%)** |

注：s 层走 ulysses 后每 rank 持全序列 × 4 头——**sm4+pre=W+压缩三角直接可用**（今天的切换
恰好是它的门票，T1 已钉语义）；f 层是现有 ulysses causal 路径原样。conv 的 4× 冗余 FLOPs
可忽略（k7 depthwise 极便宜）。

## 3. 高效变体

- **c halo**：进层前向左邻要 6 token（因果卷积只需左 halo），反向回传 6 token 梯度。~0.7ms/层。
- **s halo**：向左邻要最后 W=256 token 的 K,V（256KB），拼接后 sm4+pre=W 跑 [8K+256]，
  反向回传 halo KV 梯度。~0.56ms/层（MBS4 批成一次 send 更低）。
- **f 层**维持 ulysses（~10.3ms/层）或 ring（3 块×0.94ms×MBS4 ≈ 11ms/层，相近；ring 对
  W«shard 的 SWA 天然退化为 halo——只需与窗口重叠的那一块，跳过其余块）。
- 合计 ≈ 8×0.7 + 3×0.56 + 3×10.3 ≈ **~37ms (+4.4%)**，与基线差 ~5 个点。
- p2p 延迟地板 ~0.6ms 说明 halo 的成本是**延迟不是带宽**——跨层流水/合并 send 可再压，
  但收益已只有个位数 ms。

## 4. 工程面：三个拦截点的 patch 清单

1. **SW 守卫** `context_parallel_feature.py:53-54`：放行条件改为 `args.hybrid_layer_pattern`
   存在（逐层 sm4 分支接管）或新增 `--cp-swa-mode={gather,halo}` 显式开关。
2. **CP 注意力** `dot_product_attention.py`（CPDotProductAttentionImpl，CP>1 时生效）：
   移植 custom_dot_product_attention section 6 三分支（s→sm4+pre=W+压缩 / f→现状 causal /
   legacy 钉参）。注意其 :288 的 TND sm4 与此不冲突（布局分支）。
3. **conv 层** `gated_short_conv_attention.py:53` 的 CP 断言：基线=all-gather 前后 slice
   （~30 行）；高效=halo（~60 行，含反向梯度回传）。
4. ulysses 本身对 s 层零新代码：all2all 后全序列 4 头，sm4+pre=W 直接跑。
5. autograd 管线：all-gather/all2all/send-recv 均非 autograd 感知——复用 mcore
   `_gather_along_first_dim`/`_split_along_first_dim`（fwd gather / bwd reduce-scatter）
   的模式包一层 Function；halo 的 bwd = 反向再 send-recv 梯度并 add 到属主。
6. 验证复用 gated-short-conv 测试套件思路：conv 边界 token 与全序列逐位对齐断言。

## 5. 验证计划

- T-CP1：CP4 基线 vs dp4 同 tokens 数值对齐（iter1 loss + MS_FA_DEBUG 逐层参数核对）
- T-CP2：conv/SWA halo 边界 token 精确性（halo 输出 vs 全序列参考 allclose 到 bf16 地板）
- T-CP3：吞吐矩阵 @32K：cp4_基线 / cp4_halo / dp4(=35.9k 参照)
- 全部走 wisemlops launch.py + RESULTS.md 记档；判据同 iso-param 纪律

## 6. 先决问题：显存墙重测（CP 必要性的前提）——已实测

[S,S] mask 消失后注意力侧无超线性项，但 **dp4 64K MBS1 实测仍 OOM**（60.96GB 卡）：

- 崩点：`gpt_model.py:310` → LM head linear，**logits [65536, 64512] bf16 = 7.88 GiB 尖峰**
  （S×V，线性但常数大：V=64512 是 padded 词表），叠加当时已分配 55.87 GiB（无重计算激活）。
- 墙的解剖：**全部线性**（激活 + logits 都随 S 线性），32K 合计 ~34GB fits，64K 合计 ~68GB 越墙。
- 推墙的三条路（按代价排序）：
  1. `recompute-granularity=full`（~+33% 时间换 5-10× 激活缩减）——**已实测解锁**：
     64K dp4+full-recompute = **2898.2 ms/iter = 22,613 tok/s/NPU**（32K 的 63%）。
     分解验证：理想线性 2×913.7=1827ms；f 层 O(S²) ×4（3×88ms→1056ms 超线性）；
     recompute ~+590ms；预测 2950 ≈ 实测 2898 ✓。**64K 迭代里 f 层占 ~36%**——
     长序列吞吐的结构杠杆是 f 层数量/窗口化（d 族 c/f/s 配比），不是并行方案。
  2. chunked CE / 分块 LM head（logits 只物化 [chunk,V]，~50 行 patch，消除 7.88GB 尖峰）
     ——单用不够（激活 56GB 仍超墙），需与 recompute 同用，是 128K 的必要件（尖峰 15.75GB）。
  3. **CP4**——见下，对训练吞吐不成立。

**CP 必要性判定（负结论）**：GBS≥卡数时 CP4 不省任何一项——每 rank token 数相同
（MBS4×16K ≡ MBS1×64K = 64K/rank），激活相同，**logits 尖峰也相同**（LM head 在本片
64K 行 × 64512 词表照跑 = 7.88GB），还要多付 ~93-186ms comm + ulysses 小头数 kernel 损失。
CP 的真实场景收窄为：GBS<卡数、单样本超卡、长上下文 eval/推理。32K 的 35.9k 与 64K 的
22.6k 都属于 dp4；CP+SWA+conv 基线（§2-§5）保留为基础设施与 eval 路径，不作训练吞吐优先项。

## 7. 实测数据（4×910B, HCCL, bf16）

| 原语 | 大小/rank | 时间 | 带宽 |
|---|---|---|---|
| all_gather | 16MB（→64MB） | 0.980ms | 51.4 GB/s 入 |
| all_to_all_single | 16MB | 0.343ms | 35.0 GB/s 等效 |
| p2p send+recv | 256KB（SWA halo） | 0.564ms | 延迟地板 |
| p2p send+recv | 12KB（conv halo） | 0.695ms | 延迟地板 |
| p2p send+recv | 8MB（ring KV 块） | 0.937ms | 8.5 GB/s |

推算依据：MBS4 = GBS4@CP4（131,072 tok/iter）；注意力层 all2all 体积 =
q(24MB)+k(6MB)+v(6MB)+out(24MB)+入向同量 ≈ 120MB/样本/rank，×4 样本按 35GB/s 线性外推。
