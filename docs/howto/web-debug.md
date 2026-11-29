# howto — Web 观察员调试接口

> 协议权威：`web/README.md`「观察员协议」。定位：观察模型 vs 模型 / 模型 vs 人类，
> 不进口径验收。NPC PvE 相关能力是辅助实验，随时可能移除，不对可用性作要求。

## 启动

```bash
cd engine-overlay && bash scripts/standalone.sh   # 浏览器端 overlay
python web/ai_rpc_server.py --policy "neural:<model.pt>#t=0" --ai-deck <deck>
# 观察员位也交给模型（观战两个模型）：
python web/ai_rpc_server.py --policy "neural:<a.pt>#t=0" \
  --policy-other "neural:<b.pt>#t=0" --ai-deck <deck_a>
```

浏览器 `http://localhost:5173/`：勾「AI 对手（HTTP 桥）」；观察员位选人类或模型；
填双方牌组、先手（观察员侧/模型侧）、随机种子，然后开局。

## 协议要点

- **模型位固定**（`--policy`，日志里的 `model_seat` / `ai_seat`）；观察员位由
  `observer_side=human|model` 决定，模型时用 `--policy-other`。
- **双方牌组、先手、种子**都是观察员显式输入；同牌组+先手+seed 可复现。
- 端口**原样转发** `notification.state` 与 RPC 请求；不掩码/解掩码、不补上帝视角、
  不注入观察员信息。模型看到的就是训练/`envs.match` 的同一份公开观测。
- 每 session 一份共享 `MatchHistory`：模型座位的决策由桥记录，人类座位由浏览器
  把 `request`/`response`/`notification.state` 回传 `/decision`；历史模型的输入与训练同构。
- 桥按 `(session, who)` 隔离，`/notify` 带 `seq` 护栏；决策不吃陈旧状态。
- 日志落 `data/web/<时间戳>_<session>/`（`session.json` / `decisions.jsonl` /
  `summary.json` / `game_log.json`），其中 `session.json` 记录 seed、座位、牌组与 spec。
- 续局：`/session` 带 `resume` → 桥回 `seq_base`；桥 IO 故障局标 `aborted`，不算胜负。

## 冒烟

```bash
python -m pytest tests/test_web_rpc_server.py -q
```
