# common — 共享基础件

各线复用、无引擎依赖的最小工具层；纯 stdlib，可被任意模块安全 import。

| 文件 | 职责 |
|---|---|
| `paths.py` | `REPO_ROOT` / `repo_root()` / `data_dir()` / `reports_dir()` / `ensure_dir()`；路径相对 `__file__` 解析，`GITCG_DATA_DIR` / `GITCG_REPORTS_DIR` 可覆盖 |
| `seeding.py` | `stable_hash()` / `derive_seed()`——BLAKE2b 31-bit，跨进程/跨机、免疫 Python hash randomization |
| `jsonl.py` | `append_jsonl` / `iter_jsonl` / `read_jsonl` / `dumps`——一行一记录，撕裂尾行容错（断点续跑前提） |
| `lock.py` | `load_engine_lock()` / `runtime_metadata()`——把引擎 commit + 卡池版本 + 运行时戳进每个 run 的元数据（D4） |

## 约定

- **密钥永不入库/不进日志**；只放 gitignored 的 `.env`。
- **落盘统一走 `jsonl` 助手**，保持"一局/一事件一行"与尾行容错。
- **路径统一走 `paths`**，禁止硬编码仓库根或相对 cwd 的路径。
- **种子统一走 `seeding`**，配对/分片种子禁止用裸 `random`/`hash()`。
- **版本统一走 `lock`**，新 run 必须从 `configs/engine.lock` 拷贝并随元数据保存。

测试：`tests/test_jsonl.py`；`lock` 的指纹护栏经 `eval/` 与 `npc/` 的 `.meta.json` 用例间接覆盖。
