# Fork Delta

本文件记录 fork (`summereasy/pi-commandcode-provider`) 相对于上游 (`CommandCodeAI/pi-commandcode-provider`) 的独有改动，方便追踪上游同步与合并冲突处理。

最后更新: 2026-12-19

---

## main 分支保留改动

### 1. 离线缓存、内置元数据补全、协议路由与 Jev 分类器

- **日期**: 2026-12-15
- **提交**: `63f4eaf` — `feat: offline cache, builtin metadata enrichment, OpenAI-first routing, Jev classifier, and sync script`
- **变更**:
  - 启动不阻塞网络：接入 pi 原生 `refreshModels` + `models-store.json` 持久化模型列表，离线刷新失败仅发轻量 TUI 提示。
  - 从 pi 内置模型目录自动补全 `thinkingLevelMap`、vision `input`、`reasoning`、`promptCache`，使模型无需手写 `models.json` 覆写即可暴露 `xhigh`/`max`。
  - 多端点非 Claude 模型优先走 OpenAI 兼容协议（`claude-*` → `/messages`、`gpt-*` → `/responses`、其余 → `/chat/completions`）。
  - 内置注册 TypeSafe Jev 决策模型（`typesafe/jev`、`typesafe/jev-1.14.0`，走 `/provider/v1/systemone`，且不附带会触发 422 的 `x-cmd-zdr` 请求头）。
- **文件**:
  - `index.ts`
  - `test.ts`
  - `package.json` / `package-lock.json`

### 2. 仅从第一方内置目录继承 `maxTokens` / `contextWindow`

- **日期**: 2026-12-15
- **提交**: `98765ed` — `fix: inherit maxTokens only from first-party builtin entries`
- **变更**:
  - `maxTokens`/`contextWindow` 仅通过 `resolveFirstPartyBuiltinModel()` 从第一方厂商目录继承（默认兜底 `32768`），避免 OpenRouter/OpenCode 等聚合渠道的 route-level cap 导致 Command Code 网关返回 HTTP 400。
  - 增加版本段别名剥离（如 `deepseek-v4.1-flash` → `deepseek-flash`），并将 `maxTokens` clamp 到 `contextWindow`。
- **文件**:
  - `index.ts`
  - `test.ts`

### 3. Fork 同步基建

- `FORK_DELTA.md` — 本改动清单
- `scripts/sync-upstream.sh` — 检查、拉取并合并 `upstream/main`，随后运行 `npm run check && npm test`

---

## 同步记录

| 日期 | 操作 |
|---|---|
| 2026-12-15 | 基于 `CommandCodeAI/pi-commandcode-provider@26e5fe6` 创建 fork 并完成全部核心改造 |
