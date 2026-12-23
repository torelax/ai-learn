# ai-learn 工作约定

## 开始任务

- 在仓库根目录运行 `git status --short --branch`，检查目标文件的已有改动和适用的目录级指令。保留未提交成果，避免覆盖用户修改。提到上一会话时，先核对工作区和 Git 历史。
- 研读论文、更新技术报告或同步 Notion 前，先读 [论文阅读与同步指南](docs/paper-reading-guide.md)。查找已有报告和页面，优先原位更新。
- **一篇论文维护一份具名主文和一个 Notion 阅读入口。** 补充解读去重后写入相关章节，用「补充分析」区分作者结论与独立推导。不要创建独立解读文件、Notion 子页或重复入口。保留已有系列合页、技术总章和个人笔记。
- 任务限定只读、本地修改或暂不同步时遵守该范围。提交源码、发布网站和清理 Notion 页面分别按用户授权执行。

## 仓库地图

| 路径 | 用途 |
|---|---|
| `docs/embedding/`、`docs/llm/`、`docs/post-training/` | 阅读报告、技术专题与原始资料。具名 Markdown 是 Notion 和站点的正文来源 |
| `scripts/papers/` | 获取配图、裁切图表、压缩新 PDF，详见 [脚本说明](scripts/README.md) |
| `mkdocs.yml`、`scripts/site/` | MkDocs 配置、构建钩子和发布脚本。三套版式在 `scripts/site/overrides/`，默认版式由 `extra.style` 指定 |
| `embedding/`、`torch/`、`refs/` | 练习和参考代码 |
| `agent/` | Agent 练习。`agent/phistory/` 是独立仓库，勿纳入本仓库提交 |

临时脚本、下载缓存、同步和验证记录放在仓库外的 `work/`。不要把生成的 HTML、`site/`、`.site-deploy/` 或临时材料提交到源码仓库。

## 编辑与验收

1. 更新论文时核对原文版本、公式、图表、实验条件和结论。同步维护受影响的索引和交叉引用。修改可执行示例时运行相关示例或测试。
2. 新写或大改论文报告后，按阅读指南主动全文同步至已确认的 Notion 原页。先读后改，限于报告区域，回读核对。仅当首次落点不明时询问。删除、移入回收站或清理历史内容须有明确授权。
3. 修改文档、导航、主题或构建逻辑后运行 `scripts/site/site.sh check` 和 `git diff --check`。检查受影响的渲染页。未进入站点的文件还需单独验证相对链接、命令和路径。
4. 仅在用户要求时提交或推送。核对目标仓库与分支，按路径暂存，运行 `git diff --cached --stat` 和 `git diff --cached --check`。不修改 Git 配置，不强推。推送后比对本地提交与远端分支 SHA。
5. 回复时区分本地检查、Notion 同步、源码推送和线上发布，给出本次实际完成的结果、相关链接及未验证项。

## GitHub Pages 构建与发布

源码在 [torelax/ai-learn](https://github.com/torelax/ai-learn)，公开站点为 [torelax.github.io](https://torelax.github.io/)。GitHub Pages 从 [发布仓库](https://github.com/torelax/torelax.github.io) 的 `main` 根目录提供服务。**推送到 main 的文档、站点配置、构建脚本和发布工作流变更会触发自动发布。** 本地 check 不发布。

在仓库根目录执行。脚本优先使用 uv 和固定版本的 `scripts/site/requirements.txt`，缺少 uv 时使用 `.venv-site/`。

| 命令 | 作用 |
|---|---|
| `scripts/site/site.sh check` | 清空并严格构建 `site/`，断链、无效锚点等警告会导致失败 |
| `scripts/site/site.sh build` | 普通全量构建，仅生成本地静态文件 |
| `scripts/site/site.sh serve` | 本地预览，默认地址为 `http://127.0.0.1:8732/` |
| `scripts/site/site.sh deploy` | 重新构建，准备发布差异，确认后提交并推送到 Pages 仓库。明确授权且已核对范围时可用 `deploy -y` |

### 自动发布（默认）

- [发布工作流](.github/workflows/publish-site.yml) 串行处理 main 的更新。源码推送前检查公开范围，确认无敏感材料。不要在推送后重复手工部署。
- 检查 [Actions 运行结果](https://github.com/torelax/ai-learn/actions/workflows/publish-site.yml)。构建通过后，单独的发布任务同步静态文件，并通过线上 `site-revision.txt` 验证实际发布的源码版本。首次授权与失败恢复见[脚本说明](scripts/README.md#部署到-github-pages)。
- 手动重建优先在 Actions 对 main 执行 Run workflow。仅在需要本地应急发布时使用下列步骤，避免和自动任务同时推送。

### 本地应急发布

- 核对 `git status`、发布目标、Git 写权限及 `rsync`。默认使用上述仓库、分支与站点地址，检查 `PAGES_REPO`、`PAGES_BRANCH`、`SITE_URL` 是否被覆盖。若同时要求提交和发布，先提交并推送源码，再从验证过的版本发布。
- 先运行严格检查。部署脚本按**当前工作区**重新构建，可能包含未提交文件。检查公开范围，尤其是索引、图片和搜索结果。PDF、本地 HTML、未引用图片和阅读指南按现有配置不发布。
- `.site-deploy/` 是临时发布副本。脚本可能重置该目录，并通过 `rsync --delete` 移除发布仓库中构建结果之外的文件，再补上 `.nojekyll`。先检查远端独有文件（如 `CNAME`）和本地副本中的手工修改。存在应保留内容时，先在隔离副本中保护这些文件并复核差异。不要在源码仓库执行清空或重置操作。

### 发布后

1. 核对发布仓库的提交和远端 SHA。脚本提示无变化时，核实线上版本再报告结果。
2. 检查 [Pages 工作流](https://github.com/torelax/torelax.github.io/actions) 中对应提交的构建与部署状态。失败时查看日志，区分本地构建、推送和 Pages 部署故障。
3. 从公网核对首页、目标文章、关键图片、`search/search_index.json` 和 `sitemap.xml`。改名或合并后检查导航和搜索是否仍指向失效页面。确认新版内容可访问后再报告发布成功，附站点链接和发布提交。
