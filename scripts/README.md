# scripts

| 目录 | 用途 |
|------|------|
| [`papers/`](papers/) | 论文处理工具：配图抓取、PDF 裁图、表格裁切、PDF 压缩 |
| [`site/`](site/) | 知识站点：把 `docs/` 的 Markdown 构建成 HTML（MkDocs Material） |

## 知识站点

`docs/` 下的 Markdown 是唯一源文件。站点构建到仓库根的 `site/`，不入库。

```bash
scripts/site/site.sh serve     # 本地预览 http://127.0.0.1:8732 ，改 md 自动刷新
scripts/site/site.sh build     # 构建到 site/，可放到任意静态托管
scripts/site/site.sh check     # 严格构建：断链、锚点错误即失败
```

`serve` 自己在内存里构建，**不需要先 build，也和 deploy 无关**；`build` 只在要拿到静态文件（部署或离线拷贝）时用。端口可用参数或 `SITE_ADDR` 指定。在 SSH 远程机器上预览时，`127.0.0.1` 只有服务器自己能访问，二选一：

- 本机开端口转发：`ssh -N -L 8732:127.0.0.1:8732 <user>@<server>`，然后打开 http://127.0.0.1:8732/
- 监听内网：`scripts/site/site.sh serve 0.0.0.0:8732`，然后打开 `http://<server-ip>:8732/`（同网段的人都能访问）

clone 后只需要 Python ≥ 3.10：有 [uv](https://docs.astral.sh/uv/) 时在临时环境里装依赖，不碰项目 `.venv`；没有 uv 时自动在 `.venv-site/` 建 venv。依赖版本固定在 `site/requirements.txt`。

| 文件 | 作用 |
|------|------|
| `mkdocs.yml`（仓库根） | 站点配置：主题、Markdown 扩展、导航、排除项 |
| `site/hooks.py` | 构建期把 GFM 写法规范成 Python-Markdown 能正确渲染的形式，只处理内存中的文本，不改源文件 |
| `site/overrides/` | 页面头部脚本、版式 CSS 与切换菜单、MathJax 配置 |
| `site/requirements.txt` | 固定版本的构建依赖 |
| `site/site.sh` | build / serve / check / deploy / clean 入口 |

版式有三套，读者在顶栏右侧的「版式」菜单里切换，选择记在浏览器里，所有页面生效。默认版式由 `mkdocs.yml` 的 `extra.style` 决定，构建时可用 `SITE_STYLE=notion` 临时改默认值。

| 名称 | 版式 |
|------|------|
| `docs`（默认） | 文档型：白色顶栏 + 顶部领域标签，正文较宽 |
| `notion` | 阅读型：隐藏顶部标签，所有领域在左侧栏，正文行宽收窄 |
| `paper` | 学术型：暖白背景 + 霞鹜文楷（选中时才从 CDN 加载），布局同阅读型 |

实现上站点只构建一次（开启顶部标签、不剪裁侧栏），三份样式都按 `<html data-site-style>` 限定作用范围：

- `site/overrides/main.html`：在首屏渲染前读取选择，避免切页闪烁
- `site/overrides/assets/style-switcher.js`：顶栏菜单
- `site/overrides/assets/extra.css`：共用修正（固定根字号、标题字重、中文字体），以及「无标签版式」下撤销 Material 的侧栏提升
- `site/overrides/assets/styles/<名称>.css`：各版式的配色与尺寸
- `site/hooks.py` 的 `STYLES`：版式列表

新增版式时，在 `STYLES` 里加一项，再写一份对应的 CSS 即可。

渲染方面的约定：

- 公式用 MathJax 3 渲染（`$…$`、`$$…$$`），从 jsDelivr CDN 加载；字体用系统字体，不请求 Google Fonts。
- `hooks.py` 修正的写法：2 或 3 格缩进的嵌套列表；紧贴段落、前面没有空行的列表、表格和 `$$`；`$$` 块内部的空行；表格单元格公式里的 `|`；没有被引用的脚注定义；指向 `docs/` 之外的链接（改写成 GitHub 链接）。
- 论文 PDF、没有被任何 Markdown 引用的图片不发布（约 100 MB）。
- 侧边栏按目录自动生成，页面标题取文中第一个 H1；`zh.md` / `en.md` 显示为「<论文> · 中英对照 / 英文原文」。

### 部署到 GitHub Pages

[Publish knowledge site](../.github/workflows/publish-site.yml) 监听 `ai-learn/main` 的 `docs/**`、`mkdocs.yml`、`scripts/site/**` 和该工作流自身的更新。推送后自动执行严格构建，通过后将产物交给独立的发布任务。任务读取最新 main，串行发布，保留目标仓库的 `.github/`、`CNAME` 和 `.nojekyll`。失败的构建不会覆盖线上内容。

#### 首次授权与维护

1. 发布仓库的 Pages 来源保持 **Deploy from a branch → main → / (root)**。默认的 `GITHUB_TOKEN` 只适用于当前仓库，跨仓库发布需要独立凭据。
2. 在 GitHub [创建细粒度令牌](https://github.com/settings/personal-access-tokens/new)，选择资源所有者 `torelax`，仅允许 `torelax.github.io` 仓库的 **Contents → Read and write**，其余保留默认值。设置有效期并在到期前轮换。
3. 在 [ai-learn 的 Actions Secrets](https://github.com/torelax/ai-learn/settings/secrets/actions) 中添加仓库密钥 `PAGES_DEPLOY_TOKEN`。不要把令牌写进代码、日志、聊天或命令行参数。发布凭据只供发布任务使用。
4. 在 [Actions](https://github.com/torelax/ai-learn/actions/workflows/publish-site.yml) 选择 **Run workflow → main**。检查 build、publish 和[目标仓库 Pages 部署](https://github.com/torelax/torelax.github.io/actions)。核对 [线上源码版本](https://torelax.github.io/site-revision.txt) 与实际构建的提交。
5. 构建失败时修正文档或依赖后推送。遇到写入权限错误时检查密钥、过期时间与分支保护。版本验证超时先检查目标部署，确认后再运行工作流。回滚时在源码仓库撤销有问题的文档提交并推送，避免直接修改生成文件。

#### 本地应急发布

本地发布前确认自动任务已结束。以下脚本独立构建当前工作区，不经过 Actions 的发布任务。

站点发布在 https://torelax.github.io/ ，发布仓库是 [torelax/torelax.github.io](https://github.com/torelax/torelax.github.io)。构建产物只进那个仓库，不进本仓库历史。

```bash
scripts/site/site.sh check         # 严格构建并检查链接，仅在本地运行
scripts/site/site.sh deploy        # 构建并显示变更摘要，确认后推送；加 -y 跳过确认
```

- 发布前检查 Git 写权限和 `rsync`，发布后核对工作流与线上内容。完整流程见 [GitHub Pages 构建与发布](../AGENTS.md#github-pages-构建与发布)。
- Pages 仓库的内容完全由 `site/` 决定，那边手工加的文件会在下次部署时被删除
- 脚本把 `site/` 同步到 `.site-deploy/`（Pages 仓库的本地克隆，已 gitignore），写入 `.nojekyll`，提交信息带上本仓库的 commit
- 走 HTTPS 推送，使用本机 git 凭据；换仓库或子路径时设置 `PAGES_REPO`、`PAGES_BRANCH`、`SITE_URL`
- 站点约 330 MB，在 GitHub Pages 1 GB 的上限之内；每次部署只有变动的页面和图片会新增到 Pages 仓库的历史里

## 论文工具

论文目录约定见[阅读笔记指南](../docs/paper-reading-guide.md)：`docs/<领域>/<专题>/<Name>/{<Full Title>_<arxiv>.pdf, zh.md, figs/}`。所有工具的路径参数可以写成相对当前目录，也可以写成相对 `docs/`，在仓库任意位置运行均可。

| 脚本 | 用途 | 外部依赖 |
|------|------|----------|
| `papers/fetch_figures.py <dir>...` | 从 arXiv HTML / ar5iv 下载论文原图到 `figs/figNN.png`；arXiv 号从 PDF 文件名读取，没有 PDF 时用 `--arxiv` | 无 |
| `papers/pdf_figures.py <dir>... [--embed zh.md]` | 兜底：按 “Figure N:” 图注从 PDF 裁图；默认不覆盖已有的 HTML 原图 | PyMuPDF |
| `papers/crop_tables.py <dir>... [--tables 2,3]` | 按表格横线从 PDF 裁出表格原排版到 `tables/tableNN.png` | poppler、Pillow |
| `papers/shrink_pdf.py <pdf或目录>... [--dry-run]` | 首次提交前压缩 PDF 中的位图（默认 150 dpi，视觉论文用 `--quality printer`） | ghostscript、poppler |

```bash
python3 scripts/papers/fetch_figures.py embedding/E5-Mistral
uv run --with pymupdf python3 scripts/papers/pdf_figures.py embedding/RocketQA/RocketQA
uv run --with pillow python3 scripts/papers/crop_tables.py embedding/Margin-MSE --tables 2,3
python3 scripts/papers/shrink_pdf.py embedding/DINO/DINOv3 --quality printer --dry-run
```

`papers/_paths.py` 是这几个脚本共用的路径解析与 arXiv 号识别。
