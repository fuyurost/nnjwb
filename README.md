# nnjwb

> “你能教我不？” —— 把技术文档语料变成交互式教学环境的 CLI 工具。

nnjwb 把 [oh-my-wikibro](https://github.com/fuyurost/oh-my-wikibro) 抓取整理的技术文档语料（`corpus.jsonl` / `corpus.json` / `.md`）转换成一个可以自学的交互式教学环境：既可以一键生成本地可离线打开的静态站，也可以启动一个带 AI 助教的实时教学服务。

## 功能

- **`build`** —— 将语料编译为单文件离线静态站，双击即可浏览。
- **`serve`** —— 本地实时教学环境，内置 AI 助教：随堂答疑、实时出题、开放题批改。
- **交互式向导** —— 裸跑 `nnjwb`，通过向导逐步选择语料、配置模型、进入教学。
- **大纲审阅与编辑** —— 教学前先审阅语料大纲，可按需增删改章节。
- **滚动复习** —— SRS 间隔重复，帮助巩固学过的内容。
- **考试** —— 盲答模式（不提供文档查看），提交后统一批改，按概念统计错误并自动记入错题本。
- **错题本** —— 自动记录课程练习与考试中答错的题，可按未解决 / 已解决筛选。
- **代码审查** —— 粘贴代码，AI 按行批注（讲解 / 纠错 / 改进 / 复杂度），并给出修正版与复杂度规模推演。
- **大测验** —— 课程综合复习：基于历史错误知识点出算法题，隐藏用例在本机沙箱真实判题，附逐题用例表与综合质量审查。
- **MD3 界面** —— 遵循 Material Design 3 视觉规范。
- **三方许可声明** —— 随附 `THIRD_PARTY_LICENSES.txt`，完整列出第三方库许可。

## 安装

需要 Python 3.10+：

```bash
pip install -e .[dev]
```

## 快速开始

```bash
# 交互式向导（推荐先试这个）
nnjwb

# 生成单文件离线静态站，然后双击 out/index.html
nnjwb build <语料路径>

# 启动本地实时教学环境，浏览器访问 http://127.0.0.1:8765
nnjwb serve <语料路径>

# 滚动复习（SRS 间隔重复）
nnjwb review
```

## 配置

通过环境变量配置 LLM（OpenAI 兼容接口均可）：

| 变量 | 说明 |
| --- | --- |
| `NNJWB_API_KEY` | API 密钥 |
| `NNJWB_BASE_URL` | API 基地址（向导默认 `https://api.deepseek.com`） |
| `NNJWB_MODEL` | 模型名称 |

向导会自动调用模型列表接口（`GET /models`）拉取可用模型供选择，无需手动填写模型 ID。

## 语料格式

与 oh-my-wikibro 输出格式兼容，支持 `corpus.jsonl` / `corpus.json` / 纯 `.md` 文件。主要字段：

| 字段 | 说明 |
| --- | --- |
| `site` | 来源站点 |
| `title` | 页面标题 |
| `url` | 原文链接 |
| `path` | 页面路径 |
| `markdown` / `text` | 正文内容 |
| `pages` | 子页面列表 |

## 架构

```
src/nnjwb/
├── corpus.py        # 语料解析与加载
├── llm.py           # LLM 客户端（OpenAI 兼容接口，模型列表自动拉取）
├── prompts.py       # 提示词模板
├── curriculum.py    # 教学大纲
├── template.py      # 静态站模板（build 输出）
├── server.py        # 本地 serve 服务
├── sandbox.py       # 本地沙箱判题（大测验隐藏用例真实运行）
├── wizard.py        # 交互式向导
└── review.py        # 滚动复习（SRS）
```

## 测试

```bash
python -m pytest tests/ -q
```

## 许可

AGPL-3.0，见 [LICENSE](LICENSE)。第三方库许可见 [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt)。

## 致谢

- [oh-my-wikibro](https://github.com/fuyurost/oh-my-wikibro) —— 语料格式兼容。
- Oh My Pi —— UI 设计理念。
- Material Design 3 —— 视觉规范。

## 学习区（Learning Zone）

`nnjwb serve` / `nnjwb build` 成功后，工具会把该课程自动注册为一个「学习区」：记录课程标题、输出目录与语料路径，保存在用户目录的本机配置文件（`~/.nnjwb/config.json`）中，下次无需重新提问即可打开。

向导首页在存在已注册学习区时，第一项变为「打开已有学习区（N）」：选择一个学习区后可以

- **打开** —— 启动实时教学环境，复用该目录下已有的 `curriculum.json`（不重新生成）；
- **删除该学习区** —— 只删除注册信息，绝不删除任何文件。

## 开发者模式（nnjwb dev）

`nnjwb dev` 进入开发者模式菜单：

1. **查看当前配置** —— API Key 打码显示（只露首尾各 4 位）。
2. **清空 API Key（一键）** —— 确认后立即清除本机保存的 Key。
3. **学习区管理** —— 列出已注册学习区，可选择删除注册（不删文件）。
4. **清理输出目录** —— 扫描当前目录下所有以 `out` 开头的目录（`out`、`out-real`、`out-serve` 等），按序号选择后确认删除；绝不触碰源码、测试或其他文件。
5. **清空学习数据** —— 删除错误本（`error-book.json`）与考试会话（`sessions/`），仅删除已存在的路径；没有则提示「未找到学习数据」。
6. **打印配置文件位置**。

## API Key 本机存储

在向导中输入 API Key 时可以确认保存到本机：

- 位置：`~/.nnjwb/config.json`（可用环境变量 `NNJWB_CONFIG_DIR` 覆盖）。
- 仅限本设备：Windows 下保存时用 `icacls` 收紧文件 ACL（仅当前用户可读写），且该目录位于用户目录、不在仓库内，Key 永远不会进入仓库或被分发。
- 读取优先级：命令行参数 > `NNJWB_API_KEY` > `OPENAI_API_KEY` > 本机配置。
- 再次进入向导时，API Key 提问会显示「本机已保存，直接回车使用」，回车即可沿用保存的 Key。
