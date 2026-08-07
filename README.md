# nnjwb

> “你能教我不？” —— 把技术文档语料变成交互式教学环境的 CLI 工具。

nnjwb 把 [oh-my-wikibro](https://github.com/fuyurost/oh-my-wikibro) 抓取整理的技术文档语料（`corpus.jsonl` / `corpus.json` / `.md`）转换成一个可以自学的交互式教学环境：既可以一键生成本地可离线打开的静态站，也可以启动一个带 AI 助教的实时教学服务。

## 功能

- **`build`** —— 将语料编译为单文件离线静态站，双击即可浏览。
- **`serve`** —— 本地实时教学环境，内置 AI 助教：随堂答疑、实时出题、开放题批改。
- **交互式向导** —— 裸跑 `nnjwb`，通过向导逐步选择语料、配置模型、进入教学。
- **大纲审阅与编辑** —— 教学前先审阅语料大纲，可按需增删改章节。
- **滚动复习** —— SRS 间隔重复，帮助巩固学过的内容。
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
