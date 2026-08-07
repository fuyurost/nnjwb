"""交互式向导：questionary 驱动的引导式 CLI 流程（裸运行 nnjwb 时进入）。

与 cli.py 的 build/serve 命令共享同一条生成/渲染/服务管线
（generate_and_render / run_serve），向导只负责提问与编排。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import questionary

from .cli import _load_existing_curriculum, _register_zone, generate_and_render, run_serve
from . import config
from .corpus import CorpusError, load_corpus
from .curriculum import CurriculumError
from .llm import LLMError, chat, list_models, resolve_config
from .review import review_curriculum
from .template import render

BANNER = "nnjwb 交互向导 — 把 oh-my-wikibro 语料变成交互式教学环境"

MODE_BUILD = "生成静态站（build）"
MODE_SERVE = "启动实时教学环境（serve）"
MODE_REVIEW = "审阅或修改已有大纲（review）"
MODE_OPEN_ZONE = "打开已有学习区"
MODE_EXIT = "退出"

MODEL_DEEPSEEK = "deepseek-chat"
MODEL_GPT = "gpt-4o-mini"
MODEL_CUSTOM = "自定义…"

DEFAULT_BASE_URL = "https://api.deepseek.com"
OUT_DIR = Path("out")
SERVE_HOST = "127.0.0.1"
SERVE_PORT = 8765

LESSONS_MAX = 30
EXERCISES_PER_LESSON = 4
MAX_CONTEXT_TOKENS = 50000

MISSING_KEY_WARNING = "未检测到 API Key，生成课程需要设置 NNJWB_API_KEY 或在此输入"

_CORPUS_NAMES = ("corpus.jsonl", "corpus.json", "corpus.md")

OMWB_URL = "https://github.com/fuyurost/oh-my-wikibro"


def _link(text: str, url: str) -> str:
    """用 OSC-8 终端超链接包裹文本（Windows Terminal 支持）。"""
    return "\x1b]8;;" + url + "\x1b\\" + text + "\x1b]8;;\x1b\\"


TIP_OMWB = "提示：如需把文档提取为语料，建议使用 " + _link("oh-my-wikibro", OMWB_URL) + "。"


class Prompter:
    """questionary 之上的薄抽象；KeyboardInterrupt/EOFError 优雅降级（""/False）。"""

    def select(self, message: str, choices: list[str], default: str | None = None) -> str:
        try:
            return questionary.select(message, choices=choices, default=default).unsafe_ask()
        except (KeyboardInterrupt, EOFError):
            return ""

    def text(self, message: str, default: str = "", secret: bool = False) -> str:
        try:
            question = questionary.text(message, default=default, is_password=secret)
        except TypeError:
            # prompt_toolkit 2.x / questionary 1.x 使用 password 参数
            question = questionary.text(message, default=default, password=secret)
        try:
            return question.unsafe_ask()
        except (KeyboardInterrupt, EOFError):
            return ""

    def confirm(self, message: str, default: bool = True) -> bool:
        try:
            return questionary.confirm(message, default=default).unsafe_ask()
        except (KeyboardInterrupt, EOFError):
            return False


def make_prompter() -> Prompter:
    """构造真实 questionary 驱动的 Prompter。"""
    return Prompter()


# ---------------------------------------------------------------- 通用问答


def _auto_detect_corpus() -> str:
    for name in _CORPUS_NAMES:
        path = Path.cwd() / name
        if path.exists():
            return str(path)
    return ""


def _ask_corpus(prompter: Prompter) -> str | None:
    """语料路径问答；返回路径，用户中断时返回 None。"""
    print(TIP_OMWB)
    default = _auto_detect_corpus()
    while True:
        value = prompter.text(
            "语料路径（corpus.jsonl / corpus.json / corpus.md）：",
            default=default,
        )
        if not value:
            return None
        if Path(value).exists():
            return value
        print(f"语料文件不存在: {value}")
        default = ""


def _ask_model(prompter: Prompter, base_url: str, api_key: str) -> str | None:
    """模型选择：有 key 时优先从接口拉取，失败或无 key 时回退到内置列表。"""
    fetched: list[str] = []
    if api_key:
        try:
            fetched = list_models(base_url, api_key)
        except LLMError as exc:
            print(f"模型列表拉取失败: {exc}")
    if fetched:
        print(f"已从接口拉取 {len(fetched)} 个模型")
        choices = [*fetched, MODEL_CUSTOM]
        default = os.environ.get("NNJWB_MODEL")
        if default not in fetched:
            default = fetched[0]
        custom_default = "deepseek-chat"
    else:
        choices = [MODEL_DEEPSEEK, MODEL_GPT, MODEL_CUSTOM]
        default = MODEL_DEEPSEEK
        custom_default = ""
    choice = prompter.select("请选择模型：", choices, default=default)
    if choice == MODEL_CUSTOM:
        name = prompter.text("模型名称：", default=custom_default)
        return name or None
    return choice or None


def _ask_base_url(prompter: Prompter) -> str:
    default = (
        os.environ.get("NNJWB_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or DEFAULT_BASE_URL
    )
    value = prompter.text("Base URL：", default=default)
    return value or default


def _ask_api_key(prompter: Prompter) -> str:
    saved = config.get_api_key()
    env_key = os.environ.get("NNJWB_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    default = env_key or saved or ""
    if saved:
        message = "API Key（本机已保存，直接回车使用）："
    else:
        message = "API Key（留空则使用环境变量）："
    value = prompter.text(message, default=default, secret=True)
    if not value:
        # 留空：已保存的 key 直接沿用（questionary 回车会带默认值，这里兜底）。
        return saved
    if value != saved:
        if prompter.confirm(
            "保存 API Key 到本机（仅此设备；配置文件在用户目录，已限制访问权限）？",
            default=True,
        ):
            config.set_api_key(value)
    return value


def _ask_port(prompter: Prompter) -> int | None:
    default = str(SERVE_PORT)
    while True:
        raw = prompter.text("监听端口：", default=default)
        if not raw:
            return None
        try:
            port = int(raw)
        except ValueError:
            print("端口必须是 0-65535 的整数")
            default = raw
            continue
        if not 0 <= port <= 65535:
            print("端口必须是 0-65535 的整数")
            default = raw
            continue
        return port


def _build_opts(title: str) -> dict:
    return {
        "title": title,
        "lessons_max": LESSONS_MAX,
        "exercises_per_lesson": EXERCISES_PER_LESSON,
        "max_context_tokens": MAX_CONTEXT_TOKENS,
        "prompt_file": None,
    }


def _chat_fn(key: str | None, base: str, model: str):
    """向导用的 LLM 调用器（生成/重写要 JSON，保持默认 json_mode）。"""

    def chat_fn(messages: list[dict]) -> str:
        return chat(messages, api_key=key, base_url=base, model=model)

    return chat_fn


# ---------------------------------------------------------------- 各模式流程


def _build_flow(prompter: Prompter, out: Path, host: str) -> None:
    corpus_input = _ask_corpus(prompter)
    if corpus_input is None:
        return
    try:
        units = load_corpus(corpus_input)
    except CorpusError as exc:
        print(str(exc))
        return
    site = units[0].site if units else ""
    title = prompter.text("课程标题：", default=site)
    base = _ask_base_url(prompter)
    key = _ask_api_key(prompter)
    model_name = _ask_model(prompter, base, key)
    if model_name is None:
        return
    if not key:
        print(MISSING_KEY_WARNING)
    opts = _build_opts(title)
    print("正在生成课程大纲（约 10-30 秒）…")
    try:
        curriculum, _dropped = generate_and_render(
            units, opts, _chat_fn(key, base, model_name), None, out
        )
    except (CurriculumError, LLMError) as exc:
        print(f"生成失败: {exc}")
        return
    if prompter.confirm("是否现在审阅大纲？", default=True):
        updated = review_curriculum(
            prompter,
            curriculum,
            units,
            _chat_fn(key, base, model_name),
            lessons_max=LESSONS_MAX,
            exercises_per_lesson=EXERCISES_PER_LESSON,
        )
        if updated is not None:
            curriculum = updated
            render(curriculum, out)
    # 生成/渲染成功后注册学习区，使其出现在“打开已有学习区”中。
    _register_zone(out, title, corpus_input)
    if prompter.confirm("是否现在启动实时教学环境（localhost）？", default=False):
        try:
            run_serve(
                units, opts, key, base, model_name, None, False, out, host, SERVE_PORT,
                corpus=corpus_input,
            )
        except (CorpusError, CurriculumError, LLMError, ValueError, OSError) as exc:
            print(str(exc))
    else:
        print(f"已生成: {out}/index.html")


def _serve_flow(prompter: Prompter, out: Path, host: str) -> None:
    corpus_input = _ask_corpus(prompter)
    if corpus_input is None:
        return
    try:
        units = load_corpus(corpus_input)
    except CorpusError as exc:
        print(str(exc))
        return
    base = _ask_base_url(prompter)
    key = _ask_api_key(prompter)
    model_name = _ask_model(prompter, base, key)
    if model_name is None:
        return
    port = _ask_port(prompter)
    if port is None:
        return
    rebuild = prompter.confirm("重新生成课程？", default=False)
    if not key and (rebuild or not (Path(out) / "curriculum.json").exists()):
        print(MISSING_KEY_WARNING)
    try:
        run_serve(
            units, _build_opts(""), key, base, model_name, None, rebuild, out, host, port,
            corpus=corpus_input,
        )
    except (CorpusError, CurriculumError, LLMError, ValueError, OSError) as exc:
        print(str(exc))


def _open_zone_flow(prompter: Prompter, out: Path, host: str) -> None:
    """打开已有学习区：选择 → 打开（serve，复用已有课程）/ 删除注册 / 返回。"""
    zones = config.list_zones()
    if not zones:
        print("暂无已注册的学习区")
        return
    labels = [
        f"{z.get('title') or z.get('name')}（{z['out_dir']}，上次 {z['last_opened_at']}）"
        for z in zones
    ]
    choice = prompter.select("请选择学习区：", labels)
    if not choice or choice not in labels:
        return
    idx = labels.index(choice)
    zone = zones[idx]
    action = prompter.select(
        f"学习区：{choice}",
        ["打开（启动实时教学环境）", "删除该学习区", "返回"],
        default="打开（启动实时教学环境）",
    )
    if action == "删除该学习区":
        if prompter.confirm(
            f"删除学习区注册「{zone.get('title') or zone.get('name')}」？（仅删除注册，不会删除任何文件）",
            default=False,
        ):
            config.remove_zone(zone["out_dir"])
            print("已删除学习区注册")
        return
    if action != "打开（启动实时教学环境）":
        return
    # 打开 = 用注册信息走 serve：语料缺失时重新询问；复用已有 curriculum.json。
    corpus_input = zone.get("corpus") or ""
    if not Path(corpus_input).exists():
        print(f"语料文件不存在: {corpus_input}")
        corpus_input = _ask_corpus(prompter)
        if corpus_input is None:
            return
    try:
        units = load_corpus(corpus_input)
    except CorpusError as exc:
        print(str(exc))
        return
    base = _ask_base_url(prompter)
    key = _ask_api_key(prompter)
    model_name = _ask_model(prompter, base, key)
    if model_name is None:
        return
    port = _ask_port(prompter)
    if port is None:
        return
    zone_out = Path(zone["out_dir"])
    config.touch_zone(zone["out_dir"])
    try:
        run_serve(units, _build_opts(""), key, base, model_name, None, False, zone_out, host, port)
    except (CorpusError, CurriculumError, LLMError, ValueError, OSError) as exc:
        print(str(exc))


def _review_flow(prompter: Prompter, out: Path) -> None:
    corpus_input = _ask_corpus(prompter)
    if corpus_input is None:
        return
    try:
        units = load_corpus(corpus_input)
    except CorpusError as exc:
        print(str(exc))
        return
    default_path = str(Path(out) / "curriculum.json")
    while True:
        curriculum_input = prompter.text("课程 JSON 路径：", default=default_path)
        if not curriculum_input:
            return
        if Path(curriculum_input).exists():
            break
        print(f"课程文件不存在: {curriculum_input}")
        default_path = ""
    try:
        curriculum = _load_existing_curriculum(
            Path(curriculum_input),
            units,
            {"lessons_max": LESSONS_MAX, "exercises_per_lesson": EXERCISES_PER_LESSON},
        )
    except (CurriculumError, ValueError, OSError) as exc:
        print(f"课程加载失败: {exc}")
        return
    key, base, model_name = resolve_config()
    updated = review_curriculum(
        prompter,
        curriculum,
        units,
        _chat_fn(key, base, model_name),
        lessons_max=LESSONS_MAX,
        exercises_per_lesson=EXERCISES_PER_LESSON,
    )
    if updated is None:
        print("已放弃，未保存")
        return
    Path(curriculum_input).write_text(
        json.dumps(updated, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print("已保存")


def run_wizard(
    prompter: Prompter,
    *,
    out: Path = OUT_DIR,
    host: str = SERVE_HOST,
) -> None:
    """顶层交互流：模式选择 → 打开学习区 / build / serve / review / 退出。"""
    print(BANNER)
    while True:
        zones = config.list_zones()
        if zones:
            choices = [f"{MODE_OPEN_ZONE}（{len(zones)}）", MODE_BUILD, MODE_SERVE, MODE_REVIEW, MODE_EXIT]
        else:
            choices = [MODE_BUILD, MODE_SERVE, MODE_REVIEW, MODE_EXIT]
        mode = prompter.select("请选择模式：", choices)
        if mode.startswith(MODE_OPEN_ZONE):
            _open_zone_flow(prompter, out=out, host=host)
        elif mode == MODE_BUILD:
            _build_flow(prompter, out=out, host=host)
        elif mode == MODE_SERVE:
            _serve_flow(prompter, out=out, host=host)
        elif mode == MODE_REVIEW:
            _review_flow(prompter, out=out)
        else:
            print("再见！")
            return
