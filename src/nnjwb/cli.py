"""nnjwb 命令行入口。"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import typer

from . import __version__
from .corpus import CorpusError, load_corpus
from .curriculum import (
    CurriculumError,
    build_excerpts,
    generate_curriculum,
    resolve_lesson_refs,
    validate_curriculum,
)
from .llm import LLMError, chat, resolve_config
from .prompts import build_messages
from .review import review_curriculum
from .server import ServerContext, create_server
from .template import render

app = typer.Typer(
    add_completion=False,
    no_args_is_help=False,
    invoke_without_command=True,
    help="nnjwb — corpus → 交互式教学 HTML",
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"nnjwb {__version__}")
        raise typer.Exit()


@app.callback()
def _entrypoint(
    ctx: typer.Context,
    version: bool = typer.Option(
        None,
        "--version",
        is_eager=True,
        callback=_version_callback,
        help="显示版本并退出",
    ),
) -> None:
    """nnjwb 命令行入口（无全局参数）。"""
    if ctx.invoked_subcommand is None:
        run_wizard()


def run_wizard(prompter=None) -> None:
    """裸运行 nnjwb 时的交互向导入口（懒加载 wizard，避免模块级循环导入）。"""
    from .wizard import make_prompter, run_wizard as _run_wizard

    _run_wizard(prompter if prompter is not None else make_prompter())


def _clamp_exercises(n: int) -> int:
    """把 --exercises-per-lesson 收敛到 [3,6]，越界时打印提示。"""
    if 3 <= n <= 6:
        return n
    clamped = max(3, min(6, n))
    typer.echo(f"已按范围 [3,6] 调整练习数: {n} → {clamped}", err=True)
    return clamped


def main() -> None:
    app()


@app.command()
def build(
    corpus: Path = typer.Argument(..., help="语料文件或目录（corpus.jsonl / corpus.json / corpus.md）"),
    out: Path = typer.Option("out", "--out", "-o", help="输出目录"),
    title: str | None = typer.Option(None, "--title", help="课程标题"),
    model: str | None = typer.Option(None, "--model", help="模型名"),
    base_url: str | None = typer.Option(None, "--base-url", help="OpenAI 兼容接口 base URL"),
    api_key: str | None = typer.Option(None, "--api-key", help="API key"),
    max_context_tokens: int = typer.Option(50000, "--max-context-tokens", help="语料摘要 token 预算"),
    exercises_per_lesson: int = typer.Option(4, "--exercises-per-lesson", help="每课练习数倾向"),
    lessons_max: int = typer.Option(30, "--lessons-max", help="课程数上限"),
    from_curriculum: Path | None = typer.Option(None, "--from-curriculum", help="直接用已有 curriculum JSON，跳过 LLM"),
    prompt_file: Path | None = typer.Option(None, "--prompt-file", help="用文件内容替换 system prompt"),
    dump_prompt: bool = typer.Option(False, "--dump-prompt", is_flag=True, help="只打印组装好的 prompt，不调用 LLM"),
    quiet: bool = typer.Option(False, "--quiet", is_flag=True, help="不打印摘要"),
) -> None:
    """从语料生成交互式教学 HTML。"""
    exercises_per_lesson = _clamp_exercises(exercises_per_lesson)
    try:
        units = load_corpus(corpus)
        opts = {
            "title": title,
            "lessons_max": lessons_max,
            "exercises_per_lesson": exercises_per_lesson,
            "max_context_tokens": max_context_tokens,
            "prompt_file": prompt_file,
        }
        if dump_prompt:
            excerpts, stats = build_excerpts(units, max_tokens=max_context_tokens)
            final_title = title or stats["site"] or "技术课程"
            messages = build_messages(stats, excerpts, final_title, opts)
            typer.echo(json.dumps(messages, ensure_ascii=False, indent=2))
            return
        key, base, model_name = resolve_config(
            api_key=api_key, base_url=base_url, model=model
        )
        generate_and_render(
            units,
            opts,
            lambda msgs: chat(msgs, api_key=key, base_url=base, model=model_name),
            from_curriculum,
            out,
            quiet=quiet,
        )
        _register_zone(out, title, str(corpus))
        if not quiet:
            typer.echo(f"已生成: {out}/index.html")
    except (CorpusError, LLMError, CurriculumError, ValueError, OSError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1)


def _load_existing_curriculum(path: Path, units, opts: dict) -> dict:
    """读取并校验已有 curriculum 文件；为缺 references 的课程解析语料引用。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    curriculum, errors = validate_curriculum(
        data,
        lessons_max=opts.get("lessons_max", 30),
        exercises_per_lesson=opts.get("exercises_per_lesson", 4),
    )
    if errors:
        raise CurriculumError(errors)
    for lesson in curriculum["lessons"]:
        if "references" not in lesson:
            resolve_lesson_refs(lesson, units)
    return curriculum


def _register_zone(out: Path, title: str | None, corpus: str) -> None:
    """serve / build 成功后把学习区写入本机注册表（失败只提示，不阻断主流程）。

    名称取标题；标题为空时回退到输出目录名。
    """
    from . import config

    label = (title or "").strip() or out.name
    try:
        config.add_zone(name=label, title=label, out_dir=str(out), corpus=corpus)
    except OSError as exc:
        typer.echo(f"学习区注册失败: {exc}", err=True)


def generate_and_render(
    units,
    opts: dict,
    chat_fn,
    from_curriculum: Path | None,
    out: Path,
    quiet: bool = False,
) -> tuple[dict, int]:
    """build / serve / 向导共享的生成+渲染路径。

    --from-curriculum 或 LLM 生成课程 → 渲染 HTML → 打印摘要（quiet 时跳过）。
    返回 (curriculum, 丢弃的 corpus_refs 数)。
    """
    if from_curriculum is not None:
        curriculum = _load_existing_curriculum(from_curriculum, units, opts)
        dropped_total = 0
    else:
        curriculum, dropped_total = generate_curriculum(units, opts, chat_fn)
    render(curriculum, out)
    if not quiet:
        n_exercises = sum(
            1
            for lesson in curriculum["lessons"]
            for step in lesson["steps"]
            if step.get("kind") == "exercise"
        )
        typer.echo(f"语料单元: {len(units)}")
        typer.echo(f"课程数: {len(curriculum['lessons'])}")
        typer.echo(f"练习数: {n_exercises}")
        typer.echo(f"丢弃的 corpus_refs: {dropped_total}")
    return curriculum, dropped_total


def _resolve_curriculum(
    units,
    opts: dict,
    key: str | None,
    base: str,
    model: str,
    from_curriculum: Path | None,
    rebuild: bool,
    out: Path,
) -> dict:
    """serve 的课程来源：--from-curriculum > 已有 curriculum.json（非 --rebuild）> LLM 生成。"""
    if from_curriculum is not None:
        return _load_existing_curriculum(from_curriculum, units, opts)
    existing = Path(out) / "curriculum.json"
    if not rebuild and existing.exists():
        return _load_existing_curriculum(existing, units, opts)
    curriculum, _dropped = generate_curriculum(
        units,
        opts,
        lambda msgs: chat(msgs, api_key=key, base_url=base, model=model),
    )
    return curriculum


def _serve_chat(key: str | None, base: str, model: str):
    """serve 用的 LLM 调用器：答疑要纯文本，出题/批改靠 prompt 约束 JSON 输出。

    与 build 的生成回路不同，这里关闭 response_format 的 json_object 强制模式，
    否则答疑接口会被迫返回 JSON 包装的回答。
    """

    def chat_fn(messages: list[dict]) -> str:
        return chat(messages, api_key=key, base_url=base, model=model, json_mode=False)

    return chat_fn


def run_serve(
    units,
    opts: dict,
    key: str | None,
    base: str,
    model: str,
    from_curriculum: Path | None,
    rebuild: bool,
    out: Path,
    host: str,
    port: int,
    corpus: str | None = None,
) -> None:
    """serve 核心流程：确定课程 → 渲染 → 启动服务器（测试可 patch serve_forever）。

    ``corpus`` 非空时在服务器启动后自动注册学习区（名称取标题或输出目录名）。
    """
    curriculum = _resolve_curriculum(units, opts, key, base, model, from_curriculum, rebuild, out)
    render(curriculum, out)
    ctx = ServerContext(
        curriculum=curriculum,
        units=units,
        chat_fn=_serve_chat(key, base, model),
    )
    server = create_server(host, port, out, ctx)
    typer.echo(f"已启动教学环境: http://{host}:{port}/")
    typer.echo("AI 助教已就绪：答疑 / 实时出题 / 开放题批改（Ctrl+C 退出）")
    if corpus:
        _register_zone(out, opts.get("title"), corpus)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


@app.command()
def serve(
    corpus: Path = typer.Argument(..., help="语料文件或目录（corpus.jsonl / corpus.json / corpus.md）"),
    out: Path = typer.Option("out-serve", "--out", "-o", help="输出目录"),
    port: int = typer.Option(8765, "--port", help="监听端口"),
    host: str = typer.Option("127.0.0.1", "--host", help="监听地址"),
    title: str | None = typer.Option(None, "--title", help="课程标题"),
    model: str | None = typer.Option(None, "--model", help="模型名"),
    base_url: str | None = typer.Option(None, "--base-url", help="OpenAI 兼容接口 base URL"),
    api_key: str | None = typer.Option(None, "--api-key", help="API key"),
    max_context_tokens: int = typer.Option(50000, "--max-context-tokens", help="语料摘要 token 预算"),
    exercises_per_lesson: int = typer.Option(4, "--exercises-per-lesson", help="每课练习数倾向"),
    lessons_max: int = typer.Option(30, "--lessons-max", help="课程数上限"),
    from_curriculum: Path | None = typer.Option(None, "--from-curriculum", help="直接用已有 curriculum JSON，跳过 LLM"),
    rebuild: bool = typer.Option(False, "--rebuild", is_flag=True, help="忽略已有 curriculum.json，重新生成"),
    prompt_file: Path | None = typer.Option(None, "--prompt-file", help="用文件内容替换 system prompt"),
) -> None:
    """启动本地教学环境（答疑 / 实时出题 / 开放题批改）。"""
    exercises_per_lesson = _clamp_exercises(exercises_per_lesson)
    try:
        units = load_corpus(corpus)
        opts = {
            "title": title,
            "lessons_max": lessons_max,
            "exercises_per_lesson": exercises_per_lesson,
            "max_context_tokens": max_context_tokens,
            "prompt_file": prompt_file,
        }
        key, base, model_name = resolve_config(
            api_key=api_key, base_url=base_url, model=model
        )
        run_serve(
            units,
            opts,
            key,
            base,
            model_name,
            from_curriculum,
            rebuild,
            out,
            host,
            port,
            corpus=str(corpus),
        )
    except (CorpusError, LLMError, CurriculumError, ValueError, OSError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1)


@app.command()
def review(
    corpus: Path = typer.Argument(..., help="语料文件或目录（用于解析课程引用）"),
    curriculum: Path = typer.Option("out/curriculum.json", "--curriculum", "-c", help="课程 JSON 路径"),
    model: str | None = typer.Option(None, "--model", help="模型名（重新生成本课用）"),
    base_url: str | None = typer.Option(None, "--base-url", help="OpenAI 兼容接口 base URL"),
    api_key: str | None = typer.Option(None, "--api-key", help="API key"),
) -> None:
    """交互式审阅课程大纲（浏览 / 修改 / 重新生成，保存回 curriculum 文件）。"""
    try:
        units = load_corpus(corpus)
        current = _load_existing_curriculum(
            curriculum,
            units,
            {"lessons_max": 30, "exercises_per_lesson": 4},
        )
        key, base, model_name = resolve_config(
            api_key=api_key, base_url=base_url, model=model
        )
        from .wizard import make_prompter

        updated = review_curriculum(
            make_prompter(),
            current,
            units,
            lambda msgs: chat(msgs, api_key=key, base_url=base, model=model_name),
            lessons_max=30,
            exercises_per_lesson=4,
        )
        if updated is None:
            typer.echo("已放弃，未保存")
            return
        curriculum.write_text(
            json.dumps(updated, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        typer.echo("已保存")
    except (CorpusError, CurriculumError, ValueError, OSError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1)


# ---------------------------------------------------------------- 开发者模式

DEV_MENU_VIEW = "查看当前配置（API Key 打码显示）"
DEV_MENU_CLEAR_KEY = "清空 API Key（一键）"
DEV_MENU_ZONES = "学习区管理（列出 / 删除注册）"
DEV_MENU_CLEAN_OUT = "清理输出目录（确认后删除，绝不删除源码/测试）"
DEV_MENU_CLEAR_DATA = "清空学习数据（错误本/考试会话；仅删除已存在的路径）"
DEV_MENU_CONFIG_PATH = "打印配置文件位置"
DEV_MENU_EXIT = "返回"


def _mask_key(key: str) -> str:
    """API Key 打码显示：只露出首尾 4 位；空值显示未设置。"""
    if not key:
        return "（未设置）"
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:4]}…{key[-4:]}"


def _dev_view_config() -> None:
    """打印当前配置（API Key 打码）。"""
    from . import config

    typer.echo(f"API Key: {_mask_key(config.get_api_key())}")
    typer.echo(f"配置文件: {config.config_path()}")
    typer.echo(f"学习区: {len(config.list_zones())} 个")


def _dev_manage_zones(prompter) -> None:
    """学习区管理：列出注册，选择后确认删除（不删任何文件）。"""
    from . import config

    zones = config.list_zones()
    if not zones:
        typer.echo("暂无学习区")
        return
    labels = [f"{i + 1}. {z.get('title') or z.get('name')}（{z['out_dir']}）" for i, z in enumerate(zones)]
    labels.append("返回")
    choice = prompter.select("学习区管理：", labels, default="返回")
    if not choice or choice == "返回" or choice not in labels:
        return
    zone = zones[labels.index(choice)]
    if prompter.confirm(
        f"删除注册「{zone.get('title') or zone.get('name')}」（{zone['out_dir']}）？（仅删除注册，不删除任何文件）",
        default=False,
    ):
        config.remove_zone(zone["out_dir"])
        typer.echo("已删除注册")
    else:
        typer.echo("已取消")


def _dir_size(path: Path) -> int:
    """递归统计目录总字节数（跳过无法访问的文件）。"""
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                continue
    return total


def _fmt_size(n: int) -> str:
    """把字节数格式化为人类可读大小。"""
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / 1024 / 1024:.1f} MB"


def _dev_clean_output_dirs(prompter) -> None:
    """清理当前目录下以 out 开头的输出目录（确认后删除）。"""
    import shutil

    root = Path.cwd()
    candidates = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("out"))
    if not candidates:
        typer.echo("未找到以 out 开头的输出目录")
        return
    typer.echo("发现以下输出目录：")
    for i, d in enumerate(candidates, 1):
        typer.echo(f"  {i}. {d.name}（{_fmt_size(_dir_size(d))}）")
    raw = prompter.text("输入要删除的序号（逗号分隔），回车跳过：")
    picked: list[int] = []
    for part in re.split(r"[,，\s]+", raw.strip()):
        if part.isdigit():
            n = int(part)
            if 1 <= n <= len(candidates):
                picked.append(n)
    if not picked:
        return
    targets = [candidates[i - 1] for i in sorted(set(picked))]
    for t in targets:
        typer.echo(f"  将删除: {t.name}")
    if not prompter.confirm(f"确定删除以上 {len(targets)} 个目录？", default=False):
        typer.echo("已取消")
        return
    for t in targets:
        try:
            shutil.rmtree(t)
        except OSError as exc:
            typer.echo(f"删除失败: {t.name}（{exc}）", err=True)
    typer.echo("已删除")


def _dev_clear_learning_data(prompter) -> None:
    """清空学习数据（error-book.json / sessions/，仅删除已存在的路径）。"""
    import shutil

    from . import config

    targets: list[Path] = []
    for zone in config.list_zones():
        out = Path(zone["out_dir"])
        for name in ("error-book.json", "sessions"):
            p = out / name
            if p.exists():
                targets.append(p)
    cfg_dir = Path(config.config_dir())
    for name in ("error-book.json", "sessions"):
        p = cfg_dir / name
        if p.exists():
            targets.append(p)
    if not targets:
        typer.echo("未找到学习数据")
        return
    for p in targets:
        typer.echo(f"  将删除: {p}")
    if not prompter.confirm(f"确定清空以上 {len(targets)} 项学习数据？", default=False):
        typer.echo("已取消")
        return
    for p in targets:
        try:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
        except OSError as exc:
            typer.echo(f"删除失败: {p}（{exc}）", err=True)
    typer.echo("已清空学习数据")


def _dev_menu(prompter) -> None:
    """开发者模式主菜单循环。"""
    from . import config

    choices = [
        DEV_MENU_VIEW,
        DEV_MENU_CLEAR_KEY,
        DEV_MENU_ZONES,
        DEV_MENU_CLEAN_OUT,
        DEV_MENU_CLEAR_DATA,
        DEV_MENU_CONFIG_PATH,
        DEV_MENU_EXIT,
    ]
    while True:
        choice = prompter.select("开发者模式", choices, default=DEV_MENU_EXIT)
        if not choice or choice == DEV_MENU_EXIT:
            return
        if choice == DEV_MENU_VIEW:
            _dev_view_config()
        elif choice == DEV_MENU_CLEAR_KEY:
            if prompter.confirm("确定清空本机 API Key？", default=False):
                config.clear_api_key()
                typer.echo("已清空本机 API Key")
        elif choice == DEV_MENU_ZONES:
            _dev_manage_zones(prompter)
        elif choice == DEV_MENU_CLEAN_OUT:
            _dev_clean_output_dirs(prompter)
        elif choice == DEV_MENU_CLEAR_DATA:
            _dev_clear_learning_data(prompter)
        elif choice == DEV_MENU_CONFIG_PATH:
            typer.echo(str(config.config_path()))


@app.command()
def dev() -> None:
    """开发者模式：查看/清空本机配置、管理学习区、清理输出目录与学习数据。"""
    from .wizard import make_prompter

    _dev_menu(make_prompter())
