"""nnjwb 命令行入口。"""

from __future__ import annotations

import json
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
) -> None:
    """serve 核心流程：确定课程 → 渲染 → 启动服务器（测试可 patch serve_forever）。"""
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
