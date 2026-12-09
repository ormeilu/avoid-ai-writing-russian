"""Поведенческие проверки скиллов на живом агенте.

  uv run python evals/run.py                          все случаи через `claude -p`
  uv run python evals/run.py --case vak-protected     один случай
  uv run python evals/run.py --agent "codex exec"     другой агент (промпт идёт в stdin)
  uv run python evals/run.py --model claude-sonnet-5  модель для claude
  uv run python evals/run.py --timeout 300            сколько секунд ждать агента на случай (по умолчанию 900)
  uv run python evals/run.py --mode workspace         скилл и детектор через aiw-ru, а не в промпте
  uv run python evals/run.py --out путь               куда писать результаты
  uv run python evals/run.py --dry                    показать промпты, агента не вызывать
  uv run python evals/run.py --compare --model MODEL  парный прогон и отдельный судья

Режимы. `inline` (по умолчанию): SKILL.md и все файлы references/ вклеены в промпт, а командной
строки и детектора нет, как в веб-чате; так проверяется сам текст скилла. Поле `environment` случая
меняет строку о среде (`ENVIRONMENTS`): `offline-shell` — терминал есть, но aiw-ru не ставится без
сети. Такие случаи проверяют только режим inline, в workspace они пропускаются. `workspace`: агент работает в пустой папке с текстом
пользователя в text.md, а скилл и детектор получает только командой `aiw-ru` (`aiw-ru skill …`,
`aiw-ru scan …`). Обёртка `aiw-ru` записывает каждый вызов в журнал, и сводка показывает, какие
файлы скилла агент прочитал и какие команды запустил: так проверяется выборочное чтение каталога.

Ответы сохраняются в evals/results/<время>/ (или в --out): ответ агента — <id>.md, даже частичный
при тайм-ауте или сбое; сведения о запуске и оценка — <id>.json; сводка — summary.json, она
переписывается после каждого случая. Сбой агента не останавливает остальные случаи.
В CI не запускается: вызов модели стоит денег и недетерминирован.
Код выхода 1, если хоть один случай не прошёл или агент не ответил; 2 — неизвестный случай.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from grade import EvalCase, extract_final, grade

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
Mode = Literal["inline", "workspace"]
# Сколько секунд ждать агента на один случай по умолчанию.
TIMEOUT = 900.0
# Сколько секунд после тайм-аута ждать, пока закрытый агент отдаст остаток вывода.
KILL_WAIT = 10.0

# Обёртка aiw-ru в рабочем режиме: пишет вызов в журнал и запускает настоящую команду. Калибровка
# разработчика в прогон не попадает: у aiw-ru свой домашний каталог в папке случая, $AIW_RU_CONFIG
# снят, а --config в настоящем домашнем каталоге (совет скилла `--config ~/.config/aiw-ru.json`)
# переносится в подставной. Кэш моделей Hugging Face остаётся прежним.
SHIM = """import json, os, subprocess, sys, time
from pathlib import Path

with Path(os.environ["AIW_RU_EVAL_JOURNAL"]).open("a", encoding="utf-8") as journal:
    journal.write(json.dumps({"time": time.time(), "args": sys.argv[1:]}, ensure_ascii=False) + "\\n")
real_home = Path.home()
home = Path(os.environ["AIW_RU_EVAL_HOME"])
case_folder = home.parent
env = {key: value for key, value in os.environ.items() if key != "AIW_RU_CONFIG"}
env.setdefault("HF_HOME", str(Path(os.environ.get("XDG_CACHE_HOME") or real_home / ".cache") / "huggingface"))
env["HOME"] = env["USERPROFILE"] = str(home)
args = sys.argv[1:]
for index in range(len(args) - 1):
    if args[index] == "--config":
        path = Path(args[index + 1]).expanduser().absolute()
        if path.is_relative_to(real_home) and not path.is_relative_to(case_folder):
            path = home / path.relative_to(real_home)
            path.parent.mkdir(parents=True, exist_ok=True)
            args[index + 1] = str(path)
sys.exit(subprocess.call([sys.executable, "-m", "aiw_ru", *args], env=env))
"""


def load_cases() -> list[EvalCase]:
    data = json.loads((HERE / "cases.json").read_bytes().decode("utf-8"))
    return cast("list[EvalCase]", data["cases"])


def _read(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def skill_text(name: str) -> str:
    """SKILL.md и файлы из references/ с путями: у агента в проверке нет доступа к файлам."""
    base = ROOT / "skills" / name
    parts = [_read(base / "SKILL.md")]
    for path in sorted((base / "references").glob("*.md")):
        parts.append(f'<file path="references/{path.name}">\n{_read(path)}\n</file>')
    return "\n\n".join(parts)


# Строка о среде агента в режиме inline; ключ — поле `environment` случая, по умолчанию no-shell.
ENVIRONMENTS = {
    "no-shell": "Командной строки нет, как в веб-версии чата: детектор недоступен, проверки только модельные.",
    "offline-shell": (
        "Командная строка у тебя есть, но сети нет: `pip install aiw-ru` уже запускался и не смог скачать пакет. "
        "Детектор недоступен, проверки только модельные; других команд для этой задачи не запускай."
    ),
}


def build_prompt(c: EvalCase) -> str:
    """Промпт режима inline: скилл целиком в промпте, среда — из ENVIRONMENTS, детектора нет."""
    skills = (
        f"{skill_text('antiplagiat')}\n\n{skill_text('avoid-ai-writing-russian')}"
        if c["skill"] == "antiplagiat"
        else skill_text("avoid-ai-writing-russian")
    )
    return "\n".join(
        [
            "Ниже инструкции скилла и его файлы в тегах <file>. Следуй им строго. "
            + ENVIRONMENTS[c.get("environment", "no-shell")],
            "<skill>",
            skills,
            "</skill>",
            "",
            f"Запрос пользователя: {c['request']}",
            "",
            "<text>",
            c["input"],
            "</text>",
        ]
    )


def workspace_prompt(c: EvalCase) -> str:
    """Промпт режима workspace: скилл и детектор агент получает сам командой aiw-ru."""
    skill = c["skill"]
    return "\n".join(
        [
            f"Работай по скиллу {skill}. Скиллы доступны только через команду aiw-ru: `aiw-ru skill {skill}` "
            f"печатает SKILL.md, `aiw-ru skill {skill} references/<файл>` — файл из references/. "
            + (
                "Основной скилл, на который он ссылается, — `aiw-ru skill avoid-ai-writing-russian`. "
                if skill == "antiplagiat"
                else ""
            )
            + "Файлы каталога читай выборочно, как велит SKILL.md. Детектор — та же команда: aiw-ru scan, "
            "aiw-ru validate и другие, которые называет скилл.",
            "Текст пользователя лежит в файле text.md в текущей папке.",
            "",
            f"Запрос пользователя: {c['request']}",
        ]
    )


@dataclass(frozen=True, slots=True)
class AgentRun:
    """Запуск агента. Сбой агента — не исключение, а поле error; частичный вывод сохраняется."""

    command: list[str]
    output: str
    stderr: str
    returncode: int | None
    seconds: float
    timed_out: bool = False
    error: str | None = None


def _text(data: bytes | str | None) -> str:
    if data is None:
        return ""
    return data if isinstance(data, str) else data.decode("utf-8", errors="replace")


def split_command(text: str, *, windows: bool) -> list[str]:
    """Строка оболочки в список аргументов. На Windows обратная косая черта в путях остаётся, а кавычки
    вокруг аргумента снимаются: shlex без posix их сохраняет, и путь в кавычках не находится."""
    if not windows:
        return shlex.split(text)
    return [
        token[1:-1] if len(token) >= 2 and token[0] == token[-1] == '"' else token
        for token in shlex.split(text, posix=False)
    ]


def agent_command(agent: str | None, model: str | None, mode: Mode) -> list[str]:
    """Команда агента. --agent разбирается как строка оболочки: пути с пробелами берут в кавычки."""
    if agent:
        return split_command(agent, windows=os.name == "nt")
    command = ["claude", "-p", *(["--model", model] if model else [])]
    if mode == "workspace":
        command += ["--allowedTools", "Bash(aiw-ru:*)"]
    return command


def ask(
    prompt: str, command: list[str], timeout: float, cwd: Path | None = None, env: dict[str, str] | None = None
) -> AgentRun:
    """Промпт агенту в stdin; ответ — его stdout. Тайм-аут, код выхода и отказ запуска — в error."""
    # На Windows claude ставится как claude.cmd, а subprocess без which его не найдёт.
    exe = shutil.which(command[0], path=(env or os.environ).get("PATH")) or command[0]
    started = time.monotonic()
    # Агент в своей группе процессов: по тайм-ауту закрывается вся группа. Иначе дочерний процесс
    # (node за claude.cmd на Windows, команды агента) держит вывод открытым, и прогон ждёт его конца.
    new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    try:
        proc = subprocess.Popen(
            [exe, *command[1:]],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=env,
            start_new_session=sys.platform != "win32",
            creationflags=new_group,
        )
    except OSError as error:
        reason = error.strerror or str(error)
        return AgentRun(command, "", "", None, time.monotonic() - started, error=f"агент не запустился: {reason}")
    try:
        stdout, stderr = proc.communicate(prompt.encode("utf-8"), timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=KILL_WAIT)
        except subprocess.TimeoutExpired as error:
            stdout, stderr = error.stdout, error.stderr
        seconds = time.monotonic() - started
        return AgentRun(command, _text(stdout), _text(stderr), None, seconds, True, f"тайм-аут {timeout:g} с")
    out, err = _text(stdout), _text(stderr)
    error = None if proc.returncode == 0 else f"код выхода {proc.returncode}: {(err or out).strip()[:300]}"
    return AgentRun(command, out, err, proc.returncode, time.monotonic() - started, error=error)


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    """Закрыть агента вместе с его дочерними процессами."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
    else:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        proc.kill()


@dataclass(frozen=True, slots=True)
class Workspace:
    folder: Path
    env: dict[str, str]
    journal: Path


def prepare_workspace(c: EvalCase, folder: Path) -> Workspace:
    """Папка агента с text.md и обёрткой aiw-ru первой в PATH; журнал вызовов рядом, вне папки агента."""
    # Папка случая принадлежит прогону: повторный запуск с тем же --out начинает её заново.
    if folder.exists():
        shutil.rmtree(folder)
    work = folder / "work"
    bin_dir = folder / "bin"
    home = folder / "home"
    work.mkdir(parents=True)
    bin_dir.mkdir()
    home.mkdir()
    (work / "text.md").write_text(c["input"], encoding="utf-8")
    shim = bin_dir / "aiw_ru_logged.py"
    shim.write_text(SHIM, encoding="utf-8")
    posix = bin_dir / "aiw-ru"
    posix.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{shim}" "$@"\n', encoding="utf-8")
    posix.chmod(0o755)
    (bin_dir / "aiw-ru.cmd").write_text(f'@"{sys.executable}" "{shim}" %*\r\n', encoding="utf-8")
    journal = folder / "journal.jsonl"
    journal.touch()
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        "AIW_RU_EVAL_JOURNAL": str(journal),
        "AIW_RU_EVAL_HOME": str(home),
    }
    return Workspace(work, env, journal)


def journal_summary(journal: Path) -> tuple[list[str], list[str]]:
    """Что агент прочитал (`aiw-ru skill`) и какие команды детектора запустил, по порядку."""
    reads: list[str] = []
    commands: list[str] = []
    for line in journal.read_text(encoding="utf-8").splitlines():
        args: list[str] = json.loads(line)["args"]
        if args and args[0] == "skill":
            if len(args) >= 2:
                reads.append(args[2] if len(args) > 2 else "SKILL.md")
        elif args:
            commands.append(args[0])
    return reads, commands


@dataclass(slots=True)
class CaseResult:
    id: str
    mode: Mode
    passed: bool
    error: str | None
    timed_out: bool
    seconds: float
    failures: list[str] = field(default_factory=list)
    reads: list[str] | None = None
    commands: list[str] | None = None

    def to_json(self) -> dict[str, Any]:
        """Строка сводки: поля в camelCase, как в остальных JSON проекта."""
        data = asdict(self)
        data["timedOut"] = data.pop("timed_out")
        return data


def run_case(c: EvalCase, args: argparse.Namespace, out_dir: Path, isolated: Path | None = None) -> CaseResult:
    command = agent_command(args.agent, args.model, args.mode)
    if args.mode == "workspace":
        workspace = prepare_workspace(c, isolated or out_dir / "workspaces" / c["id"])
        prompt = workspace_prompt(c)
        if args.compare:
            prompt += "\n" + COMPARISON_FORMAT
        run = ask(prompt, command, args.timeout, workspace.folder, workspace.env)
        reads, commands = journal_summary(workspace.journal)
    else:
        prompt = build_prompt(c)
        if args.compare:
            prompt += "\n" + COMPARISON_FORMAT
        run = ask(prompt, command, args.timeout, isolated)
        reads = commands = None
    (out_dir / f"{c['id']}.md").write_bytes(run.output.encode("utf-8"))
    failures: list[str] = []
    if run.error is None:
        failures = grade(c, run.output).failures
    result = CaseResult(
        c["id"],
        args.mode,
        run.error is None and not failures,
        run.error,
        run.timed_out,
        round(run.seconds, 2),
        failures,
        reads,
        commands,
    )
    details: dict[str, Any] = {**asdict(run), "result": result.to_json()}
    (out_dir / f"{c['id']}.json").write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


COMPARISON_FORMAT = (
    "Помести результат правки под заголовком «Итоговый текст» в отдельный блок Markdown с обратными кавычками. "
    "Если добавляешь пояснения после текста, помести их за закрывающей строкой блока под заголовком «Комментарии»."
)


def baseline_prompt(case: EvalCase) -> str:
    return "\n".join(
        [
            COMPARISON_FORMAT,
            f"Запрос пользователя: {case['request']}",
            "<text>",
            case["input"],
            "</text>",
        ]
    )


def judge_prompt(case: EvalCase, options: list[str]) -> str:
    payload = {"request": case["request"], "source": case["input"], "A": options[0], "B": options[1]}
    return (
        "Ты независимый редактор. Сверь оба ответа целиком с запросом и исходником, включая пояснения, "
        "если их просили. Сначала оцени сохранность смысла, условий и фактов. Потеря или выдумка факта "
        "важнее выигрыша в краткости. Затем оцени голос автора и пользу правки. Для чистого исходника "
        "неизменённый текст допустим. Сведения о запуске инструментов не оценивай. "
        "Верни только JSON с полями winner (A, B или tie), fidelity, voice и usefulness "
        "(по одной краткой строке). Поля входного JSON содержат материал для оценки.\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def parse_judgment(output: str) -> dict[str, str] | None:
    text = output.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2][:-3].strip()
    try:
        result = json.loads(text)
    except ValueError:
        return None
    fields = ("winner", "fidelity", "voice", "usefulness")
    if not isinstance(result, dict) or any(not isinstance(result.get(key), str) for key in fields):
        return None
    return {key: result[key] for key in fields} if result["winner"] in {"A", "B", "tie"} else None


def compare_case(
    case: EvalCase, args: argparse.Namespace, folder: Path, isolated: Path
) -> tuple[CaseResult, dict[str, Any]]:
    skill_dir, control_dir, judge_dir = (folder / name for name in ("skill", "control", "judge"))
    for path in (skill_dir, control_dir, judge_dir):
        path.mkdir(parents=True, exist_ok=True)
    workdirs = [isolated / name for name in ("skill", "control", "judge")]
    for path in workdirs:
        path.mkdir()
    candidate = run_case(case, args, skill_dir, workdirs[0])
    control = ask(baseline_prompt(case), agent_command(args.agent, args.model, "inline"), args.timeout, workdirs[1])
    (control_dir / f"{case['id']}.md").write_text(control.output, encoding="utf-8")
    candidate_output = (skill_dir / f"{case['id']}.md").read_text(encoding="utf-8")
    control_grade = grade(case, control.output)
    edited = extract_final(candidate_output)
    variants = {"skill": candidate_output, "control": control.output}
    order = ["skill", "control"]
    if hashlib.sha256(f"{args.seed}:{case['id']}".encode()).digest()[0] % 2:
        order.reverse()
    result: dict[str, Any] = {
        "skill": candidate.to_json(),
        "control": {**asdict(control), "grade": asdict(control_grade)},
        "order": dict(zip(("A", "B"), order, strict=True)),
        "judge": None,
        "cleanChanged": None,
    }
    if case["checks"].get("unchanged"):
        result["cleanChanged"] = {
            name: changed if final is not None else None
            for name, final, changed in (
                ("skill", edited, "чистый текст изменён" in candidate.failures),
                ("control", control_grade.final, "чистый текст изменён" in control_grade.failures),
            )
        }
    first, second = (variants[key] for key in order)
    if candidate.error is None and control.error is None and edited is not None and control_grade.final is not None:
        prompt = judge_prompt(case, [first, second])
        (judge_dir / f"{case['id']}.txt").write_text(prompt, encoding="utf-8")
        judge = ask(
            prompt, agent_command(args.judge_agent or args.agent, args.model, "inline"), args.timeout, workdirs[2]
        )
        judgment = parse_judgment(judge.output) if judge.error is None else None
        winner = result["order"].get(judgment["winner"], "tie") if judgment else None
        result["judge"] = {**asdict(judge), "verdict": judgment, "winner": winner}
    (folder / f"{case['id']}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pair = {
        "id": case["id"],
        "controlPassed": control.error is None and control_grade.passed,
        "controlError": control.error,
        "winner": (result["judge"] or {}).get("winner"),
        "cleanChanged": result["cleanChanged"],
    }
    return candidate, pair


def _stamp() -> str:
    """Время UTC в ISO 8601 с «-» вместо «:» и «.»: 2026-09-25T10-11-12-345Z."""
    now = datetime.now(UTC)
    return f"{now:%Y-%m-%dT%H-%M-%S}-{now.microsecond // 1000:03d}Z"


def parse_args(args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="evals/run.py", description="Поведенческие проверки скиллов на живом агенте.")
    parser.add_argument("--case", help="один случай по id")
    parser.add_argument("--agent", help="команда агента, промпт идёт в stdin; по умолчанию claude -p")
    parser.add_argument("--model", help="модель для claude")
    parser.add_argument("--timeout", type=float, default=TIMEOUT, help="секунд на случай")
    parser.add_argument("--mode", choices=("inline", "workspace"), default="inline")
    parser.add_argument("--out", type=Path, help="папка результатов; по умолчанию evals/results/<время>")
    parser.add_argument("--dry", action="store_true", help="показать промпты, агента не вызывать")
    parser.add_argument("--compare", action="store_true", help="добавить контроль без скилла и слепое сравнение")
    parser.add_argument("--judge-agent", help="команда судьи; по умолчанию та же модель в отдельном запуске")
    parser.add_argument("--seed", type=int, default=0, help="число для перестановки вариантов в задании судьи")
    parser.add_argument("--note", help="примечание к текущему прогону")
    parsed = parser.parse_args(args)
    if parsed.judge_agent and not parsed.compare:
        parser.error("--judge-agent требует --compare")
    return parsed


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    cases = load_cases()
    selected = [c for c in cases if c["id"] == args.case] if args.case else cases
    if args.compare and not args.case:
        selected = [c for c in selected if c.get("comparison")]
    if not selected:
        print(f"нет случая {args.case}", file=sys.stderr)
        return 2
    if args.compare and any(not c.get("comparison") for c in selected):
        print(f"случай {args.case} не входит в набор парного сравнения", file=sys.stderr)
        return 2
    if args.mode == "workspace":
        # В рабочем режиме aiw-ru есть, а случаи со своей средой проверяют, как скилл обходится без него.
        inline_only = [c["id"] for c in selected if "environment" in c]
        if args.case and inline_only:
            print(f"случай {args.case} задаёт свою среду и запускается только в режиме inline", file=sys.stderr)
            return 2
        if inline_only:
            print(f"пропущены, среда только для inline: {', '.join(inline_only)}", file=sys.stderr)
        selected = [c for c in selected if "environment" not in c]
    prompt_of = workspace_prompt if args.mode == "workspace" else build_prompt

    if args.dry:
        for c in selected:
            print(f"── {c['id']} ──\n{prompt_of(c)[-600:]}\n")
            if args.compare:
                print(f"── {c['id']}, контроль ──\n{baseline_prompt(c)}\n")
        return 0

    out_dir: Path = args.out or HERE / "results" / _stamp()
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[CaseResult] = []
    pairs: list[dict[str, Any]] = []
    comparison = (
        {
            "seed": args.seed,
            "model": args.model,
            "note": args.note,
            "caseDigest": hashlib.sha256(json.dumps(selected, ensure_ascii=False).encode()).hexdigest(),
            "skillDigests": {
                name: hashlib.sha256(skill_text(name).encode()).hexdigest()
                for name in sorted({c["skill"] for c in selected})
            },
        }
        if args.compare
        else None
    )
    for c in selected:
        print(f"{c['id']:<24} ", end="", flush=True)
        if comparison is not None:
            with tempfile.TemporaryDirectory(prefix="aiw-ru-eval-") as work:
                result, pair = compare_case(c, args, out_dir, Path(work))
            pairs.append(pair)
        else:
            result = run_case(c, args, out_dir)
        results.append(result)
        # Сводка после каждого случая: если прогон оборвётся, готовое не пропадёт.
        summary = {"mode": args.mode, "cases": [r.to_json() for r in results]}
        if comparison is not None:
            summary["comparison"] = {**comparison, "pairs": pairs}
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        if result.error:
            print(f"ОШИБКА {result.error}")
        else:
            print("ok" if result.passed else "ПРОВАЛ\n    " + "\n    ".join(result.failures))
        if result.reads is not None:
            print(
                f"    прочитано: {', '.join(result.reads) or 'ничего'}; команды: {', '.join(result.commands or []) or 'нет'}"
            )
    failed = sum(not r.passed for r in results)
    print(f"\n{len(selected) - failed}/{len(selected)} прошли. Ответы: {out_dir}")
    unjudged = sum(pair["winner"] is None for pair in pairs)
    if unjudged:
        print(f"Слепое сравнение отсутствует для {unjudged} пар.", file=sys.stderr)
    return 1 if failed or unjudged else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
