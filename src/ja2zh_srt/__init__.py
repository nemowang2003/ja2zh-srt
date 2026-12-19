from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import click
import httpx
from audio_transcribe import Transcriber, compute_type_for
from openai import OpenAIError

from .subtitles import SubtitleSegment, write_srt
from .translate import (
    DEFAULT_API_KEY,
    DEFAULT_MODEL,
    DEFAULT_URL,
    SakuraConfig,
    default_translated_path,
    translate_file,
)

PIPELINE_ERRORS = (OpenAIError, OSError, ValueError, RuntimeError, ImportError, httpx.HTTPError)
MP3_SUFFIX = ".mp3"
JA_SRT_SUFFIX = ".ja.srt"
ZH_SRT_SUFFIX = ".zh.srt"


@dataclass(frozen=True)
class PipelineOptions:
    force: bool
    whisper_model: str
    device: str
    compute_type: str | None
    beam_size: int
    vad: bool
    batch_size: int
    temperature: float
    top_p: float
    llm_url: str
    api_key: str
    llm_model: str
    glossary: str = ""


class Ja2ZhSrtGroup(click.Group):
    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if args and args[0] not in self.commands and not args[0].startswith("-"):
            args = ["run", *args]
        return super().parse_args(ctx, args)


@click.group(
    cls=Ja2ZhSrtGroup,
    no_args_is_help=True,
    help=(
        "Generate .ja.srt and .zh.srt subtitles from Japanese MP3 files.\n\n"
        "Use `ja2zh-srt <filename-or-directory> [-f]` to run the pipeline."
    ),
)
def main() -> None:
    pass


@main.command()
@click.option("--device", type=click.Choice(["cuda", "cpu"]), default="cuda")
@click.option("--llm-url", envvar="JA2ZH_SRT_LLM_URL", default=DEFAULT_URL, show_default=True)
@click.option("--api-key", envvar="JA2ZH_SRT_API_KEY", default=DEFAULT_API_KEY)
def check(device: str, llm_url: str, api_key: str) -> None:
    """Check transcription acceleration and the configured LLM endpoint."""

    try:
        print(f"transcription: device={device} compute={compute_type_for(device)}")
        response = httpx.get(
            llm_url.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        response.raise_for_status()
    except PIPELINE_ERRORS as error:
        raise click.ClickException(str(error)) from error
    try:
        models = response.json()["data"]
        if not isinstance(models, list) or not all(isinstance(m["id"], str) for m in models):
            raise ValueError("expected a list of models with string IDs")
    except (ValueError, KeyError, TypeError) as error:
        raise click.ClickException(f"invalid /models response: {error}") from error
    print(f"LLM endpoint: {llm_url}; models={[m['id'] for m in models]}")


@main.command("run", hidden=True)
@click.argument("target", type=click.Path(exists=True, path_type=Path))
@click.option("-f", "--force", is_flag=True, help="Overwrite existing .ja.srt/.zh.srt files.")
@click.option("--whisper-model", default="large-v3", show_default=True)
@click.option("--device", type=click.Choice(["cuda", "cpu"]), default="cuda", show_default=True)
@click.option("--compute-type", default=None)
@click.option("--beam-size", default=5, show_default=True, type=click.IntRange(1))
@click.option("--vad/--no-vad", default=True, show_default=True)
@click.option("--batch-size", default=8, show_default=True, type=click.IntRange(1))
@click.option("--temperature", default=0.3, show_default=True, type=click.FloatRange(0.0))
@click.option("--top-p", default=0.8, show_default=True, type=click.FloatRange(0.0, 1.0))
@click.option("--llm-url", envvar="JA2ZH_SRT_LLM_URL", default=DEFAULT_URL, show_default=True)
@click.option(
    "--api-key",
    envvar="JA2ZH_SRT_API_KEY",
    default=DEFAULT_API_KEY,
    help="LLM API key; prefer JA2ZH_SRT_API_KEY environment variable.",
)
@click.option("--llm-model", envvar="JA2ZH_SRT_LLM_MODEL", default=DEFAULT_MODEL, show_default=True)
@click.option(
    "--glossary",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="UTF-8 glossary, one source->translation #note per line.",
)
def run(target: Path, glossary: Path | None, **kwargs) -> None:
    """Run the subtitle pipeline using the audio-transcribe SDK and an LLM API."""
    try:
        terms = glossary.read_text(encoding="utf-8-sig").strip() if glossary else ""
        process_target(target, PipelineOptions(glossary=terms, **kwargs))
    except PIPELINE_ERRORS as exc:
        raise click.ClickException(str(exc)) from exc


def _file_key(path: Path) -> tuple[Path, str] | None:
    """Group related files by Japanese subtitle path, preserving the basename's case."""
    for suffix in (MP3_SUFFIX, JA_SRT_SUFFIX, ZH_SRT_SUFFIX):
        if path.name.lower().endswith(suffix):
            return path.with_name(path.name[: -len(suffix)] + JA_SRT_SUFFIX), suffix
    return None


def process_target(target: Path, options: PipelineOptions) -> None:
    directory = target.is_dir()
    selected = None if directory else _file_key(target)
    if not directory and (not target.is_file() or not selected or selected[1] == ZH_SRT_SUFFIX):
        raise click.ClickException(f"expected an .mp3 file, .ja.srt file, or directory: {target}")

    paths = target.rglob("*") if directory else target.parent.iterdir()
    groups: dict[Path, dict[str, Path]] = {}
    conflicts: set[Path] = set()
    for path in paths:
        entry = _file_key(path)
        if not entry:
            continue
        key, suffix = entry
        if selected and (key != selected[0] or (suffix == MP3_SUFFIX and path != target)):
            continue
        if not path.is_file():
            continue
        group = groups.setdefault(key, {})
        if suffix in group:
            click.echo(f"conflicting files: {group[suffix]} and {path}", err=True)
            conflicts.add(key)
        group[suffix] = path

    transcriptions: dict[Path, Path] = {}
    translations: dict[Path, Path] = {}
    for key in sorted(groups.keys() - conflicts):
        group = groups[key]
        if MP3_SUFFIX not in group and JA_SRT_SUFFIX not in group:
            continue
        ja = group.get(JA_SRT_SUFFIX, key)
        zh = group.get(ZH_SRT_SUFFIX, default_translated_path(ja))
        if MP3_SUFFIX in group:
            if options.force or JA_SRT_SUFFIX not in group:
                transcriptions[group[MP3_SUFFIX]] = ja
            else:
                print(f"skip existing {ja}")
        if options.force or ZH_SRT_SUFFIX not in group:
            translations[ja] = zh
        else:
            print(f"skip existing {zh}")

    failed = len(conflicts)
    if transcriptions:
        failed_sources = run_transcriptions(transcriptions, options)
        failed += len(failed_sources)
        for source in failed_sources:
            # A failed forced transcription may have left an older SRT in place.
            translations.pop(source, None)
    if translations:
        failed += run_translations(translations, options)
    if failed:
        raise click.ClickException(f"{failed} file(s) failed")
    if not transcriptions and not translations:
        print("no files to process")


def run_transcriptions(jobs: dict[Path, Path], options: PipelineOptions) -> set[Path]:
    print(f"transcribing {len(jobs)} file(s)")
    failed = set()
    try:
        with Transcriber(
            model=options.whisper_model,
            device=options.device,
            compute_type=options.compute_type,
        ) as transcriber:
            for audio, output in jobs.items():
                try:
                    result = transcriber.transcribe(
                        audio,
                        language="ja",
                        beam_size=options.beam_size,
                        vad_filter=options.vad,
                        condition_on_previous_text=False,
                    )
                    segments = [
                        SubtitleSegment(index=i, start=s.start, end=s.end, text=s.text)
                        for i, s in enumerate(result.segments, 1)
                    ]
                    write_srt(segments, output)
                    print(f"wrote {output}")
                except PIPELINE_ERRORS as exc:
                    click.echo(f"{audio}: {exc}", err=True)
                    failed.add(output)
    except PIPELINE_ERRORS as exc:
        click.echo(f"transcription failed: {exc}", err=True)
        return set(jobs.values())
    return failed


def run_translations(jobs: dict[Path, Path], options: PipelineOptions) -> int:
    print(f"translating {len(jobs)} file(s)")
    config = SakuraConfig(
        base_url=options.llm_url,
        api_key=options.api_key,
        model=options.llm_model,
        temperature=options.temperature,
        top_p=options.top_p,
        glossary=options.glossary,
    )
    failed = 0
    for source, output in jobs.items():
        try:
            translate_file(source, output, config=config, batch_size=options.batch_size)
            print(f"wrote {output}")
        except PIPELINE_ERRORS as exc:
            click.echo(f"{source}: {exc}", err=True)
            failed += 1
    return failed
