# ja2zh-srt

日语音频 → 日语 SRT → 中文 SRT。转写通过 `audio-transcribe` Python SDK，翻译通过
兼容 OpenAI 的 LLM API。转写 SDK 负责模型解析和缓存，LLM 服务需自行提供。

```sh
ja2zh-srt input.mp3
ja2zh-srt input.ja.srt
ja2zh-srt input.ja.srt --glossary terms.txt
ja2zh-srt /path/to/directory
ja2zh-srt input.mp3 --llm-url http://127.0.0.1:4000/v1 --llm-model sakura
ja2zh-srt check
```

已有字幕默认跳过，`-f` 覆盖。递归扫描目录时先转写再翻译。扩展名和语言后缀
忽略大小写，例如 `demo.MP3` 会复用 `demo.JA.SRT`，新建中文文件名为
`demo.zh.srt`。同一目录有多个同名同语言文件（仅后缀大小写不同）时跳过该组并报错。
单项失败后继续其他文件，最后返回非零退出码。强制转写失败时不翻译对应的旧日文字幕。

转写默认 CUDA／float16，
缺少 CUDA 就报错，只有 `--device cpu` 明确允许 CPU／int8。Whisper 默认 `large-v3`，
可通过 `audio-transcribe models` 管理缓存和别名。首次使用未缓存的模型名时，SDK 可能联网下载模型。

LLM 配置：`JA2ZH_SRT_LLM_URL`（默认 `http://127.0.0.1:4000/v1`）、
`JA2ZH_SRT_API_KEY`、`JA2ZH_SRT_LLM_MODEL`（默认 `sakura`）。也可以传
`--llm-url`、`--api-key`、`--llm-model`，密钥建议用环境变量。
请求超时为一小时，允许本地服务排队和冷启动；不自动重试整个请求。
若服务返回 `x-local-llm-warning`，CLI 显示可忽略的 RuntimeWarning，继续翻译。

默认不附加术语。可用 `--glossary terms.txt` 传入 UTF-8 纯文本，每行一个词条，
例如 `しお->汐 #人名`，内容会发给所配置的 LLM。Python 的 `SakuraConfig.from_env()`
与 CLI 使用相同的 `JA2ZH_SRT_*` 变量和默认值，原 `SAKURA_*` 变量已停用。

翻译保留原编号、顺序、数量和时间轴。编号不匹配、译文为空或模型未正常结束
（`finish_reason` 不为 `stop`）时拆小批次重试，单条仍不合法就报错。
字幕缺少编号、正文或没有任何条目时也会报错。每个文件完整写入后才原子替换目标。
日语转写使用 VAD、beam size 5，关闭 previous-text 条件。
仅翻译 SRT 时不会加载 Whisper 或检查本地 CUDA。

```sh
uv sync
uv run ja2zh-srt --help
nix run .#cuda -- input.mp3
nix flake check
nix build .#cuda
```

uv 从 `audio-transcribe` 主分支解析 SDK，`uv.lock` 固定具体提交。独立 Nix 构建的
`flake.lock` 固定同一提交。上层 flake 可设置
`ja2zh-srt.inputs.audio-transcribe.follows = "audio-transcribe";`，
让 SDK 源码、测试和 CUDA 库配置共用上层输入。Python 的其他依赖仍由本仓库的
`uv.lock` 决定。更新 SDK 时运行 `uv lock --upgrade-package audio-transcribe` 和
`nix flake update audio-transcribe`，核对提交一致后运行 `nix flake check`。

Nix 提供普通 CPU 包及 x86_64 Linux CUDA 包。系统 CUDA/WSL 运行库由 Nix 包装器提供。
本项目不再需要 CUDA llama-server、Pixi 或外部 ffmpeg。

## Locked Nix builds

Nix builds resolve the project's `uv.lock` with uv2nix. The SDK source comes from
the `audio-transcribe` flake input. Nixpkgs supplies the interpreter
and system libraries. The `build` dependency group
locks `uv_build` in `uv.lock`. Nix builds use `--force-pep517` and explicitly
provide that locked backend instead of uv's bundled version. Other build
backends come from the `pyproject-build-systems` flake input.

All three build inputs (`pyproject-nix`, `uv2nix`, `pyproject-build-systems`) may
follow a consuming flake's shared inputs. The standalone flake pins them itself.
`lib.mkPythonSet { pkgs; python; }` exposes the locked Python package scope for
SDK consumers; `lib.mkPackage { pkgs; python; cudaSupport; }` ships the CLI with
its isolated environment. The CLI's `python-env` passthru exposes that environment
for installation and runtime checks. Development shells supply Python and uv;
use `uv sync` / `uv run` for development, and `nix build` for deployment.

## Development checks

Development uses Python 3.14 (see `.python-version`) and a uv-managed `.venv`.
Ruff, ty, pre-commit and the build backend are pinned in `uv.lock`. The default
`dev` and `build` groups are installed by both `uv sync` and `uv run`:

```sh
uv sync --locked
uv run --locked pre-commit install
uv run --locked pre-commit run --all-files
uv run --locked python -m unittest discover -s tests -v
```

`pre-commit install` is needed once per clone; subsequent commits run the hooks
automatically. All hooks use the project's locked tools through uv, including
ty. `--all-extras` selects optional runtime features, not dependency groups;
these projects do not need it for development checks.

`.envrc` and direnv are optional conveniences. If Python 3.14 and uv are already
available, the commands above work directly. On NixOS, enter `nix develop`
manually when the interpreter or native libraries for audio wheels are needed.
On Linux the shell includes the C++ runtime and zlib for the audio wheels.
It does not create or sync `.venv`.
If Nix garbage collection removes the interpreter behind an old `.venv`, rerun
`uv sync --locked` with the current Python available.

To build with the exact backend installed from the lockfile, use:

```sh
uv build --python .venv/bin/python --no-build-isolation --force-pep517
```

The backend in the `build` group is not automatically the backend used by an
isolated build or uv's bundled fast path. Nix builds independently provide the
locked backend and force PEP 517. Development tools are excluded from production
Nix environments.
