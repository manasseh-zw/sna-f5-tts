from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal


APP_NAME = "shona-f5-tts-benchmark"
VOLUME_NAME = "sna-data"
VOLUME_MOUNT_PATH = "/root/project"
LOCAL_F5_REFERENCE_REPO = "/Users/manasseh/Projects/hit400/sna-f5-tts"
REMOTE_F5_REFERENCE_DIR = "/opt/sna-f5-tts-ref"

F5_TTS_REPO = "https://github.com/SWivid/F5-TTS.git"
F5_TTS_REF = "1.1.10"
REMOTE_F5_UPSTREAM_DIR = "/opt/F5-TTS"

DEFAULT_JOB_FAMILY = "shona_f5_tts"
DEFAULT_DATASET_PATH = f"{REMOTE_F5_REFERENCE_DIR}/data/sna-manasseh-150-raw"
DEFAULT_CHECKPOINT_SUBPATH = "final_model/model_last.pt"
DEFAULT_SAFETENSORS_SUBPATH = "final_model/model.safetensors"
DEFAULT_VOCAB_SUBPATH = "final_model/vocab.txt"
DEFAULT_BENCHMARKS_SUBDIR = "f5_gpu_benchmarks"
DEFAULT_TEXTS = (
    "Mangwanani shamwari yangu, ndafara kukuwona nhasi. Ndaida kukubvunza kuti zvinhu zvirisei kubasa uye mhuri yakasimba here, tinogona kusangana manheru here? tigoronga svondo nemafaro patinenge tapedza kunamata.",
    "Nezuro ndakaenda kumusika mangwanani, ndikawana miriwo, madomasi, nehanyanisi, asi mitengo yacho yakanga yakwira zvishoma. Ndakazobika sadza nenyama kumba, vana vakati chikafu chainaka kwazvo.",
    "Kana uchida kuti chirongwa ichi chifambe zvakanaka, tinofanira kutanga taronga kupimana kwebasa, topatsanura nguva yekudzidza, tobva taziva zvinotarisirwa pakupera kwemwedzi. Kana tikashanda pamwe chete, tinokwanisa kusvika pazvinangwa zvedu.",
    "Mumugwagwa mune motokari dzakawanda nhasi, ndozvaiita kuti ndinonoke kusvika, ndaedza kutsvaga imwe nzira iriclear ndokuzosvika. Dzimwe nguva kufamba muguta kunotoda patience nekuti pa peak hour munenge makazara.",
    "Mamukasei, mhuri yakadini, makazofamba mushe here takazorasana paye. Ini ndakasvika zvakanaka chose. Mugokwazisa baba vaLinda ne rimwe team rese.",
)
DEFAULT_MODEL_CFG = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)

REMOTE_HF_ROOT = Path(VOLUME_MOUNT_PATH) / ".hf"
REMOTE_TORCH_ROOT = Path(VOLUME_MOUNT_PATH) / ".torch"
REFERENCE_REPO_IGNORE = [
    ".git",
    ".github",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".DS_Store",
    "wandb",
    "exp",
    "outputs",
    "F5-TTS",
    "ckpts",
    "*.pt",
    "*.ckpt",
    "*.safetensors",
]


app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .env({"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    .pip_install(
        "torch==2.7.1",
        "torchaudio==2.7.1",
        "numpy>=1.24.0",
        "soundfile>=0.12.0",
        "matplotlib>=3.8.0",
        "transformers>=4.38.0",
        "cached_path>=1.7.1",
        "pydub>=0.25.1",
        "vocos>=0.1.0",
        "safetensors>=0.4.0",
        "omegaconf>=2.3.0",
    )
    .run_commands(
        "python -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchaudio==2.7.1",
        f"git clone {F5_TTS_REPO} {REMOTE_F5_UPSTREAM_DIR}",
        f"cd {REMOTE_F5_UPSTREAM_DIR} && git checkout {F5_TTS_REF}",
        f"python -m pip install -e {REMOTE_F5_UPSTREAM_DIR}",
    )
    .add_local_dir(
        LOCAL_F5_REFERENCE_REPO,
        remote_path=REMOTE_F5_REFERENCE_DIR,
        ignore=REFERENCE_REPO_IGNORE,
    )
)


def _configure_runtime_environment() -> None:
    os.environ["HF_HOME"] = str(REMOTE_HF_ROOT)
    os.environ["HF_DATASETS_CACHE"] = str(REMOTE_HF_ROOT / "datasets")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(REMOTE_HF_ROOT / "hub")
    os.environ["TORCH_HOME"] = str(REMOTE_TORCH_ROOT)
    for path in (
        Path(VOLUME_MOUNT_PATH),
        REMOTE_HF_ROOT,
        REMOTE_HF_ROOT / "datasets",
        REMOTE_HF_ROOT / "hub",
        REMOTE_TORCH_ROOT,
    ):
        path.mkdir(parents=True, exist_ok=True)


def _clean_text(text: Any) -> str:
    return " ".join(str(text).replace("\r", " ").replace("\n", " ").split())


def _prepared_dataset_dir(dataset_root: Path, prepared_dataset_name: str = "default") -> Path:
    safe_name = prepared_dataset_name.strip() or "default"
    return dataset_root / "f5_prepared" / safe_name


def _load_prepared_rows(prep_dir: Path) -> list[dict[str, Any]]:
    metadata_path = prep_dir / "metadata.csv"
    duration_path = prep_dir / "duration.json"
    if not metadata_path.exists() or not duration_path.exists():
        raise FileNotFoundError(f"Prepared dataset incomplete under {prep_dir}")

    with open(metadata_path, "r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="|"))
    durations = json.loads(duration_path.read_text(encoding="utf-8")).get("duration", [])

    prepared_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        full_audio_path = (prep_dir / row["audio_file"]).resolve()
        if not full_audio_path.exists():
            continue
        duration = float(durations[index]) if index < len(durations) else None
        prepared_rows.append(
            {
                "index": index,
                "audio_path": str(full_audio_path),
                "text": _clean_text(row.get("text", "")),
                "duration": duration,
            }
        )
    if not prepared_rows:
        raise RuntimeError(f"No valid prepared rows found in {metadata_path}")
    return prepared_rows


def _pick_reference_sample(prepared_rows: list[dict[str, Any]], reference_index: int) -> dict[str, Any]:
    if 0 <= reference_index < len(prepared_rows):
        return prepared_rows[reference_index]
    preferred = [
        row
        for row in prepared_rows
        if row["text"] and row["duration"] is not None and 3.0 <= row["duration"] <= 12.0
    ]
    return preferred[0] if preferred else prepared_rows[0]


def _latest_run_dir(job_family: str) -> Path:
    family_dir = Path(VOLUME_MOUNT_PATH) / "runs" / job_family
    candidates = [path for path in family_dir.iterdir() if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No run directories found under {family_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _resolve_texts(text: str, text_file: str) -> list[str]:
    if text_file.strip():
        candidate = Path(text_file.strip())
        if not candidate.is_absolute():
            candidate = Path(VOLUME_MOUNT_PATH) / text_file.strip()
        if not candidate.exists():
            raise FileNotFoundError(f"Text file not found: {candidate}")
        lines = [_clean_text(line) for line in candidate.read_text(encoding="utf-8").splitlines()]
        return [line for line in lines if line]
    if text.strip():
        return [_clean_text(text)]
    return list(DEFAULT_TEXTS)


def _export_safetensors(checkpoint_path: Path, export_path: Path) -> Path:
    import torch
    from safetensors.torch import save_file

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    tensor_dict = {
        key: value.detach().cpu().contiguous()
        for key, value in state_dict.items()
    }
    export_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensor_dict, str(export_path))
    return export_path


def _resolve_checkpoint_paths(
    run_dir: Path,
    checkpoint_path: str,
    checkpoint_subpath: str,
    safetensors_subpath: str,
) -> tuple[Path, Path]:
    if checkpoint_path.strip():
        pt_path = Path(checkpoint_path.strip())
        if not pt_path.is_absolute():
            pt_path = run_dir / pt_path
    else:
        pt_path = run_dir / checkpoint_subpath
    if not pt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {pt_path}")

    safetensors_path = run_dir / safetensors_subpath
    if not safetensors_path.exists():
        _export_safetensors(pt_path, safetensors_path)
        volume.commit()
    return pt_path, safetensors_path


def _build_run_dir(run_dir: Path, benchmarks_subdir: str, label: str, nfe_steps: int, cfg_strength: float, speed: float) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = "".join(ch if ch.isalnum() else "-" for ch in label.strip().lower()).strip("-")
    parts = [timestamp]
    if safe_label:
        parts.append(safe_label)
    parts.append(f"nfe{nfe_steps}")
    parts.append(f"cfg{str(cfg_strength).replace('.', 'p')}")
    parts.append(f"speed{str(speed).replace('.', 'p')}")
    return run_dir / benchmarks_subdir / "_".join(parts)


@app.function(
    image=image,
    gpu="L40S",
    timeout=60 * 60 * 2,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[modal.Secret.from_dotenv()],
)
def run_benchmark(
    run_dir: str = "",
    job_family: str = DEFAULT_JOB_FAMILY,
    dataset_path: str = DEFAULT_DATASET_PATH,
    prepared_dataset_name: str = "default",
    checkpoint_path: str = "",
    checkpoint_subpath: str = DEFAULT_CHECKPOINT_SUBPATH,
    safetensors_subpath: str = DEFAULT_SAFETENSORS_SUBPATH,
    vocab_subpath: str = DEFAULT_VOCAB_SUBPATH,
    benchmarks_subdir: str = DEFAULT_BENCHMARKS_SUBDIR,
    label: str = "baseline",
    reference_index: int = 0,
    text: str = "",
    text_file: str = "",
    nfe_steps: int = 16,
    cfg_strength: float = 2.0,
    sway_sampling_coef: float = -1.0,
    speed: float = 1.0,
    seed: int = 1234,
    vocoder_name: str = "vocos",
    use_ema: bool = True,
) -> dict[str, Any]:
    _configure_runtime_environment()
    os.chdir(REMOTE_F5_UPSTREAM_DIR)
    src_dir = str(Path(REMOTE_F5_UPSTREAM_DIR) / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    import numpy as np
    import soundfile as sf
    import torch
    from f5_tts.infer.utils_infer import infer_process, load_model, load_vocoder, preprocess_ref_audio_text
    from f5_tts.model import DiT

    resolved_run_dir = Path(run_dir) if run_dir.strip() else _latest_run_dir(job_family)
    _, safetensors_path = _resolve_checkpoint_paths(
        run_dir=resolved_run_dir,
        checkpoint_path=checkpoint_path,
        checkpoint_subpath=checkpoint_subpath,
        safetensors_subpath=safetensors_subpath,
    )

    vocab_path = resolved_run_dir / vocab_subpath
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocab file not found: {vocab_path}")

    dataset_root = Path(dataset_path)
    prep_dir = _prepared_dataset_dir(dataset_root, prepared_dataset_name)
    prepared_rows = _load_prepared_rows(prep_dir)
    reference = _pick_reference_sample(prepared_rows, reference_index)
    texts = _resolve_texts(text=text, text_file=text_file)

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    vocoder = load_vocoder(vocoder_name=vocoder_name, device="cuda")
    model = load_model(
        DiT,
        DEFAULT_MODEL_CFG,
        str(safetensors_path),
        mel_spec_type=vocoder_name,
        vocab_file=str(vocab_path),
        use_ema=use_ema,
        device="cuda",
    )

    ref_audio, ref_text = preprocess_ref_audio_text(reference["audio_path"], reference["text"])
    output_dir = _build_run_dir(resolved_run_dir, benchmarks_subdir, label, nfe_steps, cfg_strength, speed)
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[dict[str, Any]] = []
    for index, sample_text in enumerate(texts, start=1):
        started_at = time.time()
        generated_audio, sample_rate, _ = infer_process(
            ref_audio=ref_audio,
            ref_text=ref_text,
            gen_text=sample_text,
            model_obj=model,
            vocoder=vocoder,
            nfe_step=nfe_steps,
            cfg_strength=cfg_strength,
            sway_sampling_coef=sway_sampling_coef,
            speed=speed,
        )
        elapsed = time.time() - started_at
        output_path = output_dir / f"sample_{index:02d}.wav"
        sf.write(str(output_path), generated_audio, sample_rate)
        audio_duration_seconds = float(len(generated_audio)) / float(sample_rate) if sample_rate else 0.0
        rtf = elapsed / audio_duration_seconds if audio_duration_seconds > 0 else None
        outputs.append(
            {
                "index": index,
                "text": sample_text,
                "output_path": str(output_path),
                "sample_rate": int(sample_rate),
                "elapsed_seconds": elapsed,
                "audio_duration_seconds": audio_duration_seconds,
                "rtf": rtf,
            }
        )

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(resolved_run_dir),
        "checkpoint_path": str(safetensors_path),
        "vocab_path": str(vocab_path),
        "dataset_path": str(dataset_root),
        "reference_audio_path": reference["audio_path"],
        "reference_text": ref_text,
        "benchmark_dir": str(output_dir),
        "label": label,
        "device": "cuda",
        "nfe_steps": nfe_steps,
        "cfg_strength": cfg_strength,
        "sway_sampling_coef": sway_sampling_coef,
        "speed": speed,
        "seed": seed,
        "vocoder_name": vocoder_name,
        "use_ema": use_ema,
        "outputs": outputs,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return manifest


@app.local_entrypoint()
def main(
    run_dir: str = "",
    job_family: str = DEFAULT_JOB_FAMILY,
    dataset_path: str = DEFAULT_DATASET_PATH,
    prepared_dataset_name: str = "default",
    checkpoint_path: str = "",
    checkpoint_subpath: str = DEFAULT_CHECKPOINT_SUBPATH,
    safetensors_subpath: str = DEFAULT_SAFETENSORS_SUBPATH,
    vocab_subpath: str = DEFAULT_VOCAB_SUBPATH,
    benchmarks_subdir: str = DEFAULT_BENCHMARKS_SUBDIR,
    label: str = "baseline",
    reference_index: int = 0,
    text: str = "",
    text_file: str = "",
    nfe_steps: int = 16,
    cfg_strength: float = 2.0,
    sway_sampling_coef: float = -1.0,
    speed: float = 1.0,
    seed: int = 1234,
    vocoder_name: str = "vocos",
    use_ema: bool = True,
):
    payload = run_benchmark.remote(
        run_dir=run_dir,
        job_family=job_family,
        dataset_path=dataset_path,
        prepared_dataset_name=prepared_dataset_name,
        checkpoint_path=checkpoint_path,
        checkpoint_subpath=checkpoint_subpath,
        safetensors_subpath=safetensors_subpath,
        vocab_subpath=vocab_subpath,
        benchmarks_subdir=benchmarks_subdir,
        label=label,
        reference_index=reference_index,
        text=text,
        text_file=text_file,
        nfe_steps=nfe_steps,
        cfg_strength=cfg_strength,
        sway_sampling_coef=sway_sampling_coef,
        speed=speed,
        seed=seed,
        vocoder_name=vocoder_name,
        use_ema=use_ema,
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
