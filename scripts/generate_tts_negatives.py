from __future__ import annotations

import argparse
import csv
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Protocol

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import numpy as np

from wakeword.audio import load_audio, pad_or_trim, resample_if_needed, save_audio


TEXT_PLAN_COLUMNS = [
    "item_id",
    "text",
    "language",
    "category",
    "syllable_count",
    "phonetic_key",
    "text_family",
    "engine",
    "voice",
    "seed",
    "excluded_reason",
]
METADATA_COLUMNS = [
    "path",
    "label",
    "speaker_id",
    "environment",
    "device",
    "duration_sec",
    "item_id",
    "text",
    "language",
    "category",
    "syllable_count",
    "phonetic_key",
    "text_family",
    "engine",
    "voice",
    "seed",
    "stage",
    "excluded_reason",
]

TARGET_CHINESE_TERMS = {"露娜", "鲁娜", "路娜", "卢娜", "璐娜", "噜娜"}
TARGET_ENGLISH_TERMS = {
    "loona",
    "luna",
    "lunar",
    "loon",
    "loony",
    "lulu",
    "lona",
    "lorna",
    "lou",
    "low",
}
TARGET_PINYIN_SYLLABLES = {"lu", "lv", "lü", "lo", "lou", "nuo", "na", "nei", "la"}

KOKORO_VOICES = ["af_heart", "af_bella", "af_nicole", "am_puck", "bm_daniel"]
PIPER_VOICES = ["zh_CN-huayan-medium", "en_US-lessac-medium"]
DEFAULT_TTS_CACHE_DIR = Path("models/tts/open_source")
KOKORO_REPO = "onnx-community/Kokoro-82M-v1.0-ONNX"
KOKORO_MODEL_FILE = "onnx/model_quantized.onnx"
KOKORO_VOICE_FILES = {
    "af_heart": "voices/af_heart.bin",
    "af_bella": "voices/af_bella.bin",
    "af_nicole": "voices/af_nicole.bin",
    "am_puck": "voices/am_puck.bin",
    "bm_daniel": "voices/bm_daniel.bin",
}
PIPER_REPO = "rhasspy/piper-voices"
PIPER_VOICE_FILES = {
    "zh_CN-huayan-medium": (
        "zh/zh_CN/huayan/medium/zh_CN-huayan-medium.onnx",
        "zh/zh_CN/huayan/medium/zh_CN-huayan-medium.onnx.json",
    ),
    "en_US-lessac-medium": (
        "en/en_US/lessac/medium/en_US-lessac-medium.onnx",
        "en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
    ),
}

TEXT_POOLS = {
    "zh_redup": [
        "宝宝",
        "点点",
        "看看",
        "听听",
        "跳跳",
        "拍拍",
        "早早",
        "慢慢",
        "快快",
        "甜甜",
        "圆圆",
        "小小",
        "多多",
        "亮亮",
        "蓝蓝",
        "白白",
        "黑黑",
        "红红",
        "静静",
        "轻轻",
    ],
    "zh_word": [
        "开门",
        "关灯",
        "播放",
        "暂停",
        "天气",
        "时间",
        "音乐",
        "电话",
        "回家",
        "出发",
        "安静",
        "明天",
        "今天",
        "上午",
        "下午",
        "晚上",
        "客厅",
        "厨房",
        "卧室",
        "书房",
        "电视",
        "风扇",
        "窗帘",
        "空调",
    ],
    "zh_phrase": [
        "开一下灯",
        "关一下灯",
        "播放音乐",
        "暂停播放",
        "天气怎样",
        "现在几点",
        "回到主页",
        "声音小点",
        "声音大点",
        "打开电视",
        "关闭电视",
        "打开风扇",
        "关闭风扇",
        "切到客厅",
        "明天提醒",
    ],
    "en_short": [
        "hello",
        "beep",
        "robot",
        "music",
        "timer",
        "coffee",
        "lights",
        "open",
        "close",
        "start",
        "stop",
        "happy",
        "ready",
        "quiet",
        "button",
        "remote",
    ],
    "en_phrase": [
        "turn on",
        "turn off",
        "play song",
        "good day",
        "try again",
        "go home",
        "next one",
        "stop now",
        "open it",
        "close it",
    ],
}

SAFE_ZH_UNITS = [
    ("开", "kai"),
    ("关", "guan"),
    ("灯", "deng"),
    ("门", "men"),
    ("看", "kan"),
    ("听", "ting"),
    ("走", "zou"),
    ("停", "ting"),
    ("播", "bo"),
    ("唱", "chang"),
    ("跳", "tiao"),
    ("拍", "pai"),
    ("静", "jing"),
    ("轻", "qing"),
    ("快", "kuai"),
    ("慢", "man"),
    ("响", "xiang"),
    ("笑", "xiao"),
    ("早", "zao"),
    ("晚", "wan"),
    ("晴", "qing"),
    ("雨", "yu"),
    ("风", "feng"),
    ("云", "yun"),
    ("星", "xing"),
    ("水", "shui"),
    ("茶", "cha"),
    ("饭", "fan"),
    ("书", "shu"),
    ("车", "che"),
    ("球", "qiu"),
    ("画", "hua"),
]

SAFE_EN_UNITS = [
    "go",
    "up",
    "on",
    "off",
    "yes",
    "no",
    "hey",
    "beep",
    "tap",
    "play",
    "stop",
    "start",
    "door",
    "lamp",
    "room",
    "book",
    "song",
    "time",
    "day",
    "night",
    "blue",
    "green",
    "red",
    "white",
    "quick",
    "slow",
    "soft",
    "clear",
    "home",
    "desk",
]


class Synthesizer(Protocol):
    def synthesize(self, row: dict, wav_path: Path, sample_rate: int, clip_samples: int) -> None:
        ...


def _normalize_english(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _pinyin_syllables(text: str) -> list[str]:
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return []
    return [part.lower().replace("v", "ü") for part in lazy_pinyin(text, style=Style.NORMAL, errors="ignore")]


def _phonetic_key(text: str, language: str) -> str:
    if language == "zh":
        syllables = _pinyin_syllables(text)
        if syllables:
            return "-".join(syllables)
    return "-".join(part for part in re.split(r"[^a-z0-9]+", text.lower()) if part)


def is_allowed_negative_text(text: str) -> bool:
    compact = text.replace(" ", "").strip().lower()
    if not compact or len(compact) > 10:
        return False
    if any(term in text for term in TARGET_CHINESE_TERMS):
        return False
    english = _normalize_english(text)
    if any(term in english for term in TARGET_ENGLISH_TERMS):
        return False
    syllables = _pinyin_syllables(text)
    if syllables and any(syllable in TARGET_PINYIN_SYLLABLES for syllable in syllables):
        return False
    return True


def _voices_for_engine(engine: str, language: str | None = None) -> list[str]:
    if engine == "kokoro":
        return KOKORO_VOICES
    if engine == "piper":
        if language == "zh":
            return ["zh_CN-huayan-medium"]
        if language == "en":
            return ["en_US-lessac-medium"]
        return PIPER_VOICES
    return [f"{engine}_voice"]


def _engine_for_index(index: int, engines: list[str], category: str) -> str:
    if category.startswith("zh_") and "piper" in engines:
        return "piper"
    if "syllable" in category and category.startswith("en_") and "kokoro" in engines and "piper" in engines:
        return "piper" if index % 5 == 4 else "kokoro"
    if category.startswith("en_") and "kokoro" in engines:
        return "kokoro"
    if engines == ["kokoro", "piper"] or engines == ["piper", "kokoro"]:
        return "piper" if index % 5 == 4 else "kokoro"
    return engines[index % len(engines)]


def _parse_syllable_curriculum(value: str | list[int] | tuple[int, ...] | None) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, str):
        result = [int(part.strip()) for part in value.split(",") if part.strip()]
    else:
        result = [int(part) for part in value]
    invalid = [item for item in result if item < 1 or item > 4]
    if invalid:
        raise ValueError(f"Only 1-4 syllable curriculum values are supported: {invalid}")
    return result


def _syllable_row_text(index: int, syllable_count: int, language: str) -> tuple[str, str, str, str]:
    if language == "zh":
        base = len(SAFE_ZH_UNITS)
        units = [
            SAFE_ZH_UNITS[
                ((index // (base ** step)) + step * 7 + syllable_count * 3 + index * (step + 1))
                % base
            ]
            for step in range(syllable_count)
        ]
        text = "".join(unit[0] for unit in units)
        phonetic_key = "-".join(unit[1] for unit in units)
        return text, "zh", f"zh_syllable_{syllable_count}", phonetic_key

    base = len(SAFE_EN_UNITS)
    words = [
        SAFE_EN_UNITS[
            ((index // (base ** step)) + step * 5 + syllable_count * 2 + index * (step + 3))
            % base
        ]
        for step in range(syllable_count)
    ]
    # Keep the existing text length guard happy for four short English tokens.
    while len("".join(words)) > 10:
        index += 1
        words = [
            SAFE_EN_UNITS[
                ((index // (base ** step)) + step * 5 + syllable_count * 2 + index * (step + 3))
                % base
            ]
            for step in range(syllable_count)
        ]
    text = " ".join(words)
    phonetic_key = "-".join(words)
    return text, "en", f"en_syllable_{syllable_count}", phonetic_key


def _build_syllable_text_plan(
    count: int,
    engines: list[str],
    seed: int,
    syllable_curriculum: list[int],
) -> list[dict]:
    rng = random.Random(seed)
    order = list(syllable_curriculum)
    rng.shuffle(order)
    rows = []
    index = 0
    attempts = 0
    while len(rows) < count:
        position = index % len(order)
        cycle_index = index // len(order)
        syllable_count = order[position]
        language = "zh" if (cycle_index + position) % 2 == 0 else "en"
        text, language, text_family, phonetic_key = _syllable_row_text(
            index + attempts,
            syllable_count,
            language,
        )
        attempts += 1
        if not is_allowed_negative_text(text):
            continue
        category = text_family
        engine = _engine_for_index(index, engines, category)
        voices = _voices_for_engine(engine, language)
        voice = voices[(index + seed) % len(voices)]
        rows.append(
            {
                "item_id": f"tts_{index:06d}",
                "text": text,
                "language": language,
                "category": category,
                "syllable_count": str(syllable_count),
                "phonetic_key": phonetic_key,
                "text_family": text_family,
                "engine": engine,
                "voice": voice,
                "seed": str(seed),
                "excluded_reason": "",
            }
        )
        index += 1
    return rows


def build_text_plan(
    count: int,
    engines: list[str] | None = None,
    seed: int = 42,
    syllable_curriculum: str | list[int] | tuple[int, ...] | None = None,
) -> list[dict]:
    engines = engines or ["kokoro", "piper"]
    if count < 1:
        return []
    parsed_curriculum = _parse_syllable_curriculum(syllable_curriculum)
    if parsed_curriculum:
        return _build_syllable_text_plan(count, engines, seed, parsed_curriculum)
    rng = random.Random(seed)
    pools = {
        category: [text for text in texts if is_allowed_negative_text(text)]
        for category, texts in TEXT_POOLS.items()
    }
    categories = [category for category, texts in pools.items() if texts]
    for texts in pools.values():
        rng.shuffle(texts)
    rng.shuffle(categories)
    rows = []
    for index in range(count):
        category = categories[index % len(categories)]
        texts = pools[category]
        text = texts[(index // len(categories)) % len(texts)]
        language = "zh" if category.startswith("zh_") else "en"
        engine = _engine_for_index(index, engines, category)
        voices = _voices_for_engine(engine, language)
        voice = voices[(index + seed) % len(voices)]
        rows.append(
            {
                "item_id": f"tts_{index:06d}",
                "text": text,
                "language": language,
                "category": category,
                "syllable_count": "",
                "phonetic_key": _phonetic_key(text, language),
                "text_family": category,
                "engine": engine,
                "voice": voice,
                "seed": str(seed),
                "excluded_reason": "",
            }
        )
    return rows


def _write_csv(path: str | Path, fieldnames: list[str], rows: list[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


class KokoroOnnxSynthesizer:
    def __init__(self, model_path: str | Path | None = None, voices_path: str | Path | None = None) -> None:
        try:
            from kokoro_onnx import Kokoro
            from kokoro_onnx.config import MAX_PHONEME_LENGTH, SAMPLE_RATE
            from kokoro_onnx.trim import trim as trim_audio
        except ImportError as exc:
            raise RuntimeError("Install Kokoro first: pip install 'kokoro-onnx'") from exc
        if not model_path or not voices_path:
            raise RuntimeError(
                "Kokoro requires --kokoro_model and --kokoro_voices, or KOKORO_ONNX_MODEL/KOKORO_ONNX_VOICES."
            )
        self.kokoro = Kokoro(str(model_path), str(voices_path))
        self.max_phoneme_length = MAX_PHONEME_LENGTH
        self.source_rate = SAMPLE_RATE
        self.trim_audio = trim_audio
        self.input_names = {model_input.name for model_input in self.kokoro.sess.get_inputs()}

    def _create_audio(self, phonemes: str, voice: np.ndarray, speed: float = 1.0) -> np.ndarray:
        phonemes = phonemes[: self.max_phoneme_length]
        tokens = np.array(self.kokoro.tokenizer.tokenize(phonemes), dtype=np.int64)
        style = voice[len(tokens)]
        input_ids = np.array([[0, *tokens.tolist(), 0]], dtype=np.int64)
        if "input_ids" in self.input_names:
            inputs = {
                "input_ids": input_ids,
                "style": np.array(style, dtype=np.float32),
                "speed": np.array([speed], dtype=np.float32),
            }
        else:
            inputs = {
                "tokens": input_ids,
                "style": np.array(style, dtype=np.float32),
                "speed": np.ones(1, dtype=np.float32) * speed,
            }
        return self.kokoro.sess.run(None, inputs)[0]

    def synthesize(self, row: dict, wav_path: Path, sample_rate: int, clip_samples: int) -> None:
        lang = "zh" if row["language"] == "zh" else "en-us"
        voice = self.kokoro.get_voice_style(row["voice"])
        phonemes = self.kokoro.tokenizer.phonemize(row["text"], lang)
        audio_parts = []
        for phoneme_batch in self.kokoro._split_phonemes(phonemes):
            audio_part = self._create_audio(phoneme_batch, voice)
            audio_part, _ = self.trim_audio(audio_part)
            audio_parts.append(audio_part)
        if not audio_parts:
            audio_parts = [np.zeros(1, dtype=np.float32)]
        audio = np.concatenate(audio_parts)
        waveform = torch.as_tensor(audio, dtype=torch.float32).view(-1)
        waveform = resample_if_needed(waveform, int(self.source_rate), sample_rate)
        save_audio(wav_path, pad_or_trim(waveform, clip_samples), sample_rate)


class PiperSynthesizer:
    def __init__(
        self,
        model_path: str | Path | dict[str, str | Path] | None = None,
        executable: str = "piper",
    ) -> None:
        if not model_path:
            raise RuntimeError("Piper requires --piper_model or PIPER_MODEL.")
        if isinstance(model_path, dict):
            self.model_paths = {voice: str(path) for voice, path in model_path.items()}
            self.model_path = next(iter(self.model_paths.values()))
        else:
            self.model_paths = {}
            self.model_path = str(model_path)
        self.executable = _resolve_piper_executable(executable)
        self.voices = {}
        try:
            from piper import PiperVoice
        except ImportError as exc:
            raise RuntimeError("Install Piper first: pip install 'piper-tts'") from exc
        self.piper_voice_cls = PiperVoice

    def _load_voice(self, model_path: str):
        if model_path not in self.voices:
            self.voices[model_path] = self.piper_voice_cls.load(model_path)
        return self.voices[model_path]

    def synthesize(self, row: dict, wav_path: Path, sample_rate: int, clip_samples: int) -> None:
        model_path = self.model_paths.get(row.get("voice", ""), self.model_path)
        voice = self._load_voice(model_path)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            with wave.open(str(temp_path), "wb") as wav_file:
                voice.synthesize_wav(row["text"], wav_file)
            waveform = load_audio(temp_path, sample_rate=sample_rate)
        except Exception:
            subprocess.run(
                [self.executable, "--model", model_path, "--output_file", str(temp_path)],
                input=row["text"],
                text=True,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            waveform = load_audio(temp_path, sample_rate=sample_rate)
        finally:
            temp_path.unlink(missing_ok=True)
        save_audio(wav_path, pad_or_trim(waveform, clip_samples), sample_rate)


def _hf_download(repo_id: str, filename: str, local_dir: Path, attempts: int = 5) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Install huggingface_hub first: pip install huggingface_hub") from exc
    destination = local_dir / filename
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return Path(hf_hub_download(repo_id, filename, repo_type="model", local_dir=local_dir))
        except Exception as exc:
            last_error = exc
            if attempt == attempts:
                break
            time.sleep(min(2 * attempt, 8))
    raise RuntimeError(f"Failed to download {repo_id}/{filename}: {last_error}") from last_error


def download_kokoro_assets(cache_dir: str | Path = DEFAULT_TTS_CACHE_DIR) -> tuple[Path, Path]:
    cache_dir = Path(cache_dir) / "kokoro"
    model_path = _hf_download(KOKORO_REPO, KOKORO_MODEL_FILE, cache_dir)
    voices_npz = cache_dir / "voices_selected.npz"
    voice_arrays = {}
    for voice, filename in KOKORO_VOICE_FILES.items():
        voice_path = _hf_download(KOKORO_REPO, filename, cache_dir)
        data = np.fromfile(voice_path, dtype=np.float32)
        if data.size % 256 != 0:
            raise RuntimeError(f"Unexpected Kokoro voice shape for {voice_path}: {data.size} floats")
        voice_arrays[voice] = data.reshape(-1, 1, 256)
    np.savez(voices_npz, **voice_arrays)
    return model_path, voices_npz


def download_piper_assets(cache_dir: str | Path = DEFAULT_TTS_CACHE_DIR) -> dict[str, Path]:
    cache_dir = Path(cache_dir) / "piper"
    models = {}
    for voice, (model_file, config_file) in PIPER_VOICE_FILES.items():
        model_path = _hf_download(PIPER_REPO, model_file, cache_dir)
        config_path = _hf_download(PIPER_REPO, config_file, cache_dir)
        expected_config = model_path.with_suffix(model_path.suffix + ".json")
        if config_path != expected_config and not expected_config.exists():
            expected_config.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(config_path, expected_config)
        models[voice] = model_path
    return models


def _resolve_piper_executable(executable: str) -> str:
    if executable != "piper":
        return executable
    resolved = shutil.which("piper")
    if resolved:
        return resolved
    candidates = [
        Path(sys.executable).parent / "piper",
        Path(os.environ.get("VIRTUAL_ENV", "")) / "bin" / "piper",
        Path.cwd() / ".venv" / "bin" / "piper",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return executable


def _make_synthesizer(engine: str, args: argparse.Namespace | None = None) -> Synthesizer:
    args = args or argparse.Namespace()
    if engine == "kokoro":
        kokoro_model = getattr(args, "kokoro_model", None) or os.environ.get("KOKORO_ONNX_MODEL")
        kokoro_voices = getattr(args, "kokoro_voices", None) or os.environ.get("KOKORO_ONNX_VOICES")
        if not kokoro_model or not kokoro_voices:
            kokoro_model, kokoro_voices = download_kokoro_assets(
                getattr(args, "tts_cache_dir", DEFAULT_TTS_CACHE_DIR)
            )
        return KokoroOnnxSynthesizer(
            kokoro_model,
            kokoro_voices,
        )
    if engine == "piper":
        piper_model = getattr(args, "piper_model", None) or os.environ.get("PIPER_MODEL")
        if not piper_model:
            piper_model = download_piper_assets(getattr(args, "tts_cache_dir", DEFAULT_TTS_CACHE_DIR))
        return PiperSynthesizer(
            piper_model,
            getattr(args, "piper_bin", "piper"),
        )
    raise RuntimeError(f"Unsupported TTS engine {engine!r}.")


def generate_tts_dataset(
    count: int = 10000,
    stage_size: int = 2000,
    engines: list[str] | None = None,
    seed: int = 42,
    out_dir: str | Path = "data/raw/negative/tts_short_10000",
    text_plan_path: str | Path = "data/manifests/tts_short_text_plan.csv",
    sample_rate: int = 16000,
    clip_duration_ms: int = 1500,
    syllable_curriculum: str | list[int] | tuple[int, ...] | None = None,
    synthesizers: dict[str, Synthesizer] | None = None,
    synthesizer_args: argparse.Namespace | None = None,
) -> dict:
    engines = engines or ["kokoro", "piper"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_samples = int(sample_rate * clip_duration_ms / 1000)
    text_plan = build_text_plan(
        count,
        engines=engines,
        seed=seed,
        syllable_curriculum=syllable_curriculum,
    )
    _write_csv(text_plan_path, TEXT_PLAN_COLUMNS, text_plan)
    synthesizers = dict(synthesizers or {})
    metadata_rows = []
    for index, row in enumerate(text_plan):
        engine = row["engine"]
        if engine not in synthesizers:
            synthesizers[engine] = _make_synthesizer(engine, synthesizer_args)
        wav_name = f"{row['item_id']}_{engine}_{row['voice']}.wav"
        wav_path = out_dir / wav_name
        synthesizers[engine].synthesize(row, wav_path, sample_rate, clip_samples)
        stage = ((index // stage_size) + 1) * stage_size
        metadata_rows.append(
            {
                "path": wav_name,
                "label": "unknown",
                "speaker_id": f"tts_{engine}_{row['voice']}",
                "environment": "tts_short",
                "device": engine,
                "duration_sec": f"{clip_samples / sample_rate:.6f}",
                "item_id": row["item_id"],
                "text": row["text"],
                "language": row["language"],
                "category": row["category"],
                "syllable_count": row.get("syllable_count", ""),
                "phonetic_key": row.get("phonetic_key", ""),
                "text_family": row.get("text_family", row["category"]),
                "engine": engine,
                "voice": row["voice"],
                "seed": row["seed"],
                "stage": f"stage_{stage:05d}",
                "excluded_reason": "",
            }
        )
    metadata_path = _write_csv(out_dir / "metadata.csv", METADATA_COLUMNS, metadata_rows)
    return {
        "count": len(metadata_rows),
        "out_dir": str(out_dir),
        "metadata_path": str(metadata_path),
        "text_plan_path": str(text_plan_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--stage_size", type=int, default=2000)
    parser.add_argument("--engines", default="kokoro,piper")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", default="data/raw/negative/tts_short_10000")
    parser.add_argument("--text_plan_path", default="data/manifests/tts_short_text_plan.csv")
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--clip_duration_ms", type=int, default=1500)
    parser.add_argument("--syllable_curriculum")
    parser.add_argument("--kokoro_model")
    parser.add_argument("--kokoro_voices")
    parser.add_argument("--piper_model")
    parser.add_argument("--piper_bin", default="piper")
    parser.add_argument("--tts_cache_dir", default=str(DEFAULT_TTS_CACHE_DIR))
    args = parser.parse_args()
    engines = [engine.strip() for engine in args.engines.split(",") if engine.strip()]
    result = generate_tts_dataset(
        count=args.count,
        stage_size=args.stage_size,
        engines=engines,
        seed=args.seed,
        out_dir=args.out_dir,
        text_plan_path=args.text_plan_path,
        sample_rate=args.sample_rate,
        clip_duration_ms=args.clip_duration_ms,
        syllable_curriculum=args.syllable_curriculum,
        synthesizer_args=args,
    )
    print(result)


if __name__ == "__main__":
    main()
