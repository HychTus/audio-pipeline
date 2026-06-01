#!/usr/bin/env python3
"""Run FOA SELD inference and export frame/event spatial timelines."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


CLASS_LABELS = [
    "female_speech",
    "male_speech",
    "clapping",
    "telephone",
    "laughter",
    "domestic_sounds",
    "walk_footsteps",
    "door_open_close",
    "music",
    "musical_instrument",
    "water_tap_faucet",
    "bell",
    "knock",
]


@dataclass
class Detection:
    frame: int
    time: float
    class_index: int
    model_track: int
    x: float
    y: float
    z: float
    distance: float
    activity: float
    azimuth: float
    elevation: float
    sector: str
    source_id: int | None = None


@dataclass
class ActiveTrack:
    source_id: int
    class_index: int
    detections: list[Detection] = field(default_factory=list)
    last_frame: int = -1


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent
    default_model = repo_root / "external" / "DCASE2024_seld_baseline" / "3_1_dev_split0_multiaccdoa_foa_model.h5"
    parser = argparse.ArgumentParser(description="FOA SELD inference with DCASE CSV and spatial timeline outputs.")
    parser.add_argument("input", type=Path, help="A 4-channel FOA audio file or a directory containing audio files.")
    parser.add_argument("--output-dir", type=Path, default=repo_root / "outputs" / "seld", help="Output directory.")
    parser.add_argument("--model", type=Path, default=default_model, help="Path to the DCASE2024 FOA model weights.")
    parser.add_argument("--normalizer", type=Path, default=None, help="Optional joblib StandardScaler from DCASE feature preprocessing.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"], help="Torch device.")
    parser.add_argument("--activity-threshold", type=float, default=0.5, help="ACCDOA vector norm threshold.")
    parser.add_argument("--association-angle-threshold", type=float, default=35.0, help="Max angle in degrees for timeline association.")
    parser.add_argument("--max-gap-frames", type=int, default=2, help="Keep a track alive for this many 100 ms frames.")
    parser.add_argument("--min-event-frames", type=int, default=2, help="Drop event tracks shorter than this many frames.")
    parser.add_argument("--write-frame-jsonl", action="store_true", help="Also write one frame-level JSON object per detection.")
    return parser.parse_args()


def load_foa_audio(path: Path, target_fs: int) -> tuple[np.ndarray, int, dict[str, Any]]:
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    decoded_from = path.suffix.lower().lstrip(".")
    if path.suffix.lower() == ".wav":
        fs, audio = wavfile.read(path)
    else:
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(path),
                    "-ar",
                    str(target_fs),
                    "-acodec",
                    "pcm_s16le",
                    tmp.name,
                ],
                check=True,
            )
            fs, audio = wavfile.read(tmp.name)

    if audio.ndim != 2 or audio.shape[1] < 4:
        raise ValueError(f"{path} must be a multichannel audio file with at least 4 FOA channels")

    original_dtype = str(audio.dtype)
    audio = audio[:, :4]
    if np.issubdtype(audio.dtype, np.integer):
        scale = float(np.iinfo(audio.dtype).max)
        audio = audio.astype(np.float32) / scale
    else:
        audio = audio.astype(np.float32)

    if fs != target_fs:
        gcd = math.gcd(fs, target_fs)
        audio = resample_poly(audio, target_fs // gcd, fs // gcd, axis=0).astype(np.float32)

    report = {
        "decode_ok": True,
        "decoded_from": decoded_from,
        "original_sample_rate": fs,
        "sample_rate": target_fs,
        "original_dtype": original_dtype,
        "num_channels": 4,
        "duration_s": round(float(audio.shape[0]) / float(target_fs), 6),
        "silence_ratio": estimate_silence_ratio(audio, target_fs),
        "clipping_ratio": estimate_clipping_ratio(audio),
    }
    return audio, target_fs, report


def estimate_silence_ratio(audio: np.ndarray, fs: int) -> float:
    frame = max(1, int(0.1 * fs))
    usable = audio[: audio.shape[0] - (audio.shape[0] % frame)]
    if usable.size == 0:
        return 1.0
    rms = np.sqrt(np.mean(usable.reshape(-1, frame, audio.shape[1]) ** 2, axis=(1, 2)))
    return round(float(np.mean(rms < 1e-4)), 6)


def estimate_clipping_ratio(audio: np.ndarray) -> float:
    return round(float(np.mean(np.abs(audio) > 0.999)), 6)


def extract_foa_features(audio: np.ndarray, fs: int, params: dict[str, Any]) -> np.ndarray:
    import librosa

    hop_len = int(fs * params["hop_len_s"])
    win_len = 2 * hop_len
    nfft = 2 ** (win_len - 1).bit_length()
    nb_frames = int(audio.shape[0] / float(hop_len))
    nb_mel_bins = params["nb_mel_bins"]
    eps = 1e-8

    mel_wts = librosa.filters.mel(sr=fs, n_fft=nfft, n_mels=nb_mel_bins).T
    spectra = []
    for ch in range(4):
        stft = librosa.core.stft(
            np.asfortranarray(audio[:, ch] + eps),
            n_fft=nfft,
            hop_length=hop_len,
            win_length=win_len,
            window="hann",
        )
        spectra.append(stft[:, :nb_frames])
    linear_spectra = np.array(spectra).T

    mel_feat = np.zeros((linear_spectra.shape[0], nb_mel_bins, linear_spectra.shape[-1]), dtype=np.float32)
    for ch in range(linear_spectra.shape[-1]):
        mag_spectra = np.abs(linear_spectra[:, :, ch]) ** 2
        mel_spectra = np.dot(mag_spectra, mel_wts)
        mel_feat[:, :, ch] = librosa.power_to_db(mel_spectra)
    mel_feat = mel_feat.transpose((0, 2, 1)).reshape((linear_spectra.shape[0], -1))

    w = linear_spectra[:, :, 0]
    intensity = np.real(np.conj(w)[:, :, np.newaxis] * linear_spectra[:, :, 1:])
    energy = eps + (np.abs(w) ** 2 + (np.abs(linear_spectra[:, :, 1:]) ** 2).sum(-1) / 3.0)
    intensity_norm = intensity / energy[:, :, np.newaxis]
    intensity_mel = np.transpose(np.dot(np.transpose(intensity_norm, (0, 2, 1)), mel_wts), (0, 2, 1))
    foa_iv = intensity_mel.transpose((0, 2, 1)).reshape((linear_spectra.shape[0], nb_mel_bins * 3))
    feat = np.concatenate((mel_feat, foa_iv), axis=-1).astype(np.float32)

    return feat


def normalize_features(features: np.ndarray, normalizer_path: Path | None) -> tuple[np.ndarray, dict[str, Any]]:
    if normalizer_path is not None:
        import joblib

        scaler = joblib.load(normalizer_path)
        return scaler.transform(features).astype(np.float32), {
            "normalization": "joblib_standard_scaler",
            "normalizer_path": str(normalizer_path),
        }

    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    return ((features - mean) / np.maximum(std, 1e-8)).astype(np.float32), {
        "normalization": "per_file_standardization",
        "normalizer_path": None,
    }


def split_features(features: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, int]:
    feature_seq_len = params["feature_sequence_length"]
    nb_mel_bins = params["nb_mel_bins"]
    nb_ch = features.shape[1] // nb_mel_bins
    nb_valid_label_frames = int(features.shape[0] // int(params["label_hop_len_s"] / params["hop_len_s"]))
    nb_sequences = int(math.ceil(features.shape[0] / float(feature_seq_len)))
    padded_len = nb_sequences * feature_seq_len
    padded = np.ones((padded_len, features.shape[1]), dtype=np.float32) * 1e-6
    padded[: features.shape[0], :] = features
    data = padded.reshape(nb_sequences, feature_seq_len, nb_ch, nb_mel_bins)
    data = np.transpose(data, (0, 2, 1, 3))
    return data, nb_valid_label_frames


def select_device(requested: str):
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def load_model(params: dict[str, Any], model_path: Path, device):
    import torch

    repo_root = Path(__file__).resolve().parent
    baseline_dir = repo_root / "external" / "DCASE2024_seld_baseline"
    sys.path.insert(0, str(baseline_dir))
    import seldnet_model

    data_in = (1, 7, params["feature_sequence_length"], params["nb_mel_bins"])
    data_out = (1, params["label_sequence_length"], params["unique_classes"] * 3 * 4)
    model = seldnet_model.SeldModel(data_in, data_out, params).to(device)
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def run_model(model, data: np.ndarray, device, batch_size: int = 16) -> np.ndarray:
    import torch

    outputs = []
    with torch.no_grad():
        for start in range(0, data.shape[0], batch_size):
            batch = torch.tensor(data[start : start + batch_size]).to(device).float()
            outputs.append(model(batch).detach().cpu().numpy())
    return np.concatenate(outputs, axis=0).reshape(-1, outputs[0].shape[-1])


def decode_multi_accdoa(output: np.ndarray, params: dict[str, Any], threshold: float) -> list[Detection]:
    nb_classes = params["unique_classes"]
    hop = params["label_hop_len_s"]
    detections: list[Detection] = []
    for frame_idx in range(output.shape[0]):
        frame = output[frame_idx]
        for model_track in range(3):
            offset = model_track * 4 * nb_classes
            x = frame[offset : offset + nb_classes]
            y = frame[offset + nb_classes : offset + 2 * nb_classes]
            z = frame[offset + 2 * nb_classes : offset + 3 * nb_classes]
            dist = frame[offset + 3 * nb_classes : offset + 4 * nb_classes]
            activity = np.sqrt(x**2 + y**2 + z**2)
            for class_index in np.where(activity > threshold)[0]:
                azimuth, elevation = cartesian_to_polar(float(x[class_index]), float(y[class_index]), float(z[class_index]))
                detections.append(
                    Detection(
                        frame=frame_idx,
                        time=round(frame_idx * hop, 6),
                        class_index=int(class_index),
                        model_track=model_track,
                        x=float(x[class_index]),
                        y=float(y[class_index]),
                        z=float(z[class_index]),
                        distance=float(max(0.0, dist[class_index])),
                        activity=float(activity[class_index]),
                        azimuth=azimuth,
                        elevation=elevation,
                        sector=sector_from_angles(azimuth, elevation),
                    )
                )
    return detections


def cartesian_to_polar(x: float, y: float, z: float) -> tuple[float, float]:
    azimuth = math.degrees(math.atan2(y, x))
    elevation = math.degrees(math.atan2(z, math.sqrt(x * x + y * y)))
    return round(azimuth, 3), round(elevation, 3)


def angular_distance(a: Detection, b: Detection) -> float:
    va = np.array([a.x, a.y, a.z], dtype=np.float64)
    vb = np.array([b.x, b.y, b.z], dtype=np.float64)
    va /= max(np.linalg.norm(va), 1e-8)
    vb /= max(np.linalg.norm(vb), 1e-8)
    return float(math.degrees(math.acos(np.clip(np.dot(va, vb), -1.0, 1.0))))


def sector_from_angles(azimuth: float, elevation: float) -> str:
    if elevation >= 35:
        vertical = "upper"
    elif elevation <= -35:
        vertical = "lower"
    else:
        vertical = None

    directions = [
        ("front", -22.5, 22.5),
        ("front_left", 22.5, 67.5),
        ("left", 67.5, 112.5),
        ("back_left", 112.5, 157.5),
        ("back", 157.5, 180.0),
        ("back", -180.0, -157.5),
        ("back_right", -157.5, -112.5),
        ("right", -112.5, -67.5),
        ("front_right", -67.5, -22.5),
    ]
    horizontal = "front"
    for name, low, high in directions:
        if low <= azimuth < high:
            horizontal = name
            break
    return f"{vertical}_{horizontal}" if vertical else horizontal


def assign_source_timelines(
    detections: list[Detection], angle_threshold: float, max_gap_frames: int
) -> list[ActiveTrack]:
    tracks: list[ActiveTrack] = []
    next_source_id = 1
    by_frame: dict[int, list[Detection]] = {}
    for det in detections:
        by_frame.setdefault(det.frame, []).append(det)

    for frame_idx in sorted(by_frame):
        frame_dets = sorted(by_frame[frame_idx], key=lambda item: item.activity, reverse=True)
        used_tracks: set[int] = set()
        for det in frame_dets:
            candidates = [
                (idx, angular_distance(track.detections[-1], det))
                for idx, track in enumerate(tracks)
                if track.class_index == det.class_index
                and frame_idx - track.last_frame <= max_gap_frames + 1
                and idx not in used_tracks
            ]
            candidates = [(idx, angle) for idx, angle in candidates if angle <= angle_threshold]
            if candidates:
                track_idx, _ = min(candidates, key=lambda item: item[1])
                track = tracks[track_idx]
            else:
                track = ActiveTrack(source_id=next_source_id, class_index=det.class_index)
                tracks.append(track)
                track_idx = len(tracks) - 1
                next_source_id += 1
            det.source_id = track.source_id
            track.detections.append(det)
            track.last_frame = frame_idx
            used_tracks.add(track_idx)
    return tracks


def track_to_event(track: ActiveTrack, params: dict[str, Any]) -> dict[str, Any]:
    detections = track.detections
    hop = params["label_hop_len_s"]
    start = detections[0].frame * hop
    end = (detections[-1].frame + 1) * hop
    az = np.array([d.azimuth for d in detections], dtype=np.float32)
    el = np.array([d.elevation for d in detections], dtype=np.float32)
    dist = np.array([d.distance for d in detections], dtype=np.float32)
    movement_deg = float(np.max([angular_distance(detections[i - 1], detections[i]) for i in range(1, len(detections))], initial=0.0))
    return {
        "event_id": f"evt_{track.source_id:04d}",
        "source_id": track.source_id,
        "class_index": track.class_index,
        "event_label": CLASS_LABELS[track.class_index] if track.class_index < len(CLASS_LABELS) else f"class_{track.class_index}",
        "start": round(float(start), 3),
        "end": round(float(end), 3),
        "duration": round(float(end - start), 3),
        "motion": "moving" if movement_deg >= 20.0 or float(np.std(az)) >= 15.0 else "static",
        "movement_deg_max_step": round(movement_deg, 3),
        "mean_azimuth": round(float(np.mean(az)), 3),
        "mean_elevation": round(float(np.mean(el)), 3),
        "mean_distance": round(float(np.mean(dist)), 3),
        "confidence": round(float(np.mean([min(d.activity, 1.0) for d in detections])), 4),
        "sector_timeline": compress_sectors(detections, hop),
        "spatial_timeline": [
            {
                "time": round(d.time, 3),
                "azimuth": d.azimuth,
                "elevation": d.elevation,
                "distance": round(d.distance, 4),
                "sector": d.sector,
                "activity": round(d.activity, 4),
            }
            for d in detections
        ],
    }


def compress_sectors(detections: list[Detection], hop: float) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    current_sector = None
    start_frame = None
    last_frame = None
    for det in detections:
        if det.sector != current_sector:
            if current_sector is not None and start_frame is not None and last_frame is not None:
                spans.append(
                    {
                        "start": round(start_frame * hop, 3),
                        "end": round((last_frame + 1) * hop, 3),
                        "sector": current_sector,
                    }
                )
            current_sector = det.sector
            start_frame = det.frame
        last_frame = det.frame
    if current_sector is not None and start_frame is not None and last_frame is not None:
        spans.append({"start": round(start_frame * hop, 3), "end": round((last_frame + 1) * hop, 3), "sector": current_sector})
    return spans


def write_outputs(
    wav_path: Path,
    output_dir: Path,
    detections: list[Detection],
    events: list[dict[str, Any]],
    media_report: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = wav_path.stem
    csv_path = output_dir / f"{stem}.dcase.csv"
    json_path = output_dir / f"{stem}.timeline.json"

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        for det in detections:
            writer.writerow([det.frame, det.class_index, det.source_id or 0, det.x, det.y, det.z, det.distance])

    payload = {
        "clip_id": stem,
        "audio_path": str(wav_path),
        "model_path": str(args.model),
        "frame_hop_s": 0.1,
        "classes": {idx: label for idx, label in enumerate(CLASS_LABELS)},
        "media_check": media_report,
        "seld": {
            "num_frame_detections": len(detections),
            "num_events": len(events),
            "activity_threshold": args.activity_threshold,
            "events": events,
        },
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

    if args.write_frame_jsonl:
        jsonl_path = output_dir / f"{stem}.frames.jsonl"
        with jsonl_path.open("w") as f:
            for det in detections:
                f.write(json.dumps(det.__dict__, ensure_ascii=False) + "\n")


def iter_audio_files(input_path: Path) -> list[Path]:
    suffixes = {".wav", ".opus", ".flac", ".ogg", ".m4a"}
    if input_path.is_file():
        return [input_path]
    return sorted(path for path in input_path.rglob("*") if path.is_file() and path.suffix.lower() in suffixes)


def main() -> int:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"model weights not found: {args.model}")

    repo_root = Path(__file__).resolve().parent
    baseline_dir = repo_root / "external" / "DCASE2024_seld_baseline"
    sys.path.insert(0, str(baseline_dir))
    import parameters

    params = parameters.get_params("3")
    params["quick_test"] = False
    params["modality"] = "audio"
    params["multi_accdoa"] = True
    params["batch_size"] = 1

    device = select_device(args.device)
    model = load_model(params, args.model, device)
    audio_files = iter_audio_files(args.input)
    if not audio_files:
        raise FileNotFoundError(f"no supported audio files found in {args.input}")

    for wav_path in audio_files:
        audio, fs, media_report = load_foa_audio(wav_path, params["fs"])
        features = extract_foa_features(audio, fs, params)
        features, norm_report = normalize_features(features, args.normalizer)
        media_report.update(norm_report)
        data, nb_label_frames = split_features(features, params)
        output = run_model(model, data, device)[:nb_label_frames]
        detections = decode_multi_accdoa(output, params, args.activity_threshold)
        tracks = assign_source_timelines(detections, args.association_angle_threshold, args.max_gap_frames)
        events = [
            track_to_event(track, params)
            for track in tracks
            if len(track.detections) >= args.min_event_frames
        ]
        valid_source_ids = {event["source_id"] for event in events}
        detections = [det for det in detections if det.source_id in valid_source_ids]
        write_outputs(wav_path, args.output_dir, detections, events, media_report, args)
        print(f"{wav_path.name}: {len(detections)} frame detections, {len(events)} timeline events")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
