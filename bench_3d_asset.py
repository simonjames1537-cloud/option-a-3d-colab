#!/usr/bin/env python3
"""Kaggle-first single-image-to-3D pipeline using the official TripoSR CLI."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path

TRIPOSR_URL = "https://github.com/VAST-AI-Research/TripoSR.git"
TRIPOSR_COMMIT = "107cefdc244c39106fa830359024f6a2f1c78871"
TORCHMCUBES_REQUIREMENT = (
    "git+https://github.com/tatsy/torchmcubes.git"
    "@a9ac95aa329957ba646e7bb057f825f5dfa77f38"
)
TORCHMCUBES_BUILD_REQUIREMENTS = (
    "scikit-build-core>=1.0",
    "pybind11>=2.10",
    "cmake>=3.24",
    "ninja",
)
COMPATIBLE_REQUIREMENT_OVERRIDES = {
    "pillow": "Pillow>=10.1,<14",
    "rembg": "rembg[cpu]",
    "trimesh": "trimesh>=4.4.0,<5",
    "xatlas": "xatlas>=0.0.9,<0.1",
    "moderngl": "moderngl>=5.10,<6",
}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEFAULT_CONFIG = {
    "job_id": "",
    "input_image": "",
    "model_id": "stabilityai/TripoSR",
    "model_path": "",
    "tripo_repo": "",
    "model_format": "glb",
    "mc_resolution": 256,
    "chunk_size": 8192,
    "remove_background": True,
    "foreground_ratio": 0.85,
    "render_turntable": False,
    "bake_texture": False,
    "texture_resolution": 1024,
    "install_dependencies": True,
    "require_cuda": True,
}
REQUIRED_MODULES = (
    "omegaconf",
    "PIL",
    "einops",
    "transformers",
    "trimesh",
    "rembg",
    "onnxruntime",
    "huggingface_hub",
    "imageio",
    "xatlas",
    "moderngl",
    "torchmcubes",
)
TRIMESH_NUMPY2_MINIMUM = (4, 4, 0)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def default_work_dir() -> Path:
    if Path("/kaggle/working").is_dir():
        return Path("/kaggle/working/option_a_3d_asset")
    return Path("outputs/3d_assets/option_a_3d_asset")


def load_config(config_path: str | None) -> dict:
    config = dict(DEFAULT_CONFIG)
    if config_path:
        path = Path(config_path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Config file not found: {path}")
        loaded = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(loaded, dict):
            raise ValueError("Config file must contain a JSON object.")
        config.update(loaded)
        input_value = str(config.get("input_image") or "").strip()
        if input_value and not Path(input_value).is_absolute():
            config["input_image"] = str((path.parent / input_value).resolve())
        for key in ("model_path", "tripo_repo"):
            value = str(config.get(key) or "").strip()
            if value and not Path(value).is_absolute():
                config[key] = str((path.parent / value).resolve())

    config["model_id"] = str(config.get("model_id") or DEFAULT_CONFIG["model_id"])
    config["model_path"] = str(config.get("model_path") or "").strip()
    config["tripo_repo"] = str(config.get("tripo_repo") or "").strip()
    config["model_format"] = str(config.get("model_format", "glb")).lower()
    config["mc_resolution"] = int(config.get("mc_resolution", 256))
    config["chunk_size"] = int(config.get("chunk_size", 8192))
    config["foreground_ratio"] = float(config.get("foreground_ratio", 0.85))
    config["texture_resolution"] = int(config.get("texture_resolution", 1024))
    for key in ("remove_background", "render_turntable", "bake_texture", "install_dependencies", "require_cuda"):
        config[key] = bool(config.get(key, DEFAULT_CONFIG[key]))

    if config["model_format"] not in {"glb", "obj"}:
        raise ValueError("model_format must be 'glb' or 'obj'.")
    if config["mc_resolution"] < 32 or config["mc_resolution"] > 512:
        raise ValueError("mc_resolution must be between 32 and 512.")
    if config["chunk_size"] < 0:
        raise ValueError("chunk_size must be 0 or greater.")
    if not 0.1 <= config["foreground_ratio"] <= 1.0:
        raise ValueError("foreground_ratio must be between 0.1 and 1.0.")
    if config["texture_resolution"] < 256 or config["texture_resolution"] > 4096:
        raise ValueError("texture_resolution must be between 256 and 4096.")
    if config.get("job_id"):
        config["job_id"] = str(config["job_id"]).strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", config["job_id"]):
            raise ValueError("job_id must be 1-80 letters, numbers, dots, underscores, or hyphens.")
    return config


def discover_input_image(configured_path: str) -> Path:
    configured_path = configured_path.strip()
    if configured_path:
        candidate = Path(configured_path).expanduser().resolve()
        if not candidate.is_file():
            raise ValueError(f"Input image not found: {candidate}")
        if candidate.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported input image extension: {candidate.suffix}")
        return candidate

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        candidates = sorted(
            path.resolve()
            for path in kaggle_input.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            sample = "\n".join(f"  - {path}" for path in candidates[:10])
            raise ValueError(
                f"Found {len(candidates)} images under /kaggle/input. "
                "Set input_image in job_config.json to choose one:\n" + sample
            )
    raise ValueError(
        "No input image selected. Attach an image dataset in Kaggle and set "
        "input_image in job_config.json, or attach exactly one image for auto-discovery."
    )


def inspect_image(path: Path) -> dict:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to validate the input image.") from exc
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return {
                "format": image.format,
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
            }
    except Exception as exc:
        raise ValueError(f"Cannot read input image {path}: {exc}") from exc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_logged(command: list[str], log_path: Path, cwd: Path | None = None) -> int:
    print("[3D] " + " ".join(command), flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(command) + "\n")
        process = subprocess.Popen(
            command,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return_code = process.wait()
        log.write(f"\n[exit_code] {return_code}\n")
    return return_code


def ensure_triposr_repo(repo_path: Path, log_path: Path) -> None:
    created = not repo_path.exists()
    if created:
        repo_path.parent.mkdir(parents=True, exist_ok=True)
        if run_logged(["git", "clone", "--no-checkout", TRIPOSR_URL, str(repo_path)], log_path):
            raise RuntimeError("Could not clone the official TripoSR repository; see run.log.")

    if not (repo_path / ".git").is_dir():
        raise RuntimeError(f"TripoSR path exists but is not a Git checkout: {repo_path}")

    if created:
        if run_logged(
            ["git", "-C", str(repo_path), "fetch", "--depth", "1", "origin", TRIPOSR_COMMIT],
            log_path,
        ):
            raise RuntimeError("Could not fetch the pinned TripoSR revision; see run.log.")
        if run_logged(
            ["git", "-C", str(repo_path), "checkout", "--detach", TRIPOSR_COMMIT],
            log_path,
        ):
            raise RuntimeError("Could not check out the pinned TripoSR revision; see run.log.")
    else:
        current = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if current.returncode or current.stdout.strip() != TRIPOSR_COMMIT:
            raise RuntimeError(
                f"Existing TripoSR checkout is not the pinned revision {TRIPOSR_COMMIT}. "
                "Choose a fresh tripo_repo path rather than changing an existing checkout."
            )
    if not (repo_path / "run.py").is_file() or not (repo_path / "requirements.txt").is_file():
        raise RuntimeError(f"Pinned TripoSR checkout is missing run.py or requirements.txt: {repo_path}")


def install_dependencies(repo_path: Path, work_dir: Path, log_path: Path) -> None:
    def dependency_issues() -> list[str]:
        issues = [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]
        if "trimesh" not in issues:
            try:
                installed = package_version("trimesh")
                parsed_version = re.match(r"^(\d+)\.(\d+)\.(\d+)", installed)
                version_tuple = (
                    tuple(int(part) for part in parsed_version.groups())
                    if parsed_version
                    else None
                )
                if (
                    version_tuple is None
                    or not TRIMESH_NUMPY2_MINIMUM <= version_tuple < (5, 0, 0)
                ):
                    issues.append(f"Trimesh {installed} needs a NumPy-compatible 4.x release")
            except PackageNotFoundError:
                issues.append("Trimesh package metadata unavailable")
        return issues

    issues = dependency_issues()
    if not issues:
        print("[3D] TripoSR Python dependencies already available.", flush=True)
        return

    requirements = []
    for line in (repo_path / "requirements.txt").read_text(encoding="utf-8").splitlines():
        requirement = line.strip()
        if (
            not requirement
            or requirement.lstrip().startswith("#")
            or requirement.lower().startswith("gradio")
            or "torchmcubes" in requirement.lower()
        ):
            continue
        package_name = requirement.split("[", 1)[0].split("=", 1)[0].strip().lower()
        requirements.append(COMPATIBLE_REQUIREMENT_OVERRIDES.get(package_name, requirement))

    requirements_path = work_dir / "requirements_used.txt"
    requirements_path.write_text("\n".join(requirements) + "\n", encoding="utf-8")
    print(
        f"[3D] Dependency issues: {', '.join(issues)}; installing standard runtime requirements "
        "and building torchmcubes against the active PyTorch environment.",
        flush=True,
    )

    def install_logged(arguments: list[str], description: str) -> None:
        return_code = run_logged([sys.executable, "-m", "pip", "install", *arguments], log_path)
        if return_code:
            installer_output = (
                log_path.read_text(encoding="utf-8", errors="replace")[-6000:]
                if log_path.is_file()
                else "(No installer log was written.)"
            )
            raise RuntimeError(
                f"{description} failed with exit code {return_code}.\n"
                f"Last installer output:\n{installer_output}"
            )

    if requirements:
        install_logged(["-r", str(requirements_path)], "Installing TripoSR runtime requirements")

    if importlib.util.find_spec("torchmcubes") is None:
        install_logged(
            list(TORCHMCUBES_BUILD_REQUIREMENTS),
            "Installing torchmcubes build requirements",
        )
        install_logged(
            ["--no-build-isolation", TORCHMCUBES_REQUIREMENT],
            "Building torchmcubes against the active PyTorch environment",
        )

    issues_after = dependency_issues()
    if issues_after:
        raise RuntimeError("Dependency checks still failing after install: " + ", ".join(issues_after))


def torch_info() -> dict:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is missing. Use a notebook environment with PyTorch installed.") from exc
    info = {
        "torch": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "device": "cpu",
    }
    if torch.cuda.is_available():
        info.update(
            device="cuda:0",
            gpu_name=torch.cuda.get_device_name(0),
            gpu_count=torch.cuda.device_count(),
            vram_total_bytes=torch.cuda.get_device_properties(0).total_memory,
        )
    return info


def parse_stage_timings(log_path: Path) -> dict:
    timing_pattern = re.compile(
        r"(?P<stage>Initializing model|Processing images|Running model|Rendering|"
        r"Extracting mesh|Baking texture|Exporting mesh(?: and texture)?) finished in "
        r"(?P<milliseconds>[0-9.]+)ms\."
    )
    timings = {}
    if not log_path.is_file():
        return timings
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = timing_pattern.search(line)
        if match:
            timings[match.group("stage").lower().replace(" ", "_")] = round(
                float(match.group("milliseconds")) / 1000, 4
            )
    return timings


def sampled_peak_vram(telemetry_path: Path) -> float | None:
    peak = None
    if not telemetry_path.is_file():
        return peak
    for line in telemetry_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        for gpu in record.get("gpus", []):
            used = gpu.get("mem_used_mb")
            if isinstance(used, (int, float)):
                peak = max(peak or 0, float(used))
    return peak


def start_telemetry(path: Path):
    module_dir = Path(__file__).resolve().parent
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    try:
        import kaggle_telemetry
    except ImportError as exc:
        print(f"[3D] Telemetry helper unavailable; continuing without it: {exc}", flush=True)
        return None
    return kaggle_telemetry.start_telemetry(
        interval=2,
        out_path=str(path),
        to_stdout=True,
    )


def build_command(config: dict, input_path: Path, output_dir: Path, repo_path: Path) -> list[str]:
    model_source = config["model_path"] or config["model_id"]
    command = [
        sys.executable,
        str(repo_path / "run.py"),
        str(input_path),
        "--output-dir",
        str(output_dir),
        "--pretrained-model-name-or-path",
        model_source,
        "--model-save-format",
        config["model_format"],
        "--mc-resolution",
        str(config["mc_resolution"]),
        "--chunk-size",
        str(config["chunk_size"]),
        "--foreground-ratio",
        str(config["foreground_ratio"]),
    ]
    if not config["remove_background"]:
        command.append("--no-remove-bg")
    if config["render_turntable"]:
        command.append("--render")
    if config["bake_texture"]:
        command.extend(["--bake-texture", "--texture-resolution", str(config["texture_resolution"])])
    return command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kaggle TripoSR image-to-3D asset pipeline")
    parser.add_argument("--config", default="", help="Optional JSON config file.")
    parser.add_argument("--input-image", default=None, help="Input image; otherwise auto-detect one image under /kaggle/input.")
    parser.add_argument("--work", default="", help="Output directory (default: /kaggle/working/option_a_3d_asset).")
    parser.add_argument("--tripo-repo", default="", help="TripoSR checkout directory.")
    parser.add_argument("--model-id", default=None, help="Hugging Face model ID.")
    parser.add_argument("--model-path", default=None, help="Attached local model directory, if using Kaggle model inputs.")
    parser.add_argument("--mc-resolution", type=int, default=None, help="Marching cubes resolution (32-512).")
    parser.add_argument("--chunk-size", type=int, default=None, help="Renderer chunk size; lower values reduce VRAM.")
    parser.add_argument("--model-format", choices=("glb", "obj"), default=None)
    parser.add_argument("--render", action="store_true", default=None, help="Also write TripoSR's rendered turntable preview.")
    parser.add_argument("--no-render", action="store_false", dest="render", default=None, help="Disable the turntable preview.")
    parser.add_argument("--no-remove-bg", action="store_true", default=None, help="Use the input image without rembg preprocessing.")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow inference on CPU if CUDA is unavailable.")
    parser.add_argument("--validate-only", action="store_true", help="Validate config and input without cloning or running TripoSR.")
    parser.add_argument("--no-install-dependencies", action="store_true", help="Do not install missing upstream requirements.")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    work_root = Path(args.work).expanduser().resolve() if args.work else default_work_dir().resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    work_dir = work_root
    log_path = work_dir / "run.log"
    result_path = work_dir / "results.json"
    telemetry_path = work_dir / "telemetry.jsonl"

    result = {
        "test": "option-a-3d-asset",
        "pipeline": "single-image -> TripoSR -> GLB/OBJ",
        "status": "running",
        "started_at": now_iso(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "upstream": {"repository": TRIPOSR_URL, "commit": TRIPOSR_COMMIT},
        "dependency_pins": {"torchmcubes": TORCHMCUBES_REQUIREMENT},
    }
    telemetry = None
    try:
        config_path = args.config or (str(Path(__file__).resolve().parent / "job_config.json")
                                      if (Path(__file__).resolve().parent / "job_config.json").is_file()
                                      else "")
        config = load_config(config_path or None)
        overrides = {
            "input_image": args.input_image,
            "tripo_repo": args.tripo_repo or None,
            "model_id": args.model_id,
            "model_path": args.model_path,
            "mc_resolution": args.mc_resolution,
            "chunk_size": args.chunk_size,
            "model_format": args.model_format,
            "render_turntable": args.render,
            "remove_background": False if args.no_remove_bg else None,
            "install_dependencies": False if args.no_install_dependencies else None,
            "require_cuda": False if args.allow_cpu else None,
        }
        config.update({key: value for key, value in overrides.items() if value is not None})
        input_path = discover_input_image(str(config.get("input_image") or ""))
        image_info = inspect_image(input_path)

        config["job_id"] = str(config.get("job_id") or datetime.now().strftime("3d-asset-%Y%m%d-%H%M%S-%f"))
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", config["job_id"]):
            raise ValueError("job_id must be 1-80 letters, numbers, dots, underscores, or hyphens.")
        run_dir = work_root / config["job_id"]
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise ValueError(
                f"Output already exists for job_id {config['job_id']!r}; "
                "use a unique job_id or leave it blank for an automatic one."
            ) from exc
        work_dir = run_dir
        log_path = work_dir / "run.log"
        result_path = work_dir / "results.json"
        telemetry_path = work_dir / "telemetry.jsonl"
        input_copy = work_dir / f"input{input_path.suffix.lower()}"
        shutil.copy2(input_path, input_copy)
        config["resolved_input_image"] = str(input_path)
        config["input_image_copy"] = str(input_copy)
        config["input_sha256"] = sha256_file(input_path)
        config["input_image_info"] = image_info
        config["work_dir"] = str(work_dir)
        result.update(
            job_id=config["job_id"],
            config=config,
            input_image=str(input_path),
            input_image_copy=str(input_copy),
            input_sha256=config["input_sha256"],
            input_image_info=image_info,
            model_id=config["model_id"],
            model_path=config["model_path"] or None,
            model_format=config["model_format"],
        )
        write_json(result_path, result)

        if args.validate_only:
            result.update(status="ready", message="Configuration and input image are valid; inference was not run.")
            return_code = 0
        else:
            result["torch_info"] = torch_info()
            if config["require_cuda"] and not result["torch_info"]["cuda_available"]:
                raise RuntimeError(
                    "CUDA GPU is unavailable. Enable a CUDA GPU runtime, or pass --allow-cpu for a slow CPU run."
                )
            telemetry = start_telemetry(telemetry_path)

            repo_path = Path(config["tripo_repo"] or work_root / "TripoSR").expanduser().resolve()
            result["tripo_repo"] = str(repo_path)
            ensure_triposr_repo(repo_path, log_path)
            config["resolved_tripo_repo"] = str(repo_path)

            if config["install_dependencies"]:
                install_dependencies(repo_path, work_dir, log_path)

            model_source = config["model_path"]
            if model_source and not Path(model_source).expanduser().exists():
                raise ValueError(f"Configured local model path does not exist: {model_source}")

            triposr_output = work_dir / "triposr_output"
            (triposr_output / "0").mkdir(parents=True, exist_ok=True)
            command = build_command(config, input_path, triposr_output, repo_path)
            return_code = run_logged(command, log_path)
            if return_code:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                raise RuntimeError(f"TripoSR exited with code {return_code}. Last log output:\n{tail}")

            mesh_path = triposr_output / "0" / f"mesh.{config['model_format']}"
            if not mesh_path.is_file() or mesh_path.stat().st_size == 0:
                raise RuntimeError(f"TripoSR exited successfully but mesh output is missing or empty: {mesh_path}")

            outputs = {
                "mesh": {
                    "path": str(mesh_path),
                    "size_bytes": mesh_path.stat().st_size,
                }
            }
            processed_input = triposr_output / "0" / "input.png"
            if processed_input.is_file():
                outputs["processed_input"] = {
                    "path": str(processed_input),
                    "size_bytes": processed_input.stat().st_size,
                }
            render_path = triposr_output / "0" / "render.mp4"
            if render_path.is_file():
                outputs["turntable"] = {
                    "path": str(render_path),
                    "size_bytes": render_path.stat().st_size,
                }

            result.update(
                status="ok",
                outputs=outputs,
                model_source=config["model_path"] or config["model_id"],
                model_load_and_inference_timings_s=parse_stage_timings(log_path),
                total_time_s=round(time.perf_counter() - started, 3),
            )
            result["sampled_peak_gpu_memory_mb"] = sampled_peak_vram(telemetry_path)
            result["gpu_memory_note"] = (
                "Peak GPU memory is sampled from nvidia-smi every 2 seconds and may miss brief peaks."
                if result["sampled_peak_gpu_memory_mb"] is not None
                else "No GPU memory samples were recorded."
            )
            return_code = 0
    except Exception as exc:
        result.update(
            status="error",
            error=str(exc),
            traceback=traceback.format_exc()[-5000:],
        )
        print(f"[3D] ERROR: {exc}", file=sys.stderr, flush=True)
        return_code = 1
    finally:
        if telemetry is not None:
            telemetry.stop()
        result["finished_at"] = now_iso()
        result["total_time_s"] = round(time.perf_counter() - started, 3)
        result["run_log_file"] = str(log_path) if log_path.is_file() else None
        result["telemetry_file"] = str(telemetry_path) if telemetry_path.is_file() else None
        write_json(result_path, result)
        metadata = {
            "job_id": result.get("job_id"),
            "status": result.get("status"),
            "input_image": result.get("input_image"),
            "input_sha256": result.get("input_sha256"),
            "model_source": result.get("model_source") or result.get("model_id"),
            "upstream": result["upstream"],
            "config": result.get("config"),
            "dependency_pins": result.get("dependency_pins"),
            "outputs": result.get("outputs", {}),
            "run_log_file": result.get("run_log_file"),
            "timings_s": result.get("model_load_and_inference_timings_s", {}),
            "total_time_s": result["total_time_s"],
            "torch_info": result.get("torch_info"),
        }
        write_json(work_dir / "meta.json", metadata)
        print(f"[3D] status={result['status']} | results={result_path}", flush=True)
        print(f"[3D] metadata={work_dir / 'meta.json'}", flush=True)

    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
