import json
import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from imgutils.data import load_image
from imgutils.preprocess import create_torchvision_transforms
from timm import create_model
from timm.models import load_checkpoint

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
MODEL_REGISTRY = [
    "eva02_large_patch14_448.dbv4-full",
    "convnextv2_huge.dbv4-full",
]


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  Device: CUDA — {name} ({vram:.1f} GB VRAM)")
    else:
        dev = torch.device("cpu")
        print("  Device: CPU (no CUDA detected)")
    return dev


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_dir: Path, device: torch.device):
    """Load model, preprocessor and tag list from a local folder."""
    config_path     = model_dir / "config.json"
    preprocess_path = model_dir / "preprocess.json"
    tags_path       = model_dir / "selected_tags.csv"

    for p in (config_path, preprocess_path, tags_path):
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    with open(config_path, "r") as f:
        cfg = json.load(f)
    arch = cfg.get("architecture") or cfg.get("model_type")
    if not arch:
        raise ValueError(f"Cannot determine architecture from {config_path}")
    num_classes = cfg.get("num_classes", 0)

    weights_path = (
        next(model_dir.glob("*.safetensors"), None)
        or next(model_dir.glob("*.bin"), None)
        or next(model_dir.glob("pytorch_model*.bin"), None)
    )
    if weights_path is None:
        raise FileNotFoundError(f"No weight file found in {model_dir}")

    model = create_model(arch, pretrained=False, num_classes=num_classes)
    load_checkpoint(model, str(weights_path))
    model.eval()
    model.to(device)

    with open(preprocess_path, "r") as f:
        preprocessor = create_torchvision_transforms(json.load(f)["test"])

    df_tags = pd.read_csv(tags_path, keep_default_na=False)

    return model, preprocessor, df_tags


def unload_model(model):
    """Move model off GPU and free VRAM."""
    model.cpu()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict_tags(image_path: Path, model, preprocessor, df_tags, device: torch.device) -> set:
    image  = load_image(str(image_path))
    input_ = preprocessor(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output     = model(input_)
        prediction = torch.sigmoid(output)[0].cpu()

    mask = prediction.numpy() >= df_tags["best_threshold"].to_numpy()
    return set(df_tags["name"][mask].tolist())


# ---------------------------------------------------------------------------
# Core processing – one model at a time
# ---------------------------------------------------------------------------

def run_all_models(to_process: list, model_names: list, models_dir: Path,
                   device: torch.device) -> dict:
    """
    For each model: load → tag all images → unload.
    Returns a dict: image_path -> set of tags.
    """
    results: dict[Path, set] = {img_path: set() for img_path, _ in to_process}

    for name in model_names:
        model_dir = models_dir / name
        if not model_dir.is_dir():
            print(f"  [SKIP] Folder not found: {model_dir}")
            continue

        print(f"\n  Loading: {name}")
        try:
            model, preprocessor, df_tags = load_model(model_dir, device)
        except Exception as e:
            print(f"  [FAIL]  {name}: {e}")
            continue
        print(f"  [OK]    {name} — running on {len(to_process)} images…")

        for img_path, _ in to_process:
            try:
                results[img_path] |= predict_tags(img_path, model, preprocessor, df_tags, device)
            except Exception as e:
                print(f"\n  [{name}] Error on {img_path.name}: {e}")

        print(f"  Unloading: {name}")
        unload_model(model)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Batch image tagging with multiple local models"
    )
    parser.add_argument("input_dir", help="Directory containing images")
    parser.add_argument(
        "--models_dir",
        default="./models",
        help="Root directory that contains model subfolders (default: ./models)",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=MODEL_REGISTRY,
        metavar="FOLDER_NAME",
        help=(
            "Model subfolder names inside --models_dir to use "
            "(default: all entries in MODEL_REGISTRY)"
        ),
    )
    parser.add_argument(
        "--output_dir",
        help="Directory for .txt output files (default: same as input_dir)",
    )
    parser.add_argument(
        "--prepend_tags",
        default="",
        help='Comma-separated tags to prepend to every output, e.g. "1girl, solo"',
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip images whose .txt files already exist (ignore them entirely)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir or args.input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path(args.models_dir)

    prepend: list = (
        [t.strip() for t in args.prepend_tags.split(",") if t.strip()]
        if args.prepend_tags
        else []
    )
    prepend_set = set(prepend)

    supported_exts = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")
    image_paths = []
    for ext in supported_exts:
        image_paths.extend(Path(args.input_dir).glob(ext))

    # Build the work list ------------------------------------------------
    to_process = [
        (img, output_dir / f"{img.stem}.txt")
        for img in sorted(image_paths)
    ]

    if args.skip_existing:
        to_process = [
            (img, out) for img, out in to_process if not out.exists()
        ]

    total = len(to_process)

    # Read existing .txt content BEFORE we overwrite anything ------------
    existing_captions: dict[Path, str] = {}
    has_existing = 0
    for img_path, out_path in to_process:
        if out_path.exists():
            content = out_path.read_text(encoding="utf-8").strip()
            if content:
                existing_captions[img_path] = content
                has_existing += 1

    print("=" * 80)
    print(f"Images to process : {total}")
    print(f"  with existing .txt : {has_existing}")
    print(f"Input directory   : {args.input_dir}")
    print(f"Output directory  : {output_dir}")
    print(f"Models directory  : {models_dir}")
    print(f"Prepended tags    : {', '.join(prepend) or '(none)'}")
    print(f"Models requested  : {len(args.models)}")
    for m in args.models:
        print(f"  * {m}")
    print("=" * 80)

    if total == 0:
        print("Nothing to do.")
        return

    device = get_device()

    start_time = time.time()

    # Run each model sequentially over all images
    all_tags = run_all_models(to_process, args.models, models_dir, device)

    # Write outputs ------------------------------------------------------
    #   Format:  <prepend_tags>, <existing caption/text>, <model tags>
    # -------------------------------------------------------------------- 
    print(f"\nWriting tag files…")
    successful = 0
    for img_path, out_path in to_process:
        tags = sorted(all_tags.get(img_path, set()))
        model_tags = [t.replace("_", " ") for t in tags if t not in prepend_set]
        existing   = existing_captions.get(img_path, "")

        # Assemble the three sections, skipping empty ones
        parts: list[str] = []
        if prepend:
            parts.append(", ".join(prepend))
        if existing:
            parts.append(existing)
        if model_tags:
            parts.append(", ".join(model_tags))

        if not parts:
            continue

        final_text = ", ".join(parts)

        try:
            out_path.write_text(final_text, encoding="utf-8")
            successful += 1
        except OSError as e:
            print(f"Failed to write {out_path}: {e}")

    total_time = time.time() - start_time
    print(f"\n{'=' * 36} SUMMARY {'=' * 35}")
    print(f"Total processed    : {total}")
    print(f"  had existing .txt: {has_existing}")
    print(f"Successful         : {successful}")
    print(f"Total time         : {int(total_time//60)}m{int(total_time%60):02d}s")
    if to_process:
        print(f"Average time/image : {total_time / total:.1f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
