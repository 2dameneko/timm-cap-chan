# timm-cap-chan 🏷️

<div align="center">
    <img src="https://count.getloli.com/get/@timm-cap-chan?theme=asoul&padding=4" alt="Visitor count"><br>
</div>

Batch image tagger for anime/illustration datasets using local [animetimm](https://huggingface.co/animetimm) models.
Runs multiple taggers sequentially to save VRAM, merges and deduplicates their outputs, then writes a `.txt` sidecar file per image — ready for use in training pipelines like [kohya-ss](https://github.com/kohya-ss/sd-scripts).

---

## Features

- **Multi-model tagging** — run as many taggers as you like; results are unioned and sorted alphabetically
- **Sequential loading** — each model is loaded, used, then unloaded before the next one, keeping VRAM usage low
- **CUDA auto-detection** — uses GPU automatically if available, falls back to CPU
- **Skip already-tagged** — reruns are safe; existing `.txt` files are skipped
- **Prepend tags** — inject fixed tags (e.g. `your_lora_activation_tag`) at the front of every output
- **Underscore → space** — model tag output is normalised to spaces (`blue_eyes` → `blue eyes`) while prepended tags are written as-is

---

## Installation

```bash
pip install -r requirements.txt
```

> **Note:** For best performance install PyTorch with CUDA support first, using the official command from [pytorch.org](https://pytorch.org/get-started/locally/), before running the above.

---

## Model Setup

Download your models from HuggingFace and place each one in its own subfolder under `./models/`:

```
models/
  eva02_large_patch14_448.dbv4-full/
    config.json
    preprocess.json
    selected_tags.csv
    model.safetensors
  convnextv2_huge.dbv4-full/
    config.json
    preprocess.json
    selected_tags.csv
    model.safetensors
```

Each folder must contain:

| File | Purpose |
|---|---|
| `config.json` | Architecture name (`architecture`) and `num_classes` |
| `preprocess.json` | Image transform pipeline |
| `selected_tags.csv` | Tag names and per-tag thresholds (`name`, `best_threshold`) |
| `*.safetensors` / `*.bin` | Model weights |

### Recommended models

| Folder name | HuggingFace repo |
|---|---|
| `eva02_large_patch14_448.dbv4-full` | [animetimm/eva02_large_patch14_448.dbv4-full](https://huggingface.co/animetimm/eva02_large_patch14_448.dbv4-full) |
| `convnextv2_huge.dbv4-full` | [animetimm/convnextv2_huge.dbv4-full](https://huggingface.co/animetimm/convnextv2_huge.dbv4-full) |

---

## Usage

```bash
python timm-cap-chan.py <input_dir> [options]
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `input_dir` | *(required)* | Folder containing images to tag |
| `--models_dir` | `./models` | Root folder containing model subfolders |
| `--models` | *(all in registry)* | Override which model subfolders to use |
| `--output_dir` | same as `input_dir` | Where to write `.txt` sidecar files |
| `--prepend_tags` | *(empty)* | Comma-separated tags prepended to every output |

### Examples

**Basic run:**
```bash
python timm-cap-chan.py /data/my_images
```

**Custom model directory and prepended tags:**
```bash
python timm-cap-chan.py /data/my_images \
    --models_dir /mnt/models \
    --output_dir /data/captions \
    --prepend_tags "your_lora_activation_tag"
```

**Use only one specific model:**
```bash
python timm-cap-chan.py /data/my_images \
    --models eva02_large_patch14_448.dbv4-full
```

---

## Adding a New Model

1. Download the model files into `models/<your-model-name>/`
2. Add `"<your-model-name>"` to `MODEL_REGISTRY` at the top of `batch_tagger.py`

That's it — no other changes needed.

---

## Output Format

Each image gets a `.txt` file with the same stem name:

```
image_001.jpg  →  image_001.txt
```

Contents are comma-separated tags on a single line:

```
1girl, solo, blue eyes, long hair, white dress, outdoors, sunlight
```

---

## License

MIT