<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/cotac-logo-dark.svg">
    <img src="assets/cotac-logo-light.svg" width="240" alt="CoTAC">
  </picture>
</div>

<div align="center">
  <h1>Codec-Prior-Guided Token Triage and Compression<br>for Streaming Video Understanding</h1>
</div>

<div align="center">

**Yinghao Zeng**, **Qianyu Wang**, **Yuanchao Bai**<sup>&ast;</sup>, **Junjun Jiang**, **Xianming Liu**

</div>

<div align="center">
<p>
  <a href="https://arxiv.org/abs/2612.05248"><img src="https://img.shields.io/badge/arXiv-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="#updates"><img src="https://img.shields.io/badge/Updates-D97706?style=for-the-badge&logo=rss&logoColor=white" alt="Updates"></a>
  <a href="#core-design"><img src="https://img.shields.io/badge/Core_Design-2563EB?style=for-the-badge&logo=databricks&logoColor=white" alt="Core Design"></a>
  <a href="#visualizations"><img src="https://img.shields.io/badge/Visualizations-7C3AED?style=for-the-badge&logo=youtube&logoColor=white" alt="Visualizations"></a>
  <a href="#setup"><img src="https://img.shields.io/badge/Setup-0D9488?style=for-the-badge&logo=gnubash&logoColor=white" alt="Setup"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Quick_Start-EA580C?style=for-the-badge&logo=lightning&logoColor=white" alt="Quick Start"></a>
  <a href="#code-map"><img src="https://img.shields.io/badge/Code_Map-16A34A?style=for-the-badge&logo=github&logoColor=white" alt="Code Map"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Citation-475569?style=for-the-badge&logo=googlescholar&logoColor=white" alt="Citation"></a>
</p>
</div>

<div align="center">
  <img src="assets/framework.png" width="75%" alt="CoTAC Framework Overview">
</div>

---

<a id="updates"></a>

## 📢 Updates

- **`2026.12.01`** 🎉 **CoTAC** has been accepted to **AAAI 2027 Main**!
- **`2026.12.04`** 📄 **CoTAC** is available on [arXiv](https://arxiv.org/abs/2612.05248).
- **`2026.12.04`** ✨ Code released!

---

<a id="core-design"></a>

## 🧭 Core Design

Conventional streaming MLLMs sample frames uniformly and prune tokens only *after* visual encoding and prefill. **CoTAC** turns native video-codec priors (frame types, packet bit counts, and macroblock motion vectors) into zero-training runtime signals across three stages:

<table>
  <tr>
    <td width="33.3%" valign="top">
      <p align="center">
        <img src="assets/stage1.svg" height="40" alt="Stage 1: When to Sample"><br>
        <b>⏱️ Bit-Triggered Sampling</b>
      </p>
      <p>Keeps all <b>I-frames</b> as full scene anchors while triggering <b>P-frames</b> causally via an online <i>bit pool</i> &amp; <i>credit budget</i> — dense during motion bursts, sparse in static scenes.</p>
    </td>
    <td width="33.3%" valign="top">
      <p align="center">
        <img src="assets/stage2.svg" height="40" alt="Stage 2: What to Retain"><br>
        <b>🎯 Motion-Guided Triage</b>
      </p>
      <p>Combines texture foreground gating with macroblock MVs to split P-frames into <b>🟥 Dynamic</b>, <b>🟦 Static Details</b>, and <b>⬜ Background</b>.</p>
    </td>
    <td width="33.3%" valign="top">
      <p align="center">
        <img src="assets/stage3.svg" height="40" alt="Stage 3: How Long to Keep"><br>
        <b>🧠 Bounded KV Cache</b>
      </p>
      <p>Prunes static redundancy (graph centrality) and dynamic trajectories (detour cost) under <code>‖KV‖ ≤ M</code>, with <b>1D RoPE</b> (LLaVA) &amp; <b>3D M-RoPE</b> (Qwen3-VL) compaction.</p>
    </td>
  </tr>
</table>

---

<a id="visualizations"></a>

## 🎬 Visualizations

<div align="center">
  <img src="assets/qualitative.jpg" width="68%" alt="Qualitative visualization of codec-guided token triage">
  <br>
  <p>
    <img src="https://img.shields.io/badge/🟥_Dynamic-Moving_Entities-EF4444?style=flat-square" alt="Dynamic">
    &nbsp;
    <img src="https://img.shields.io/badge/🟦_Static_Details-Informative_Regions-3B82F6?style=flat-square" alt="Static Details">
  </p>
</div>

---

<a id="setup"></a>

## ⚙️ Setup &amp; Preparation

**LLaVA-OneVision-7B** (`transformers==4.53.3`) and **Qwen3-VL-8B** (`transformers==4.57.6`) require different `transformers` versions, so we recommend two isolated Conda environments.

> [!NOTE]
> **Hardware Prerequisite:** Codec prior extraction uses NVIDIA NVDEC via `PyNvVideoCodec` and requires an NVIDIA GPU with hardware video decoding (H.264/HEVC) plus `ffmpeg` / `ffprobe` on `PATH`.

### 1️⃣ Clone &amp; Create Environments

```bash
git clone https://github.com/Yinghao-Pro/CoTAC.git
cd CoTAC
```

<table>
<tr>
<th width="50%"><img src="assets/icon-llava.svg" width="20" height="20" align="absmiddle" alt="LLaVA" />&nbsp; LLaVA-OneVision-7B (<code>cotac-llava</code>)</th>
<th width="50%"><img src="assets/icon-qwen.svg" width="20" height="20" align="absmiddle" alt="Qwen3-VL" />&nbsp; Qwen3-VL-8B (<code>cotac-qwen3</code>)</th>
</tr>
<tr>
<td valign="top">

```bash
conda create -n cotac-llava python=3.10 -y
conda activate cotac-llava

# PyTorch matching your CUDA toolkit (e.g. cu124)
pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements_llava.txt

# Clone LLaVA-NeXT into the repository root
git clone https://github.com/LLaVA-VL/LLaVA-NeXT.git
pip install --no-deps -e ./LLaVA-NeXT
```

</td>
<td valign="top">

```bash
conda create -n cotac-qwen3 python=3.10 -y
conda activate cotac-qwen3

# PyTorch matching your CUDA toolkit (e.g. cu128)
pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements_qwen3.txt
```

</td>
</tr>
</table>

### 2️⃣ Prepare Models &amp; Datasets

**Checkpoints** — download into a shared models directory (default `../models`, or set `COTAC_MODELS_DIR` in `config.sh`):

| Model Key | Expected Folder | HuggingFace Checkpoint |
|:---:|:---|:---|
| `llava_ov_7b` | `llava-onevision-qwen2-7b-ov` | [lmms-lab/llava-onevision-qwen2-7b-ov](https://huggingface.co/lmms-lab/llava-onevision-qwen2-7b-ov) |
| `qwen3_vl_8b` | `Qwen3-VL-8B-Instruct` | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |

**Datasets** — lightweight annotation files for all 5 benchmarks are **bundled** under `data/`. Download the raw videos and place (or symlink) them into `data/<dataset>/videos/`:

| Benchmark | Mode | Video Directory | Official Source |
|:---|:---:|:---|:---:|
| **StreamingBench** | Streaming | `data/streamingbench/videos/` | [StreamingBench](https://huggingface.co/datasets/mjuicem/StreamingBench) |
| **OVO-Bench** | Streaming | `data/ovobench/videos/` | [OVO-Bench](https://huggingface.co/datasets/JoeLeelyf/OVO-Bench) |
| **Video-MME** | Offline | `data/videomme/videos/` | [Video-MME](https://huggingface.co/datasets/lmms-lab/Video-MME) |
| **EgoSchema** | Offline | `data/egoschema/videos/` | [EgoSchema](https://huggingface.co/datasets/lmms-lab/egoschema) |
| **MVBench** | Offline | `data/mvbench/videos/` | [MVBench](https://huggingface.co/datasets/OpenGVLab/MVBench) |

**Configure paths** in `config.sh` (or override inline):

```bash
export COTAC_MODELS_DIR=/path/to/models
export COTAC_PYTHON_LLAVA=/path/to/conda/envs/cotac-llava/bin/python
export COTAC_PYTHON_QWEN3=/path/to/conda/envs/cotac-qwen3/bin/python
```

---

<a id="quick-start"></a>

## ⚡ Quick Start

Use the root **`Makefile`** for clean single-line commands (`make help` lists all targets), or call `scripts/*.sh` directly.

### 🎞️ Extract Codec Priors

```bash
make priors DATASET=streamingbench GPU=0,1,2,3 WORKERS=8
make priors DATASET=videomme SUBSET=short GPU=0,1 WORKERS=4
make priors DATASET=ovobench GPU=0,1 WORKERS=4
```

> [!TIP]
> Skip pre-extraction by passing `COTAC_STREAMINGBENCH_READY=0` during evaluation — missing priors are extracted automatically on the fly in crash-isolated subprocesses.

### 🧪 Benchmark Evaluation

```bash
# LLaVA-OneVision-7B on StreamingBench (3 GPUs, 6K KV budget)
make eval-llava DATASET=streamingbench GPU=0,1,2 CHUNKS=3 KV_SIZE=6000

# Quick smoke test on Video-MME short (first 10 videos)
make eval-llava DATASET=videomme SUBSET=short LIMIT=10 GPU=0 CHUNKS=1

# Qwen3-VL-8B on Video-MME
make eval-qwen3 DATASET=videomme GPU=0,1 CHUNKS=2 KV_SIZE=6000

# Qwen3-VL-8B on OVO-Bench
make eval-qwen3 DATASET=ovobench GPU=0,1 CHUNKS=2 KV_SIZE=6000
```

### ⏱️ Efficiency Benchmarking

Measure synchronized **TTFT**, **TPOT**, encoding time, and **peak GPU memory** across increasing stream durations (`30s`–`600s`) on any local video and save results to `results/bench_efficiency.csv`:

```bash
make bench VIDEO=/path/to/your_video.mp4 GPU=0
```

---

<a id="code-map"></a>

## 🗂️ Reference &amp; Code Map

<details>
<summary><b>🎛️ Key Hyperparameters (<code>config.sh</code>)</b> — click to expand</summary>

| Variable | Default | Description |
|:---|:---:|:---|
| `KV_SIZE` / `COTAC_KV_TOTAL_BUDGET` | `6000` | Unified KV-cache token budget $M$ |
| `COTAC_N_I` / `COTAC_N_P` | `196` / `98` | Per-frame visual token budgets for I-frames and P-frames |
| `COTAC_DPC_BETA` | `0.8` | DPC background clustering threshold |
| `COTAC_KV_STATIC_MAX_KV` | `2` | Max static-memory tokens kept per co-located spatial slot |
| `COTAC_KV_STATIC_SIM` | `0.8` | Cosine similarity threshold for static spatial deduplication |
| `COTAC_KV_COLOCATED_RATIO` | `0.3` | Retention ratio $\rho$ per similarity connected component |
| `COTAC_FRAME_TAU` | `0.8` | Scene / sequence similarity threshold |
| `COTAC_ATTN_SELECT` | `1` | P-frame token ranking (`1`: ViT attention saliency, `0`: MV score) |
| `COTAC_QWEN3_ROPE_COMPACT` | `always` | Qwen3-VL 3D M-RoPE compaction mode (`always` / `threshold` / `off`) |

</details>

<details>
<summary><b>🗺️ Paper-to-Code Implementation Map</b> — click to expand</summary>

Comments beginning with `Paper correspondence` mark the principal equations and algorithmic blocks in source.

| Paper Component | Section | Implementation |
|:---|:---:|:---|
| Frame-bit statistics &amp; information pool | Sec. 3.2 | `pruning/bits_trigger.py::scan_bits_triggers_arrays` |
| Credit account &amp; I/P-frame triggering | Sec. 3.2 | `pruning/bits_trigger.py`; `pruning/vision_task.py::_scan_bits` |
| Texture foreground gating &amp; MV classification | Sec. 3.3 | `pruning/quadrant.py::felz_quadrant_snapshot` |
| Dynamic / static / background token triage | Sec. 3.3 | `pruning/vision_task.py::_p_attribute_maps`; `_encode_p_quadrant` |
| Deterministic DPC background compression | Sec. 3.3 | `pruning/vision_task.py::_dpc_ctr_merge`; `_dpc_find_centers` |
| Static-memory admission &amp; component pruning | Sec. 3.4 | `kv_cache/p_frame_handler.py`; `kv_cache/subject_ops.py::_plan_scene` |
| Dynamic pose sequences &amp; detour-cost pruning | Sec. 3.4 | `kv_cache/subject_ops.py::assign_sequence`; `_desc_detour`; `_plan_dynamic_sequences` |
| Unified KV-budget controller | Sec. 3.4 | `kv_cache/manager.py::KVCacheManager`; `execute_redesign_compression` |
| KV compaction &amp; 1D / 3D M-RoPE correction | Sec. 3.4 | `kv_cache/kv_ops.py::_compact_kv`; `kv_cache/rope_utils.py`; `kv_cache/qwen3_reindex_3d.py`; `model/qwen3_vl_cotac.py::_cotac_compact_kv` |

</details>

<details>
<summary><b>📁 Repository Structure</b> — click to expand</summary>

```text
CoTAC/
├── Makefile                    # Quick commands (make priors / eval-llava / eval-qwen3 / bench)
├── config.sh                   # Central paths, hardware knobs, and algorithm defaults
├── cotac_paths.py              # Portable path resolution
├── assets/                     # Dual-theme logos & paper figures (cotac-logo-*.svg, framework.png, qualitative.jpg)
├── pruning/                    # Codec-guided frame triggering, quadrant triage, DPC & NVDEC extraction
│   ├── bits_trigger.py         #   Bit-pool + credit-account non-uniform frame sampler
│   ├── quadrant.py             #   Texture gating + macroblock MV classification
│   ├── vision_task.py          #   I/P-frame token triage & deterministic DPC compression
│   ├── mb_extractor.py         #   NVDEC macroblock MV/CU & packet-bits extractor
│   └── prior_worker.py         #   Crash-isolated single-video extraction subprocess
├── kv_cache/                   # Unified static/dynamic KV-cache manager & RoPE reindexing
│   ├── manager.py              #   Unified KV-budget controller
│   ├── p_frame_handler.py      #   Static/dynamic memory admission
│   ├── subject_ops.py          #   Static component pruning & dynamic detour-cost pruning
│   ├── kv_ops.py               #   GPU KV compaction + 1D RoPE delta re-rotation (LLaVA)
│   ├── rope_utils.py           #   1D RoPE delta math
│   └── qwen3_reindex_3d.py     #   3D M-RoPE position compaction & delta re-rotation (Qwen3-VL)
├── model/
│   ├── llava_cotac.py          #   LLaVA-OneVision-7B adapter
│   └── qwen3_vl_cotac.py       #   Qwen3-VL-8B adapter
├── eval/
│   ├── run_eval.py             #   Unified multi-GPU evaluation CLI & metric aggregation
│   ├── llava_cotac.py          #   LLaVA-OneVision evaluator (streaming & offline)
│   ├── qwen_cotac.py           #   Qwen3-VL evaluator (streaming & offline)
│   ├── benchmarks.py           #   5-benchmark registry & loaders
│   ├── prior_utils.py          #   On-the-fly prior extraction & cache helpers
│   └── bench_efficiency.py     #   Synchronized TTFT / TPOT / peak VRAM benchmark
├── scripts/
│   ├── run_eval.sh             #   Unified evaluation shell launcher
│   ├── extract_priors.py       #   Multi-GPU codec-prior batch CLI
│   ├── extract_priors.sh       #   Prior-extraction shell wrapper
│   └── bench_efficiency.sh     #   Efficiency benchmark shell wrapper
├── data/                       # Bundled lightweight benchmark annotations (videos/ gitignored)
├── requirements_llava.txt
├── requirements_qwen3.txt
└── LICENSE
```

</details>

> [!NOTE]
> **Determinism:** Evaluation uses greedy decoding, and DPC density/score ties are broken deterministically by token index (`pruning/vision_task.py::_dpc_find_centers`). CoTAC invokes no random sampling during inference.

---

<a id="citation"></a>

## 📖 Citation

If you find **CoTAC** useful in your research, please consider citing our paper:

```bibtex
@inproceedings{zeng2027cotac,
  title     = {CoTAC: Codec-Prior-Guided Token Triage and Compression for Streaming Video Understanding},
  author    = {Zeng, Yinghao and Wang, Qianyu and Bai, Yuanchao and Jiang, Junjun and Liu, Xianming},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.05248}
}
```

## 🤝 Acknowledgements

Built upon the open-source foundations of [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [HERMES](https://github.com/Lian-Zhang/HERMES), and [NVIDIA PyNvVideoCodec](https://github.com/NVIDIA/VideoProcessingFramework).

## ⚖️ License

Released under the [MIT License](LICENSE).
