<div align="center">

# MuseBench: Benchmarking Intent-Level Audiovisual Arts Understanding in MLLMs

**[Yuxuan Fan](https://github.com/yuxuanfanOrion)**<sup>1</sup>, **[Gyusik Seo]()**<sup>1</sup>, **[Jing Hao]()**<sup>2</sup>, **[Jaemin Cho]()**<sup>3,4</sup>, **[Mohit Bansal]()**<sup>5</sup>, **[Jaehong Yoon](https://jaehong31.github.io/)**<sup>1,&dagger;</sup>

<sup>1</sup>NTU Singapore &nbsp;&nbsp; <sup>2</sup>The University of Hong Kong &nbsp;&nbsp; <sup>3</sup>Johns Hopkins University &nbsp;&nbsp; <sup>4</sup>AI2 &nbsp;&nbsp; <sup>5</sup>UNC-Chapel Hill

<sup>&dagger;</sup>Corresponding author

[![arXiv](https://img.shields.io/badge/arXiv-2606.30026-b31b1b.svg)](https://arxiv.org/abs/2606.30026)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://yuxuanfanorion.github.io/musebench.github.io/)

---

**MuseBench** is a comprehensive benchmark for evaluating multimodal large language models on expert-level audiovisual arts understanding. It spans four artistic domains with 4K Q&A requiring stylistic vocabulary, cultural priors, and grounded audiovisual inference.

[Paper](https://arxiv.org/abs/2606.30026) | [Project Page](https://yuxuanfanorion.github.io/musebench.github.io/)

[**Highlights**](#highlights) · [**Benchmark**](#benchmark-overview) · [**Evaluation**](#evaluation) · [**Metrics**](#metrics) · [**Citation**](#citation)

</div>

---

## Highlights

- **4K Q&A** across Cinematic Arts, Static Visual Arts, Stage Performing Arts, and Game Arts
- **28 MLLMs evaluated** spanning proprietary, open source general-purpose, and video-specific models
- **Multi-format assessment** with single-select (4-8 options) and multi-select questions
- **Chance-adjusted metrics** (CAA) that account for variable option counts
- **VLMEvalKit integration** for easy evaluation of new models

---

## Benchmark Overview

| Domain | Description |
|:---|:---|
| **Cinematic Arts** | Film techniques, cinematography, editing, narrative devices |
| **Static Visual Arts** | Painting, sculpture, photography, design principles |
| **Stage Performing Arts** | Theater, dance, opera, musical performance |
| **Game Arts** | Game design, interactive visuals, stylized rendering |

Each question is paired with a narrator-removed video clip and optionally an audio transcript, requiring models to reason about artistic intent from audiovisual evidence.

---

## Evaluation

### Via VLMEvalKit (Recommended)

```bash
# 1. Install VLMEvalKit
git clone https://github.com/open-compass/VLMEvalKit.git
cd VLMEvalKit && pip install -e .

# 2. Copy MuseBench adapter
cp evaluation/musebench_dataset.py vlmeval/dataset/musebench.py

# 3. Register in vlmeval/dataset/__init__.py and video_dataset_config.py
#    (see evaluation/vlmevalkit_README.md for details)

# 4. Run evaluation
python run.py --data MuseBench_1fps --model <model_name>
```

See [evaluation/vlmevalkit_README.md](evaluation/vlmevalkit_README.md) for full setup instructions.

### Metrics Computation

```bash
python -m musebench.metrics.musebench_metrics \
    --benchmark path/to/benchmark.json \
    --predictions path/to/predictions.jsonl \
    --output metrics.json
```

---

## Metrics

| Metric | Scope | Description |
|:---|:---|:---|
| **ACC** | Overall | Micro-averaged exact match across all items |
| **CAA** | Single-select | Chance-Adjusted Accuracy: (raw_acc - 1/K) / (1 - 1/K) |
| **EM** | Multi-select | Exact set match |
| **P / R / F1** | Multi-select | Precision, Recall, F1 over predicted label sets |

---

## Repository Structure

```
musebench-code/
├── musebench/
│   ├── evaluation/                # VLMEvalKit integration
│   │   ├── musebench_dataset.py   # VideoBaseDataset adapter
│   │   └── vlmevalkit_README.md   # Setup instructions
│   ├── metrics/                   # Metrics computation
│   │   └── musebench_metrics.py   # ACC, CAA, EM, P/R/F1
│   └── data_pipeline/             # Benchmark construction pipeline
│       ├── scraping/              # Video collection (YouTube/Bilibili)
│       ├── qa_generation/         # QA pair generation with LLM
│       ├── transcription/         # Audio transcription (Whisper)
│       └── video_processing/      # Clip extraction and processing
├── LICENSE
└── README.md
```

---

## Citation

```bibtex
@article{fan2026musebench,
  title={MuseBench: Benchmarking Intent-Level Audiovisual Arts Understanding in MLLMs},
  author={Fan, Yuxuan and Seo, Gyusik and Hao, Jing and Cho, Jaemin and Bansal, Mohit and Yoon, Jaehong},
  journal={arXiv preprint arXiv:2606.30026},
  year={2026}
}
```

---

## License

This project is released under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

Our evaluation framework is built upon [VLMEvalKit](https://github.com/open-compass/VLMEvalKit). We thank the OpenCompass team for their excellent open-source toolkit.
