# VLMEvalKit Integration for MuseBench

This directory contains the adapter code to evaluate MLLMs on MuseBench
using [VLMEvalKit](https://github.com/open-compass/VLMEvalKit).

## Quick Start

1. Install VLMEvalKit:
   ```bash
   cd vlmevalkit_src
   pip install -e .
   ```

2. Copy the dataset adapter:
   ```bash
   cp musebench_dataset.py vlmevalkit_src/vlmeval/dataset/musebench.py
   ```

3. Register the dataset in `vlmevalkit_src/vlmeval/dataset/__init__.py`:
   ```python
   from .musebench import MuseBench
   ```

4. Add config entries in `vlmevalkit_src/vlmeval/dataset/video_dataset_config.py`:
   ```python
   from functools import partial
   from vlmeval.dataset import MuseBench

   musebench_dataset = {
       'MuseBench_1fps': partial(MuseBench, dataset='MuseBench', fps=1.0),
       'MuseBench_16frame': partial(MuseBench, dataset='MuseBench', nframe=16),
       'MuseBench_1fps_transcript': partial(
           MuseBench, dataset='MuseBench', fps=1.0, use_transcript=True
       ),
   }
   ```

5. Prepare the data directory under the LMU data root
   (default `~/.cache/LMUData/MuseBench/`):
   ```
   MuseBench/
     benchmark.json        # MuseBench benchmark JSON
     clips/                # narrator-removed video clips
       cinematic_arts/
       static_visual_arts/
       stage_performing_arts/
       game_arts/
   ```

6. Run evaluation:
   ```bash
   python run.py --data MuseBench_1fps --model <model_name>
   ```

## Metrics

The adapter computes:
- **Overall ACC**: micro-averaged accuracy across all items
- **Per-category ACC**: accuracy broken down by the four top-level categories

For the full suite of MuseBench metrics (CAA, EM, P/R/F1), use the
standalone evaluation scripts in `musebench/evaluation/`.
