"""MuseBench dataset adapter for VLMEvalKit.

Registers MuseBench as a VideoBaseDataset so that any model already supported
by VLMEvalKit can be evaluated on MuseBench via:

    python run.py --data MuseBench_1fps --model <model_name>

Setup:
    1. Copy this file into vlmeval/dataset/
    2. Add the import and registration in vlmeval/dataset/__init__.py
    3. Add config entries in vlmeval/dataset/video_dataset_config.py
    4. Place benchmark JSON + video clips under LMU_ROOT/MuseBench/
"""

from __future__ import annotations

import json
import os
import os.path as osp
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vlmeval.smp import LMUDataRoot, dump, load, get_cache_path
from .video_base import VideoBaseDataset

FAIL_MSG = 'Failed to obtain answer via API.'


class MuseBench(VideoBaseDataset):

    TYPE = 'Video-MCQ'
    DEFAULT_JUDGE = ['chatgpt-0125', 'gpt-4-0125']

    FRAMES_TMPL = (
        'These are frames from an audiovisual clip. '
        'Select the best answer to the following multiple-choice question '
        'based on the visual and auditory content. '
        'Respond with only the letter(s) of the correct option(s).\n'
    )

    CATEGORY_MAP = {
        'cinematic_arts': 'Cinematic Arts',
        'static_visual_arts': 'Static Visual Arts',
        'stage_performing_arts': 'Stage Performing Arts',
        'game_arts': 'Game Arts',
    }

    def __init__(
        self,
        dataset: str = 'MuseBench',
        nframe: int = 0,
        fps: float = -1,
        use_transcript: bool = False,
    ):
        self.use_transcript = use_transcript
        super().__init__(dataset=dataset, nframe=nframe, fps=fps)

    @classmethod
    def supported_datasets(cls):
        return ['MuseBench']

    def prepare_dataset(self, dataset_name: str = 'MuseBench'):
        lmu_root = LMUDataRoot()
        dataset_path = osp.join(lmu_root, dataset_name)
        tsv_path = osp.join(dataset_path, f'{dataset_name}.tsv')
        benchmark_json = osp.join(dataset_path, 'benchmark.json')

        if not osp.exists(tsv_path):
            if not osp.exists(benchmark_json):
                raise FileNotFoundError(
                    f'Please place benchmark.json and video clips under {dataset_path}/'
                )
            self._build_tsv(benchmark_json, dataset_path, tsv_path)

        return dict(data_file=tsv_path, root=dataset_path)

    def _build_tsv(self, json_path: str, root: str, tsv_path: str):
        with open(json_path) as f:
            items = json.load(f)

        rows = []
        for idx, item in enumerate(items):
            options = item.get('options', item.get('choices', []))
            labels = [chr(65 + i) for i in range(len(options))]
            candidates = [f'{l}. {o}' for l, o in zip(labels, options)]

            gold = item.get('gold_answer', item.get('answer', ''))
            if isinstance(gold, list):
                gold = ','.join(gold)

            video_file = item.get('video_clip', item.get('video', ''))
            video_name = Path(video_file).stem

            row = {
                'index': idx,
                'video': video_name,
                'video_path': video_file,
                'question': item.get('question', ''),
                'candidates': json.dumps(candidates),
                'answer': gold,
                'category': item.get('top_level_category', ''),
                'sub_category': item.get('subcategory', ''),
                'question_type': item.get('question_type', 'single_select'),
                'item_id': item.get('id', str(idx)),
            }

            if self.use_transcript and 'transcript' in item:
                row['transcript'] = item['transcript']

            rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(tsv_path, sep='\t', index=False)

    def build_prompt(self, line: dict, video_llm: bool = False) -> list[dict[str, Any]]:
        msgs = []

        if isinstance(line, int):
            assert line < len(self)
            line = self.data.iloc[line].to_dict()

        video = line['video']
        question = line['question']
        candidates = line['candidates']
        qtype = line.get('question_type', 'single_select')

        if isinstance(candidates, str):
            try:
                candidates = json.loads(candidates)
            except json.JSONDecodeError:
                candidates = candidates.split('\n')

        if video_llm:
            video_path = osp.join(self.data_root, line.get('video_path', f'{video}.mp4'))
            msgs.append(dict(type='video', value=video_path))
        else:
            frame_paths = self.save_video_frames(video)
            if isinstance(frame_paths, tuple):
                frame_paths = frame_paths[0]
            for fp in frame_paths:
                msgs.append(dict(type='image', value=fp))

        sys_prompt = self.FRAMES_TMPL
        if self.use_transcript and 'transcript' in line and line['transcript']:
            sys_prompt += f'\nAudio transcript:\n{line[transcript]}\n'

        select_hint = (
            'Select ALL correct options.' if qtype == 'multi_select'
            else 'Select exactly one option.'
        )
        question_text = (
            f'{sys_prompt}\n{question}\n'
            + '\n'.join(candidates)
            + f'\n\n{select_hint}'
        )
        msgs.append(dict(type='text', value=question_text))
        return msgs

    def evaluate(self, eval_file: str, **judge_kwargs) -> dict:
        data = load(eval_file)
        if 'prediction' not in data:
            return {}

        results = {}
        total_correct = 0
        total_count = 0

        for _, row in data.iterrows():
            pred = str(row.get('prediction', ''))
            gold = str(row.get('answer', ''))
            qtype = row.get('question_type', 'single_select')

            pred_letters = set(self._extract_letters(pred))
            gold_letters = set(gold.replace(',', '').replace(' ', ''))

            if qtype == 'single_select':
                correct = len(pred_letters & gold_letters) > 0
            else:
                correct = pred_letters == gold_letters

            if correct:
                total_correct += 1
            total_count += 1

        if total_count > 0:
            results['Overall ACC'] = round(100 * total_correct / total_count, 2)

        cat_correct: dict[str, int] = {}
        cat_total: dict[str, int] = {}
        for _, row in data.iterrows():
            cat = row.get('category', 'unknown')
            pred = str(row.get('prediction', ''))
            gold = str(row.get('answer', ''))
            qtype = row.get('question_type', 'single_select')
            pred_letters = set(self._extract_letters(pred))
            gold_letters = set(gold.replace(',', '').replace(' ', ''))

            if qtype == 'single_select':
                ok = len(pred_letters & gold_letters) > 0
            else:
                ok = pred_letters == gold_letters

            cat_correct[cat] = cat_correct.get(cat, 0) + (1 if ok else 0)
            cat_total[cat] = cat_total.get(cat, 0) + 1

        for cat in sorted(cat_correct):
            label = self.CATEGORY_MAP.get(cat, cat)
            results[f'{label} ACC'] = round(
                100 * cat_correct[cat] / cat_total[cat], 2
            )

        return results

    @staticmethod
    def _extract_letters(text: str) -> list[str]:
        import re
        matches = re.findall(r'\b([A-H])\b', text.upper())
        return matches
