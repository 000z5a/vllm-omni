# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from vllm.multimodal.processing.processor import apply_token_matches, find_mm_placeholders

from vllm_omni.model_executor.models.ming_flash_omni.ming_flash_omni_thinker import (
    MingFlashOmniThinkerForConditionalGeneration,
    MingFlashOmniThinkerMultiModalProcessor,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

IMAGE_START, IMAGE_PATCH, IMAGE_END = 101, 102, 103
VIDEO_START, VIDEO_PATCH, VIDEO_END = 111, 112, 113
NEWLINE = 198
PLACEHOLDER_IDS = {"<IMAGE>": [7], "<VIDEO>": [8], "\n": [NEWLINE]}


class _Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return PLACEHOLDER_IDS[text]


class _MultiModalItems(dict):
    def get_items(self, modality, _cls):
        return self[modality]


def _config():
    return SimpleNamespace(
        spatial_merge_size=2,
        tokens_per_second=2,
        vision_config=SimpleNamespace(spatial_merge_size=2),
        llm_config=SimpleNamespace(
            image_start_token=IMAGE_START,
            image_patch_token=IMAGE_PATCH,
            image_end_token=IMAGE_END,
            video_start_token=VIDEO_START,
            video_patch_token=VIDEO_PATCH,
            video_end_token=VIDEO_END,
            audio_start_token=121,
            audio_patch_token=122,
            audio_end_token=123,
        ),
    )


def _mrope_positions(prompt, modality, grids):
    """Expand the prompt with the real processor updates, then compute its positions."""
    config = _config()
    grid_key = f"{modality}_grid_thw"
    out_mm_data = {grid_key: torch.tensor(grids)}

    processor = MingFlashOmniThinkerMultiModalProcessor.__new__(MingFlashOmniThinkerMultiModalProcessor)
    processor.info = SimpleNamespace(get_tokenizer=_Tokenizer, get_hf_config=lambda: config)
    updates = processor._get_prompt_updates(
        _MultiModalItems({modality: grids}), {}, SimpleNamespace(get_data=lambda: out_mm_data)
    )
    resolved = {modality: [[update.resolve(i) for update in updates] for i in range(len(grids))]}
    token_ids, _ = apply_token_matches(prompt, resolved)
    placeholders = find_mm_placeholders(token_ids, resolved)[modality]
    assert len(placeholders) == len(grids)

    mm_features = [
        SimpleNamespace(
            data={grid_key: SimpleNamespace(data=torch.tensor(grid))},
            modality=modality,
            mm_position=placeholder.to_range(),
        )
        for grid, placeholder in zip(grids, placeholders)
    ]
    thinker = MingFlashOmniThinkerForConditionalGeneration.__new__(MingFlashOmniThinkerForConditionalGeneration)
    torch.nn.Module.__init__(thinker)
    thinker.config = config
    positions, delta = thinker.get_mrope_input_positions(token_ids, mm_features)
    return token_ids, positions.tolist(), delta


def test_image_grid_starts_at_first_patch():
    token_ids, positions, delta = _mrope_positions([1, 7, 2], "image", [[1, 4, 6]])

    assert token_ids == [1, IMAGE_START] + [IMAGE_PATCH] * 6 + [IMAGE_END, NEWLINE, 2]
    #      text, <image>, 1x2x3 patches, </image>, newline, text
    assert positions == [
        [0, 1, 2, 2, 2, 2, 2, 2, 5, 6, 7],
        [0, 1, 2, 2, 2, 3, 3, 3, 5, 6, 7],
        [0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 7],
    ]
    assert delta == 8 - 11


def test_every_image_grid_starts_at_its_first_patch():
    token_ids, positions, _ = _mrope_positions([7, 7], "image", [[1, 2, 4], [1, 4, 2]])

    assert token_ids == [IMAGE_START, IMAGE_PATCH, IMAGE_PATCH, IMAGE_END, NEWLINE] * 2
    assert positions == [
        [0, 1, 1, 3, 4, 5, 6, 6, 8, 9],
        [0, 1, 1, 3, 4, 5, 6, 7, 8, 9],
        [0, 1, 2, 3, 4, 5, 6, 6, 8, 9],
    ]


def test_video_grid_starts_at_first_patch():
    token_ids, positions, _ = _mrope_positions([8], "video", [[2, 2, 4]])

    assert token_ids == [VIDEO_START] + [VIDEO_PATCH] * 4 + [VIDEO_END, NEWLINE]
    assert positions == [
        [0, 1, 1, 3, 3, 4, 5],
        [0, 1, 1, 1, 1, 4, 5],
        [0, 1, 2, 1, 2, 4, 5],
    ]
