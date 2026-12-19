# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Audio-in-video prompt tokens and their M-RoPE positions must use the same order."""

from types import SimpleNamespace

import numpy as np
import pytest

from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeThinkerForConditionalGeneration,
    Qwen3OmniMoeThinkerMultiModalProcessor,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

AUDIO, VIDEO, AUDIO_START, AUDIO_END = 10, 20, 30, 31
POSITIONS_PER_SECOND = 13
GRID_T, GRID_H, GRID_W = 6, 2, 3


@pytest.mark.parametrize(
    "fps",
    [
        pytest.param(2.0, id="integral-frame-time"),
        pytest.param(32 / 20.02, id="32-frames-from-20s"),
        pytest.param(32 / 45.5, id="32-frames-from-45s"),
        pytest.param(1.97, id="ntsc-sampling"),
    ],
)
def test_interleaved_positions_follow_prompt_tokens(fps):
    second_per_grid = float(np.float32(2 / fps))
    audio_len = int(GRID_T * second_per_grid * POSITIONS_PER_SECOND)
    config = SimpleNamespace(
        audio_token_id=AUDIO,
        video_token_id=VIDEO,
        audio_start_token_id=AUDIO_START,
        audio_end_token_id=AUDIO_END,
        vision_config=SimpleNamespace(spatial_merge_size=2),
        position_id_per_seconds=POSITIONS_PER_SECOND,
    )
    tokens = Qwen3OmniMoeThinkerMultiModalProcessor.get_updates_use_audio_in_video(
        None, config, audio_len, [GRID_T, GRID_H * 2, GRID_W * 2], second_per_grid
    )
    start = 5
    positions, count = Qwen3OmniMoeThinkerForConditionalGeneration._compute_interleaved_positions(
        None,
        start,
        {
            "grid_t": GRID_T,
            "grid_h": GRID_H,
            "grid_w": GRID_W,
            "t_factor": second_per_grid * POSITIONS_PER_SECOND,
            "placeholder_len": len(tokens),
        },
    )

    tokens = np.array(tokens[1:-1])
    assert count == len(tokens) == positions.shape[1]

    audio = positions[:, tokens == AUDIO]
    np.testing.assert_array_equal(audio, np.broadcast_to(np.arange(audio_len) + start, (3, audio_len)))

    t, h, w = np.meshgrid(np.arange(GRID_T), np.arange(GRID_H), np.arange(GRID_W), indexing="ij")
    t = (t * second_per_grid * POSITIONS_PER_SECOND).astype(np.int64)
    expected_video = np.stack([t, h, w]).reshape(3, -1) + start
    np.testing.assert_array_equal(positions[:, tokens == VIDEO], expected_video)
