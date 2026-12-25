# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A request seed must decide the audio codes of the MOSS-TTS Delay talker."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.moss_tts.modeling_moss_tts_talker import MossTTSDelayTalkerForGeneration

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

N_VQ = 4
VOCAB = 64
HIDDEN = 8


def _make_talker(stacked_heads: bool) -> MossTTSDelayTalkerForGeneration:
    talker = MossTTSDelayTalkerForGeneration.__new__(MossTTSDelayTalkerForGeneration)
    torch.nn.Module.__init__(talker)
    talker.n_vq = N_VQ
    talker.audio_pad_code = VOCAB
    weights = torch.zeros(N_VQ, VOCAB + 2, HIDDEN)
    talker._stacked_audio_head_w = weights if stacked_heads else None
    talker.audio_heads = [lambda hidden, w=w: hidden @ w.T for w in weights]
    return talker


def _info(**extra):
    state = {"audio_lengths": N_VQ, "delayed_lengths": -1, "is_audio": True, "step": 0}
    return {"audio_state": state, **extra}


def _generate(talker, infos, *, global_seed, steps=6, sampling_params=None):
    torch.manual_seed(global_seed)
    kwargs = {} if sampling_params is None else {"request_sampling_params": sampling_params}
    for _ in range(steps):
        for info in infos:
            # preprocess() hands the next step a copy of the state.
            info["audio_state"] = dict(info["audio_state"])
        output = talker.make_omni_output(
            torch.ones(len(infos), HIDDEN),
            model_intermediate_buffer=infos,
            request_token_spans=[(i, i + 1) for i in range(len(infos))],
            **kwargs,
        )
    return output.multimodal_outputs["codes"]["audio"]


@pytest.mark.parametrize("stacked_heads", [True, False])
def test_seed_decides_audio_codes(stacked_heads):
    talker = _make_talker(stacked_heads)

    (first,) = _generate(talker, [_info(seed=[7])], global_seed=0)
    (repeat,) = _generate(talker, [_info(seed=[7])], global_seed=1)
    (other,) = _generate(talker, [_info(seed=[8])], global_seed=0)

    assert first.shape == (6, N_VQ)
    assert torch.equal(first, repeat)
    assert not torch.equal(first, other)
    # The generator advances instead of restarting at every step.
    assert not torch.equal(first[0], first[1])


def test_seeded_codes_do_not_depend_on_the_batch():
    talker = _make_talker(stacked_heads=True)

    (alone,) = _generate(talker, [_info(seed=[7])], global_seed=0)
    batched = _generate(talker, [_info(), _info(seed=[7]), _info(seed=[8])], global_seed=0)

    assert torch.equal(batched[1], alone)


def test_seed_from_sampling_params():
    talker = _make_talker(stacked_heads=True)
    params = [SimpleNamespace(seed=None, extra_args={"tts_local_seed": 7})]

    (from_info,) = _generate(talker, [_info(seed=[7])], global_seed=0)
    (from_params,) = _generate(talker, [_info()], global_seed=1, sampling_params=params)

    assert torch.equal(from_params, from_info)


def test_unseeded_request_uses_the_global_rng():
    talker = _make_talker(stacked_heads=True)

    (first,) = _generate(talker, [_info()], global_seed=0)
    (second,) = _generate(talker, [_info()], global_seed=1)

    assert not torch.equal(first, second)
