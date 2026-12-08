"""Assemble complete validated reports using runtime-owned request identity/group context."""

from collections.abc import Mapping, Sequence
from typing import cast

import torch

from forgerl.sdk import (
    GenerateRequest,
    GenerationBatch,
    PluginExecutionError,
    RewardOutput,
    TrajectoryBatch,
)
from forgerl.sdk.schemas import TRAJECTORY_BATCH_SCHEMA_VERSION


def assemble_trajectories(
    requests: Sequence[GenerateRequest],
    generation: GenerationBatch,
    rewards: RewardOutput,
    *,
    groups: Mapping[str, int],
    pad_token_id: int,
) -> TrajectoryBatch:
    """Join complete reports by ID; preserve EOS and exclude padding by lengths.

    generate_with_retries and compute_rewards establish report identity/shape.
    The producer constructs complete groups; missing/invalid scores are never
    filled with zero. The generation boundary already established the version
    required by this synchronous update; no second version check is needed here.
    """
    results = {result.request_id: result for result in generation.results}
    scores = []
    for request in requests:
        score = rewards.results[request.request_id]
        if not score.valid:
            raise PluginExecutionError(
                f"cannot train failed reward {request.request_id}: {score.error_message}"
            )
        scores.append(cast(float, score.reward))
    size = len(requests)
    p = max(len(request.prompt_ids) for request in requests)
    r = max(len(results[request.request_id].response_ids) for request in requests)
    prompts = torch.full((size, p), pad_token_id, dtype=torch.int64)
    responses = torch.full((size, r), pad_token_id, dtype=torch.int64)
    attention = torch.zeros((size, p + r), dtype=torch.bool)
    mask = torch.zeros((size, r), dtype=torch.bool)
    old = torch.zeros((size, r), dtype=torch.float32)
    for row, request in enumerate(requests):
        result = results[request.request_id]
        plen, rlen = len(request.prompt_ids), len(result.response_ids)
        prompts[row, -plen:] = torch.tensor(request.prompt_ids)
        responses[row, :rlen] = torch.tensor(result.response_ids)
        attention[row, p - plen : p + rlen] = True
        mask[row, :rlen] = True
        old[row, :rlen] = torch.tensor(result.old_logprobs)
    return TrajectoryBatch(
        schema_version=TRAJECTORY_BATCH_SCHEMA_VERSION,
        request_ids=[request.request_id for request in requests],
        group_ids=torch.tensor([groups[request.request_id] for request in requests]),
        prompt_ids=prompts,
        response_ids=responses,
        attention_mask=attention,
        response_mask=mask,
        old_logprobs=old,
        sequence_rewards=torch.tensor(scores, dtype=torch.float32),
        policy_version=generation.policy_version,
        metadata={},
    )
