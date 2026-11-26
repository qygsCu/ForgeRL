from forgerl_huggingface_rollout import (
    HuggingFaceRolloutConfig,
)
from transformers import AutoTokenizer

from forgerl.runtime.discovery import discover_plugins
from forgerl.runtime.lifecycle import managed_plugin
from forgerl.runtime.rollouts import generate_with_retries
from forgerl.sdk import PluginContext
from forgerl.sdk.plugins import PluginKind
from forgerl.sdk.schemas import GenerateRequest

checkpoint = "HuggingFaceTB/SmolLM2-135M-Instruct"

tokenizer = AutoTokenizer.from_pretrained(checkpoint)

prompts = [
    "What is gravity?",
    "What is the result of 1+1?",
    "Introduce Wuhan University.",
]

requests = []
for index, prompt in enumerate(prompts):
    token_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
    )
    requests.append(
        GenerateRequest(
            request_id=f"smoke-{index}",
            prompt_ids=tuple(token_ids),
        )
    )
config = HuggingFaceRolloutConfig(
    model_name=checkpoint,
    policy_version=0,
    max_new_tokens=8,
    batch_size=2,
)

registry = discover_plugins()
with managed_plugin(
    registry.get(PluginKind.ROLLOUT, "huggingface"), PluginContext(config)
) as plugin:
    batch = generate_with_retries(plugin, requests, expected_policy_version=0)
    batch.validate()
    assert batch.policy_version == 0
    assert not batch.failures
    assert [result.request_id for result in batch.results] == [r.request_id for r in requests]
    assert all(1 <= len(result.response_ids) <= config.max_new_tokens for result in batch.results)
    for result in batch.results:
        print(result.request_id, result.finish_reason)
        print(tokenizer.decode(list(result.response_ids)))
        print(result.old_logprobs)
