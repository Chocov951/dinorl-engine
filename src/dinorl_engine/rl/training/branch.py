"""Safe policy transfer when a new player branch changes PPO settings or reward."""

from sb3_contrib import MaskablePPO

from dinorl_engine.rl.policies.local_mlp_v2 import DinoRLCompactMLPV2FeaturesExtractor


def transfer_branch_policy(parent: MaskablePPO, child: MaskablePPO, *, kind: str) -> None:
    """Copy policy weights into a fresh model; never copy an optimizer or RNG."""
    if kind not in {"reward_or_gamma", "ppo_changed"}:
        raise ValueError("unsupported branch transfer")
    if (
        parent is child
        or not isinstance(parent.policy.features_extractor, DinoRLCompactMLPV2FeaturesExtractor)
        or not isinstance(child.policy.features_extractor, DinoRLCompactMLPV2FeaturesExtractor)
    ):
        raise ValueError("branch requires separate compact-v2 policies")
    if child.policy.optimizer.state:
        raise ValueError("branch optimizer must be fresh")
    original, fresh = parent.policy.state_dict(), child.policy.state_dict()
    if original.keys() != fresh.keys() or any(
        original[name].shape != fresh[name].shape for name in original
    ):
        raise ValueError("branch policy architecture differs")
    if not {"value_net.weight", "value_net.bias"}.issubset(original):
        raise ValueError("branch value head is incompatible")
    copied = {
        name: (
            fresh[name]
            if kind == "reward_or_gamma" and name.startswith("value_net.")
            else original[name]
        )
        for name in original
    }
    child.policy.load_state_dict(copied, strict=True)
