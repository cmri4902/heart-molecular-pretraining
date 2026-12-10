"""Opt-in activation recomputation for Model B; no global model patch."""
import logging
import os
from types import MethodType

import torch
from unicore.tasks import register_task
from .unimol_contrastive_lipid_sources import UniMolTaskContrastiveLipidSources

TASK_NAME = "unimol_contrastive_lipid_sources_ckpt"
logger = logging.getLogger(__name__)


def _checkpointed_forward(self, *args, **kwargs):
    # Bind to this layer, not a loop variable or another model's instance.
    original = type(self).forward.__get__(self, type(self))
    if not self.training or not torch.is_grad_enabled():
        return original(*args, **kwargs)
    from torch.utils.checkpoint import checkpoint
    # Pass ALL tensor inputs (including attn_bias) and outputs through unchanged.
    # Non-reentrant checkpoint supports kwargs and nested/multiple outputs.
    return checkpoint(original, *args, use_reentrant=False,
                      preserve_rng_state=True, **kwargs)


def enable_encoder_checkpointing(model):
    """Wrap only this model's encoder layers; preserve modules/state_dict keys."""
    layers = tuple(model.encoder.layers)
    if not layers:
        raise RuntimeError("Model B encoder has no layers")
    # Validate all layers before changing any. Refuse unknown forward overrides.
    for layer in layers:
        func = getattr(layer.forward, "__func__", None)
        if func not in (type(layer).forward, _checkpointed_forward):
            raise RuntimeError("Unexpected encoder layer forward override: "
                               + type(layer).__name__)
    for layer in layers:
        if getattr(layer.forward, "__func__", None) is not _checkpointed_forward:
            layer.forward = MethodType(_checkpointed_forward, layer)
    return len(layers)


@register_task(TASK_NAME)
class UniMolTaskContrastiveLipidSourcesCkpt(UniMolTaskContrastiveLipidSources):
    def build_model(self, args):
        model = super().build_model(args)
        count = enable_encoder_checkpointing(model)
        logger.info("HEART_MODEL_B_ACTIVATION_CHECKPOINTING enabled: task=%s "
                    "layers=%d use_reentrant=False preserve_rng_state=True allocator=%s",
                    TASK_NAME, count, os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "NOT_SET"))
        return model

    def _build_train_source(self, split):
        # Parent reports a literal task name. Update provenance only; do not
        # touch the sampler, schedule, data, or validation implementation.
        dataset, report = super()._build_train_source(split)
        report = dict(report)
        report["task"] = TASK_NAME
        report["activation_checkpointing"] = {
            "enabled": True, "scope": "encoder_layers", "training_only": True,
            "use_reentrant": False, "preserve_rng_state": True,
        }
        return dataset, report
