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



# HEART_MODEL_B_GBF_V2
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# Limit the logical Gaussian tensor to 2**28 elements
# per chunk (1 GiB dense FP32 equivalent).
GBF_MAX_ELEMENTS = 2 ** 28


def _disable_gpu_jit_fusion():
    torch._C._jit_override_can_fuse_on_gpu(False)
    enabled = torch._C._jit_can_fuse_on_gpu()

    logger.info(
        "HEART_MODEL_B_GPU_JIT_FUSION=%s", enabled
    )

    if enabled:
        raise RuntimeError(
            "Could not disable GPU JIT fusion"
        )


def _chunked_gbf_projection(model, dist, edge_type):
    batch, length, _ = dist.shape
    basis = model.gbf.K

    elements_per_view = length * length * basis

    chunk_size = max(
        1,
        GBF_MAX_ELEMENTS // elements_per_view
    )
    chunk_size = min(chunk_size, batch)

    if elements_per_view > GBF_MAX_ELEMENTS:
        raise RuntimeError(
            "One molecular view exceeds GBF chunk limit"
        )

    def compute(d, e):
        return model.gbf_proj(model.gbf(d, e))

    if chunk_size == batch:
        return compute(dist, edge_type)

    outputs = []

    for start in range(0, batch, chunk_size):
        stop = min(start + chunk_size, batch)

        d = dist[start:stop]
        e = edge_type[start:stop]

        if model.training and torch.is_grad_enabled():
            result = checkpoint(
                compute,
                d,
                e,
                use_reentrant=False,
                preserve_rng_state=True,
            )
        else:
            result = compute(d, e)

        outputs.append(result)

    return torch.cat(outputs, dim=0)


def _memory_report():
    if not torch.cuda.is_available():
        return {}

    try:
        stats = torch.cuda.memory_stats()
        return {
            "allocated_bytes":
                torch.cuda.memory_allocated(),
            "reserved_bytes":
                torch.cuda.memory_reserved(),
            "peak_allocated_bytes":
                torch.cuda.max_memory_allocated(),
            "allocation_retries":
                stats.get("num_alloc_retries", 0),
            "oom_events":
                stats.get("num_ooms", 0),
        }
    except Exception as exc:
        return {"memory_query_error": str(exc)}


def _tensor_metadata(value):
    if torch.is_tensor(value):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "stride": list(value.stride()),
            "device": str(value.device),
        }

    if isinstance(value, dict):
        return {
            str(k): _tensor_metadata(v)
            for k, v in value.items()
            if torch.is_tensor(v)
            or isinstance(v, (dict, list, tuple))
        }

    if isinstance(value, (list, tuple)):
        return [_tensor_metadata(v) for v in value]

    return type(value).__name__


def _model_b_forward(
    self,
    src_tokens,
    src_distance,
    src_coord,
    src_edge_type,
    encoder_masked_tokens=None,
    features_only=False,
    classification_head_name=None,
    **kwargs,
):
    if classification_head_name is not None:
        features_only = True

    padding_mask = src_tokens.eq(self.padding_idx)
    if not padding_mask.any():
        padding_mask = None
    x = self.embed_tokens(src_tokens)

    def get_dist_features(dist, et):
        n_node = dist.size(-1)
        gbf_result = _chunked_gbf_projection(self, dist, et)
        graph_attn_bias = gbf_result
        graph_attn_bias = graph_attn_bias.permute(0, 3, 1, 2).contiguous()
        graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)
        return graph_attn_bias

    graph_attn_bias = get_dist_features(src_distance, src_edge_type)
    (
        encoder_rep,
        encoder_pair_rep,
        delta_encoder_pair_rep,
        x_norm,
        delta_encoder_pair_rep_norm,
    ) = self.encoder(x, padding_mask=padding_mask, attn_mask=graph_attn_bias)
    encoder_pair_rep[encoder_pair_rep == float("-inf")] = 0

    encoder_distance = None
    encoder_coord = None

    if not features_only:
        if self.args.masked_token_loss > 0:
            logits = self.lm_head(encoder_rep, encoder_masked_tokens)
        if self.args.masked_coord_loss > 0:
            coords_emb = src_coord
            if padding_mask is not None:
                atom_num = torch.sum(1 - padding_mask.type_as(x), dim=1).view(
                    -1, 1, 1, 1
                )  # consider BOS and EOS as part of the object
            else:
                atom_num = src_coord.shape[1]
            delta_pos = coords_emb.unsqueeze(1) - coords_emb.unsqueeze(2)
            attn_probs = self.pair2coord_proj(delta_encoder_pair_rep)
            coord_update = delta_pos / atom_num * attn_probs
            # Mask padding
            coord_padding_mask = (
                padding_mask
                if padding_mask is not None
                else src_tokens.eq(self.padding_idx)  # all False
            )
            pair_coords_mask = (1 - coord_padding_mask.float()).unsqueeze(-1) * (
                1 - coord_padding_mask.float()
            ).unsqueeze(1)
            coord_update = coord_update * pair_coords_mask.unsqueeze(-1)
            #
            coord_update = torch.sum(coord_update, dim=2)
            encoder_coord = coords_emb + coord_update
        if self.args.masked_dist_loss > 0:
            encoder_distance = self.dist_head(encoder_pair_rep)

    if classification_head_name is not None:
        logits = self.classification_heads[classification_head_name](encoder_rep)

    # normalize repr
    molecule_embedding = encoder_rep[:, 0, :]
    molecule_embedding = self.proj_head(molecule_embedding)
    # normalize
    molecule_embedding = F.normalize(molecule_embedding, dim=-1)

    if self.args.mode == "infer":
        return encoder_rep, encoder_pair_rep
    else:
        return (
            logits,
            encoder_distance,
            encoder_coord,
            x_norm,
            delta_encoder_pair_rep_norm,
            molecule_embedding, # cls embeddings
        )

@register_task(TASK_NAME)
class UniMolTaskContrastiveLipidSourcesCkpt(UniMolTaskContrastiveLipidSources):
    def build_model(self, args):
        _disable_gpu_jit_fusion()
        model = super().build_model(args)

        model.forward = MethodType(
            _model_b_forward, model
        )

        logger.info(
            "HEART_MODEL_B_GBF_V2 enabled: "
            "max_elements=%d",
            GBF_MAX_ELEMENTS,
        )
        count = enable_encoder_checkpointing(model)
        logger.info("HEART_MODEL_B_ACTIVATION_CHECKPOINTING enabled: task=%s "
                    "layers=%d use_reentrant=False preserve_rng_state=True allocator=%s",
                    TASK_NAME, count, os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "NOT_SET"))
        return model


    def train_step(self, sample, *args, **kwargs):
        metadata = _tensor_metadata(sample)
        update = kwargs.get("update_num")

        if update is None and len(args) >= 3:
            update = args[2]

        try:
            return super().train_step(
                sample, *args, **kwargs
            )
        except Exception:
            logger.exception(
                "HEART_MODEL_B_FAILURE "
                "update=%s batch=%s memory=%s "
                "gpu_jit_fusion=%s allocator=%s",
                update,
                metadata,
                _memory_report(),
                torch._C._jit_can_fuse_on_gpu(),
                os.environ.get(
                    "PYTORCH_CUDA_ALLOC_CONF",
                    "NOT_SET"
                ),
            )
            raise

    def _build_train_source(self, split):
        # Parent reports a literal task name. Update provenance only; do not
        # touch the sampler, schedule, data, or validation implementation.
        dataset, report = super()._build_train_source(split)
        report = dict(report)
        report["task"] = TASK_NAME
        report["model_b_memory_optimization"] = {
            "version": "gbf-v2",
            "gpu_jit_fusion": False,
            "gbf_max_elements_per_chunk":
                GBF_MAX_ELEMENTS,
            "gbf_projection_checkpointing": True,
        }

        report["activation_checkpointing"] = {
            "enabled": True, "scope": "encoder_layers", "training_only": True,
            "use_reentrant": False, "preserve_rng_state": True,
        }
        return dataset, report
