"""CPU wrapper tests; optional real Uni-Core GPU encoder tests.

Run from repository root:
  python model/pretrain/tests/test_model_b_checkpointing.py
On an approved GPU allocation with the real Uni-Core installed:
  HEART_TEST_REAL_CUDA=1 python model/pretrain/tests/test_model_b_checkpointing.py
The latter is a small real-encoder test, not a full 896-view memory stress test.
"""
import copy
import importlib
import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.utils.checkpoint

MODEL_ROOT = Path(__file__).resolve().parents[2]
TASK_PATH = MODEL_ROOT / "unimol/tasks/unimol_contrastive_lipid_sources_ckpt.py"


class ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(5, 5)
        self.pair = nn.Linear(5, 5)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, padding_mask=None, attn_bias=None, return_attn=True):
        p = self.pair(attn_bias) + x
        y = self.dropout(self.proj(x) + p)
        return y, p, y.square()


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([ToyLayer(), ToyLayer()])

    def forward(self, x, p):
        for layer in self.encoder.layers:
            x, p, _ = layer(x, padding_mask=None, attn_bias=p, return_attn=True)
        return x, p


def load_wrapper_with_stub_task():
    """Exercise the actual new wrapper without pretending Uni-Core is installed."""
    package = "_model_b_test_tasks"
    parent_name = package + ".unimol_contrastive_lipid_sources"
    parent_module = types.ModuleType(parent_name)
    registry = {}

    class Parent:
        def build_model(self, args):
            return ToyModel()

        def _build_train_source(self, split):
            return self, {"task": "unimol_contrastive_lipid_sources", "unchanged": 7}

    def register(name):
        def decorate(cls):
            registry[name] = cls
            return cls
        return decorate

    parent_module.UniMolTaskContrastiveLipidSources = Parent
    uc = types.ModuleType("unicore")
    tasks = types.ModuleType("unicore.tasks")
    tasks.register_task = register
    pkg = types.ModuleType(package)
    pkg.__path__ = []
    name = package + ".ckpt"
    spec = importlib.util.spec_from_file_location(name, TASK_PATH)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {package: pkg, parent_name: parent_module,
                                  "unicore": uc, "unicore.tasks": tasks, name: module}):
        spec.loader.exec_module(module)
    return module, Parent, registry


WRAPPER, PARENT, REGISTRY = load_wrapper_with_stub_task()


def run_toy(model, x, p, seed):
    model.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_()
    p = p.detach().clone().requires_grad_()
    torch.manual_seed(seed)
    outputs = model(x, p)
    loss = sum(t.square().mean() for t in outputs)
    loss.backward()
    return (tuple(t.detach() for t in outputs), loss.detach(), x.grad, p.grad,
            {k: v.grad.detach().clone() for k, v in model.named_parameters()},
            torch.get_rng_state().clone())


class TestWrapper(unittest.TestCase):
    def test_registration_isolated_and_provenance(self):
        cls = REGISTRY[WRAPPER.TASK_NAME]
        self.assertTrue(issubclass(cls, PARENT))
        baseline = PARENT().build_model(None)
        task = cls()
        enabled = task.build_model(None)
        self.assertIs(baseline.encoder.layers[0].forward.__func__, ToyLayer.forward)
        self.assertIs(enabled.encoder.layers[0].forward.__func__, WRAPPER._checkpointed_forward)
        dataset, report = task._build_train_source("train")
        self.assertIs(dataset, task)
        self.assertEqual(report["task"], WRAPPER.TASK_NAME)
        self.assertEqual(report["unchanged"], 7)
        self.assertTrue(report["activation_checkpointing"]["enabled"])

    def test_strict_state_dict_and_idempotence(self):
        a = ToyModel()
        b = copy.deepcopy(a)
        self.assertEqual(WRAPPER.enable_encoder_checkpointing(b), 2)
        self.assertEqual(WRAPPER.enable_encoder_checkpointing(b), 2)
        self.assertEqual(list(a.state_dict()), list(b.state_dict()))
        a.load_state_dict(b.state_dict(), strict=True)
        b.load_state_dict(a.state_dict(), strict=True)
        self.assertIs(a.encoder.layers[0].forward.__func__, ToyLayer.forward)

    def test_forward_gradients_and_rng_with_and_without_dropout(self):
        for dropout in (0.0, 0.3):
            with self.subTest(dropout=dropout):
                a = ToyModel()
                for layer in a.encoder.layers:
                    layer.dropout.p = dropout
                b = copy.deepcopy(a)
                WRAPPER.enable_encoder_checkpointing(b)
                x, p = torch.randn(2, 4, 5), torch.randn(2, 4, 5)
                r1, r2 = run_toy(a, x, p, 42), run_toy(b, x, p, 42)
                for t1, t2 in zip(r1[0], r2[0]):
                    torch.testing.assert_close(t1, t2)
                for t1, t2 in zip(r1[1:4], r2[1:4]):
                    torch.testing.assert_close(t1, t2)
                for name in r1[4]:
                    torch.testing.assert_close(r1[4][name], r2[4][name])
                self.assertTrue(torch.equal(r1[5], r2[5]))

    def test_eval_and_no_grad_bypass(self):
        b = ToyModel()
        WRAPPER.enable_encoder_checkpointing(b)
        x, p = torch.randn(2, 4, 5), torch.randn(2, 4, 5)
        with patch("torch.utils.checkpoint.checkpoint", side_effect=AssertionError("unexpected checkpoint")):
            b.eval()
            b(x, p)
            b.train()
            with torch.no_grad():
                b(x, p)

    def test_unknown_override_fails_before_mutation(self):
        b = ToyModel()
        b.encoder.layers[1].forward = lambda *a, **k: None
        with self.assertRaises(RuntimeError):
            WRAPPER.enable_encoder_checkpointing(b)
        self.assertIs(b.encoder.layers[0].forward.__func__, ToyLayer.forward)


@unittest.skipUnless(os.environ.get("HEART_TEST_REAL_CUDA") == "1", "real GPU test is opt-in")
class TestRealEncoderCUDA(unittest.TestCase):
    def test_real_encoder_fp16_dropout_and_pair_gradients(self):
        if not torch.cuda.is_available():
            self.fail("HEART_TEST_REAL_CUDA=1 but CUDA is unavailable")
        sys.path.insert(0, str(MODEL_ROOT))
        from unicore.tasks import TASK_REGISTRY
        from unimol.models.transformer_encoder_with_pair import TransformerEncoderWithPair
        from unimol.tasks.unimol_contrastive_lipid_sources import UniMolTaskContrastiveLipidSources
        real = importlib.import_module("unimol.tasks.unimol_contrastive_lipid_sources_ckpt")
        self.assertIs(TASK_REGISTRY[real.TASK_NAME], real.UniMolTaskContrastiveLipidSourcesCkpt)
        self.assertTrue(issubclass(TASK_REGISTRY[real.TASK_NAME], UniMolTaskContrastiveLipidSources))
        self.assertIs(TASK_REGISTRY["unimol_contrastive_lipid_sources"], UniMolTaskContrastiveLipidSources)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = TransformerEncoderWithPair(encoder_layers=2, embed_dim=64,
                    ffn_embed_dim=128, attention_heads=4, emb_dropout=0.1,
                    dropout=0.1, attention_dropout=0.1, max_seq_len=32)

        a = Model().cuda().half().train()
        b = copy.deepcopy(a)
        real.enable_encoder_checkpointing(b)
        b.load_state_dict(a.state_dict(), strict=True)
        a.load_state_dict(b.state_dict(), strict=True)
        x0 = torch.randn(2, 16, 64, device="cuda", dtype=torch.float16) * 0.1
        p0 = torch.randn(8, 16, 16, device="cuda", dtype=torch.float16) * 0.1

        def run(model):
            model.zero_grad(set_to_none=True)
            x = x0.detach().clone().requires_grad_()
            p = p0.detach().clone().requires_grad_()
            torch.manual_seed(123)
            torch.cuda.manual_seed_all(123)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            # Non-leaf pair input, as produced by the real Gaussian bias path.
            out = model.encoder(x, attn_mask=p * 1, padding_mask=None)
            loss = sum(t.float().square().mean() for t in out)
            loss.backward()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - baseline
            grads = {k: None if v.grad is None else v.grad.detach().float().cpu()
                     for k, v in model.named_parameters()}
            return ([t.detach().float().cpu() for t in out], loss.detach().cpu(),
                    x.grad.detach().float().cpu(), p.grad.detach().float().cpu(), grads,
                    torch.cuda.get_rng_state().cpu(), peak)

        r1, r2 = run(a), run(b)
        for left, right in zip(r1[0], r2[0]):
            torch.testing.assert_close(left, right, rtol=0.02, atol=0.002)
        for left, right in zip(r1[1:4], r2[1:4]):
            torch.testing.assert_close(left, right, rtol=0.02, atol=0.002)
        for key in r1[4]:
            if r1[4][key] is None:
                self.assertIsNone(r2[4][key])
            else:
                self.assertIsNotNone(r2[4][key])
                torch.testing.assert_close(r1[4][key], r2[4][key], rtol=0.02, atol=0.002)
        self.assertTrue(torch.equal(r1[5], r2[5]), "CUDA RNG state changed")
        print("Small real-encoder incremental peak bytes: baseline=%d checkpointed=%d" % (r1[6], r2[6]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
