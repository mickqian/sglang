"""Online NVFP4: which linears are quantized, and the quantized GEMM itself."""

import unittest
from types import SimpleNamespace

import torch

from sglang.multimodal_gen.runtime.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization import (
    ONLINE_QUANTIZATIONS,
    get_quantization_config,
)
from sglang.multimodal_gen.runtime.layers.quantization.nvfp4_online import (
    NVFP4OnlineConfig,
    NVFP4OnlineLinearMethod,
    default_exclusion_reason,
    quantize_weight_nvfp4,
)

_GROUP = SimpleNamespace(world_size=1, rank_in_group=0)


def _blackwell() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] >= 10


class TestDefaultExclusions(unittest.TestCase):
    def test_block_linears_are_quantized(self):
        for prefix in (
            "blocks.3.to_q",  # Wan
            "blocks.3.attn2.to_out",
            "blocks.3.ffn.fc_in",
            "transformer_blocks.7.attn.to_qkv",  # FLUX / Qwen-Image
            "transformer_blocks.7.img_mlp.net.2",
            "single_transformer_blocks.2.proj_mlp",
            "layers.11.feed_forward.w13",  # Z-Image
            "noise_refiner.0.attention.to_out.0",
        ):
            with self.subTest(prefix=prefix):
                self.assertIsNone(default_exclusion_reason(prefix))

    def test_layers_outside_blocks_keep_precision(self):
        for prefix in (
            "proj_out",
            "x_embedder",
            "condition_embedder.time_modulation.linear",
            "time_text_embed.timestep_embedder.linear_1",
            "all_x_embedder.2-1",
            "norm_out.linear",
        ):
            with self.subTest(prefix=prefix):
                self.assertEqual(default_exclusion_reason(prefix), "outside blocks")

    def test_modulation_inside_blocks_keeps_precision(self):
        for prefix in (
            "transformer_blocks.0.img_mod.1",  # Qwen-Image
            "transformer_blocks.0.norm1.linear",  # FLUX.1
            "transformer_blocks.0.norm1_context.linear",
            "single_transformer_blocks.0.norm.linear",
            "layers.0.adaLN_modulation.0",  # Z-Image
            "double_blocks.0.img_mod.linear",  # HunyuanVideo
        ):
            with self.subTest(prefix=prefix):
                self.assertEqual(default_exclusion_reason(prefix), "modulation")

    def test_norm_suffixes_are_not_modulation(self):
        self.assertIsNone(default_exclusion_reason("blocks.0.norm_q_proj"))


class TestNVFP4OnlineConfig(unittest.TestCase):
    def test_registered_as_online_method(self):
        self.assertIn("nvfp4", ONLINE_QUANTIZATIONS)
        self.assertIs(get_quantization_config("nvfp4"), NVFP4OnlineConfig)

    def _method(self, config, prefix, in_features=64, out_features=32):
        layer = ReplicatedLinear(
            in_features,
            out_features,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix=prefix,
        )
        return layer.quant_method

    def test_selection_and_reasons(self):
        config = NVFP4OnlineConfig(ignored_layers=["attn2"])
        self.assertIsInstance(
            self._method(config, "blocks.0.to_q"), NVFP4OnlineLinearMethod
        )
        self.assertIsInstance(
            self._method(config, "blocks.0.attn2.to_q"), UnquantizedLinearMethod
        )
        self.assertIsInstance(self._method(config, "proj_out"), UnquantizedLinearMethod)
        self.assertIsInstance(
            self._method(config, "blocks.0.ffn.fc_in", in_features=72),
            UnquantizedLinearMethod,
        )
        self.assertEqual(config.selected, ["blocks.0.to_q"])
        self.assertEqual(config.skipped["ignored"], ["blocks.0.attn2.to_q"])
        self.assertEqual(config.skipped["outside blocks"], ["proj_out"])

    def test_default_exclusions_can_be_disabled(self):
        config = NVFP4OnlineConfig(default_exclusions=False)
        self.assertIsInstance(self._method(config, "proj_out"), NVFP4OnlineLinearMethod)

    def test_weights_load_in_checkpoint_dtype(self):
        layer = MergedColumnParallelLinear(
            64,
            [32, 32],
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=NVFP4OnlineConfig(),
            prefix="blocks.0.w13",
            tp_group=_GROUP,
        )
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertEqual(tuple(layer.weight.shape), (64, 64))


E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _dequantize(packed, block_scales, global_scale):
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(
        packed.shape[0], -1
    )
    magnitude = torch.tensor(E2M1, device=packed.device)[(codes & 7).long()]
    values = torch.where(codes >= 8, -magnitude, magnitude)
    return values * block_scales.float().repeat_interleave(16, dim=1) * global_scale


@unittest.skipUnless(_blackwell(), "NVFP4 GEMM needs compute capability 10.0+")
class TestNVFP4OnlineGemm(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_weight_round_trip_is_within_fp4_error(self):
        weight = (torch.randn(256, 512, device="cuda") * 0.02).bfloat16()
        packed, block_scales, global_scale = quantize_weight_nvfp4(weight)
        restored = _dequantize(packed, block_scales, global_scale)
        error = (restored - weight.float()).norm() / weight.float().norm()
        self.assertLess(error.item(), 0.12)

    def test_gemm_matches_fake_quant_reference(self):
        """The kernel path must equal Q(x) @ Q(W)^T up to accumulation order."""
        weight = (torch.randn(256, 512, device="cuda") * 0.02).bfloat16()
        x = torch.randn(64, 512, device="cuda").bfloat16()
        x[:, :4] *= 40  # DiT activations carry a few large channels
        layer = ReplicatedLinear(
            512,
            256,
            bias=True,
            params_dtype=torch.bfloat16,
            quant_config=NVFP4OnlineConfig(default_exclusions=False),
            prefix="blocks.0.proj",
        ).cuda()
        layer.weight.data.copy_(weight)
        torch.nn.init.normal_(layer.bias, std=0.1)
        layer.quant_method.process_weights_after_loading(layer)
        output, _ = layer(x)

        reference = torch.nn.functional.linear(
            _dequantize(*quantize_weight_nvfp4(x)),
            _dequantize(*quantize_weight_nvfp4(weight)),
            layer.bias.float(),
        )
        error = (output.float() - reference).norm() / reference.norm()
        self.assertLess(error.item(), 1e-2)
        self.assertEqual(layer.weight.dtype, torch.uint8)


if __name__ == "__main__":
    unittest.main()
