"""Offline smoke case for public H3 layer options. Uses the original encoder methods, hook backends and stager."""
from types import SimpleNamespace
import os
import pytest, torch
from torch import nn
from tests.diffusion.offloader.helpers import _SingleBlockModel, patch_offload_runtime
from vllm_omni.platforms import current_omni_platform
from vllm_omni.diffusion.offloader import OffloadConfig, OffloadStrategy, LayerWiseOffloadBackend, DistributedLayerwiseOffloadBackend
from vllm_omni.diffusion.offloader.module_residency import PinnedModuleStager
from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline, image_plan
from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder

class TinyImagePipeline(MiniMaxH3Pipeline):
    _dit_modules = ["transformer"]
    _encoder_modules = ["text_encoder"]
    _vae_modules = ["vae"]
    _resident_modules = []
    _offload_plan = image_plan

def setup_model():
    pipe = TinyImagePipeline()
    pipe.vae = nn.Linear(4, 4)
    pipe.transformer = _SingleBlockModel(num_blocks=4)
    enc = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
    nn.Module.__init__(enc)
    enc.device_target = torch.device("cpu")
    enc.vision = nn.Module()
    enc.vision.patch_embed = nn.Linear(4, 4)
    enc.vision.blocks = nn.ModuleList(nn.Linear(4,4) for _ in range(2))
    enc.text_model = nn.Module()
    enc.text_model.block_offloader = None
    enc.text_model.embed_tokens = nn.Embedding(8,4)
    enc.text_model.layers = nn.ModuleList(nn.Linear(4,4) for _ in range(50))
    pipe.text_encoder = enc.to(dtype=torch.bfloat16)
    return pipe

def od_options(k, distributed):
    opts = {"text_encoder":{"weight_transfer":"rank-local","resident_layers":k}}
    if distributed:
        opts["dit"] = {"weight_transfer":"rank-local", "resident_layers":2}
    return SimpleNamespace(diffusion_offload_config={"mode":"layer","components":list(opts),"pin_memory":False,"layer_options":opts},
                           dlo_chunk_size_mb=64, parallel_config=SimpleNamespace(data_parallel_size=1))

def run_tiny_input(enc, n):
    x = enc.text_model.embed_tokens(torch.tensor([[n,n+1]]))
    if n % 2:
        x = enc.vision.patch_embed(x)
        for block in enc.vision.blocks:
            x = block(x)
    for block in enc.text_model.layers:
        x = (block(x) + x) * 0.75
    return x

def check_states(enc, k):
    blocks = list(enc.vision.blocks) + list(enc.text_model.layers[k:])
    assert len(enc._omni_layerwise_hooks) == len(blocks)
    for block in blocks:
        assert block.weight.untyped_storage().nbytes() == 0
    for block in enc.text_model.layers[:k]:
        assert block.weight.untyped_storage().nbytes() > 0
        assert getattr(block, "_hook_registry", None) is None

@pytest.mark.parametrize("k", [0,44,50])
@pytest.mark.parametrize("distributed",[False,True])
def test_h3_lifecycle(monkeypatch,k,distributed):
    torch.manual_seed(987)
    patch_offload_runtime(monkeypatch, current_omni_platform, synchronize=True)
    pipe = setup_model()
    pipe.od_config = od_options(k,distributed)
    if os.environ.get("H3_EXPECT_REJECTION") == "1" and k:
        with pytest.raises(ValueError, match="currently supports only the 'dit' component"):
            OffloadConfig.from_od_config(pipe.od_config)
        return
    config = OffloadConfig.from_od_config(pipe.od_config)
    cls = DistributedLayerwiseOffloadBackend if distributed else LayerWiseOffloadBackend
    assert config.strategy == (OffloadStrategy.DISTRIBUTED_LAYER_WISE if distributed else OffloadStrategy.LAYER_WISE)
    backend = cls(config, torch.device("cpu"))
    enc = pipe.text_encoder
    expected_weights = {name: param.detach().clone() for name,param in pipe.named_parameters()}
    with torch.inference_mode():
        expected_outputs = {n:run_tiny_input(enc, n).clone() for n in (0,1,2)}
        assert all(torch.isfinite(y).all() for y in expected_outputs.values())
        backend.enable(pipe)
        try:
            check_states(enc,k)
            stager = None
            for n in (0,1,2):
                with pipe._component_on_device(enc):
                    assert isinstance(enc._omni_non_block_stager, PinnedModuleStager)
                    if stager is None:
                        stager = enc._omni_non_block_stager
                    assert enc._omni_non_block_stager is stager and stager.loaded
                    assert enc._omni_non_block_modules() == [enc.vision.patch_embed, enc.text_model.embed_tokens]
                    assert torch.equal(run_tiny_input(enc,n),expected_outputs[n])
                assert not stager.loaded
                check_states(enc,k)
                if n==1:
                    with pytest.raises(RuntimeError,match="test abort"):
                        with pipe._component_on_device(enc):
                            enc.vision.blocks[0](torch.ones(1,4,dtype=torch.bfloat16))
                            raise RuntimeError("test abort")
                    assert not stager.loaded
                    check_states(enc,k)
        finally:
            backend.disable()
        assert not enc._omni_layerwise_enabled
        for name,param in pipe.named_parameters():
            assert torch.equal(param, expected_weights[name]), name
        assert torch.equal(run_tiny_input(enc,1), expected_outputs[1])
