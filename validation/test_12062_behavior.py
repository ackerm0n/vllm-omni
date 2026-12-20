from dataclasses import replace
import pytest
from tests.diffusion.offloader.test_plan_resolver import _StagedComponentPipeline, _config, resolve_offload_plan, OffloadPlan

def resolve(pipe, count):
    return resolve_offload_plan(pipe, _config({"text_encoder"}, resident_layers_by_component={"text_encoder": count})).encoders[0]

def test_rank_without_encoder():
    pipe = _StagedComponentPipeline()
    pipe.text_encoder.is_loaded = False
    pipe._offload_plan = replace(pipe._offload_plan, resident_encoder_block_attrs={"text_encoder": ("text_model.layers",)})
    assert resolve(pipe, 0).stacks == ()
    assert resolve(pipe, 2).stacks == ()

def test_whole_module_request():
    pipe = _StagedComponentPipeline()
    pipe._offload_plan = OffloadPlan(on_demand_component_paths=frozenset({"text_encoder"}))
    assert resolve(pipe, 0).stacks == ()
    with pytest.raises(ValueError,match="resident_layers"):
        resolve(pipe, 2)

def test_old_positional():
    allowed = frozenset({"text_encoder"})
    plan = OffloadPlan(frozenset(), {}, {}, frozenset(), {}, {}, allowed)
    assert plan.encoder_dlo_weight_replication == allowed
