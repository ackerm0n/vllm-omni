"""CPU-only import shims. No changes to offloader, tests, or their conftest."""
import ast, gc, importlib, logging, math, sys, tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from uuid import uuid4
import torch
import pytest

root = Path.cwd()
sys.path.insert(0, str(root))
def module(name, **attributes):
    mod = ModuleType(name)
    location = root / name.replace(".", "/")
    mod.__path__ = [str(location)]
    mod.__file__ = str(location / "__init__.py")
    vars(mod).update(attributes)
    sys.modules[name] = mod
    if "." in name:
        parent, attr = name.rsplit(".", 1)
        if parent not in sys.modules:
            module(parent)
        setattr(sys.modules[parent], attr, mod)
    return mod

def unavailable(*args, **kwargs):
    raise NotImplementedError("Unavailable on macOS CPU")

def extract(module, attr):
    source = root / (module.__name__.replace(".", "/") + ".py")
    parsed = ast.parse(source.read_text())
    for part in attr.split("."):
        parsed = next(node for node in parsed.body if getattr(node, "name", None) == part)
    exec(compile(ast.Module(body=[parsed], type_ignores=[]),str(source),"exec"), vars(module))

module("vllm.logger", init_logger=logging.getLogger)
module("vllm.utils.network_utils", get_file_store_init_method=lambda: f"file://{tempfile.gettempdir()}/vllm_dist_{uuid4().hex}")
module("vllm.utils.platform_utils", is_pin_memory_available=lambda: False)
module("vllm.distributed.parallel_state", model_parallel_is_initialized=lambda:False, get_tp_group=unavailable)
module("vllm.model_executor.models.utils", WeightsMapper=type("WeightsMapper",(),{}))
module("vllm.model_executor.utils", get_packed_modules_mapping=unavailable)
platform = SimpleNamespace(device_type="cpu", is_cuda=lambda: False, is_rocm=lambda: False, is_xpu=lambda: False,
    is_available=lambda: True, supports_cpu_offload=lambda:False, get_free_memory=unavailable, empty_cache=lambda:None, synchronize=torch.cpu.synchronize,
    Stream=torch.cpu.Stream, Event=torch.cpu.Event, current_stream=torch.cpu.current_stream, stream=torch.cpu.stream)
module("vllm.platforms", current_platform=platform)
module("vllm_omni.platforms",current_omni_platform=platform)
module("vllm_omni.diffusion.distributed")
hooks = module("vllm_omni.diffusion.hooks")
from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook
hooks.HookRegistry, hooks.ModelHook = HookRegistry, ModelHook
data = module("vllm_omni.diffusion.data", math=math, OmniDiffusionConfig=unavailable)
extract(data, 'validate_dlo_host_registration_options')
worker = module("vllm_omni.diffusion.worker.diffusion_worker", sys=sys, gc=gc, logger=logging.getLogger("worker"),
     shutdown_kv_connector=lambda:None, destroy_distributed_env=unavailable)
extract(worker, 'DiffusionWorker.shutdown')
worker.DiffusionWorker = type('DiffusionWorker', (), {'shutdown':worker.shutdown})

if "clear_process_weight_stack" in worker.shutdown.__code__.co_names:
    from vllm_omni.diffusion.weight_management.startup import clear_process_weight_stack, is_unified
    worker.is_unified = is_unified
    worker.clear_process_weight_stack = clear_process_weight_stack
module("vllm.model_executor.layers.linear",LinearBase=torch.nn.Module, UnquantizedLinearMethod=type("UnquantizedLinearMethod",(),{}))
module("vllm.model_executor.layers.quantization.base_config",QuantizationConfig=type("QuantizationConfig",(),{}))
module("vllm_omni.diffusion.layers.norm", RMSNorm=torch.nn.RMSNorm)
h3 = module("vllm_omni.diffusion.models.minimax_h3")
# Avoid importing the full image/video pipeline. Import the real encoder.py directly.
from vllm_omni.diffusion.models.minimax_h3 import encoder
assert encoder.MiniMaxH3Qwen3VLEncoder.load_to_device.__code__.co_filename.endswith('minimax_h3/encoder.py')

from contextlib import contextmanager
from vllm_omni.diffusion.offloader.config import offload_streams_blocks, should_offload_component, TEXT_ENCODER_COMPONENT
from vllm_omni.diffusion.offloader.offload_plan import OffloadPlan
pipe = module(h3.__name__+".pipeline_minimax_h3", nn=torch.nn, contextmanager=contextmanager,logger=logging.getLogger("pipeline"),
              offload_streams_blocks=offload_streams_blocks, should_offload_component=should_offload_component,TEXT_ENCODER_COMPONENT=TEXT_ENCODER_COMPONENT)
methods = ("_component_on_device","_uses_manual_component_offload")
for name in methods: extract(pipe, "MiniMaxH3Pipeline."+name)
h3.MiniMaxH3Pipeline = type("MiniMaxH3Pipeline",(torch.nn.Module,),{key:getattr(pipe,key) for key in methods})
# Original image plan expression, without importing the full transformer and media stack.
image_path = root/"vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3_image.py"
image_class = next(node for node in ast.parse(image_path.read_text()).body if getattr(node,"name",None)=="MiniMaxH3ImagePipeline")
plan = next(stmt.value for stmt in image_class.body if isinstance(stmt,ast.AnnAssign) and stmt.target.id=="_offload_plan")
h3.image_plan = eval(compile(ast.Expression(plan),str(image_path),"eval"),{"OffloadPlan":OffloadPlan,"TEXT_ENCODER_COMPONENT":TEXT_ENCODER_COMPONENT})

image_module = module(h3.__name__+".pipeline_minimax_h3_image")
attrs = {stmt.target.id:ast.literal_eval(stmt.value) for stmt in image_class.body if isinstance(stmt,ast.AnnAssign) and stmt.target.id in ("_dit_modules","_encoder_modules","_vae_modules")}
image_module.MiniMaxH3ImagePipeline = type("MiniMaxH3ImagePipeline",(h3.MiniMaxH3Pipeline,),dict(attrs, _offload_plan=h3.image_plan, _resident_modules=[]))
tests = "tests/diffusion/offloader/"
targets = [tests+'test_'+s+'.py' for s in ('plan_resolver','layerwise_backend','backend_plan_contract','legacy_flag_readers')]
targets += [tests+'test_distributed_layerwise_backend.py::'+s for s in ('TestDistributedComponentSelection','TestConfigValidation','TestPinnedResidentLayerGroup')]
targets += ["tests/diffusion/models/minimax_h3/test_minimax_h3_dlo_lifecycle.py::test_encoder_non_block_children_use_one_shared_snapshot_stager"]
targets += ["tests/diffusion/models/minimax_h3/test_minimax_h3_dlo_lifecycle.py::"+s for s in ("test_manual_component_failure_forces_retained_cache_release","test_manual_component_offload_failure_forces_retained_cache_release")]
if "test_encoder_resident_layers_survive_repeated_staging" in (root/"tests/diffusion/models/minimax_h3/test_minimax_h3_dlo_lifecycle.py").read_text():
    targets += ["tests/diffusion/models/minimax_h3/test_minimax_h3_dlo_lifecycle.py::test_encoder_resident_layers_survive_repeated_staging"]
raise SystemExit(pytest.main(['-c', str(root / 'pyproject.toml'), '-o','addopts=', '-o','asyncio_default_fixture_loop_scope=function','--strict-markers', '--strict-config', '--confcutdir=tests/diffusion', '-p','no:cacheprovider','-q', '-rs',*(sys.argv[1:] or targets)]))
