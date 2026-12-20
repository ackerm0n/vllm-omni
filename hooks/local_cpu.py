"""Load the selected revision's offloader without installing the vLLM server."""
import ast
import logging
import math
from pathlib import Path
import sys
from types import ModuleType

import torch


def module(name, **attrs):
    mod = ModuleType(name)
    mod.__path__ = [str(Path.cwd() / name.replace(".", "/"))]
    vars(mod).update(attrs)
    sys.modules[name] = mod
    if "." in name:
        parent, child = name.rsplit(".", 1)
        if parent not in sys.modules:
            module(parent)
        setattr(sys.modules[parent], child, mod)
    return mod


def load_function(mod, name):
    path = Path(mod.__name__.replace(".", "/") + ".py")
    fn = next(n for n in ast.parse(path.read_text()).body if getattr(n, "name", None) == name)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), vars(mod))


module("vllm.logger", init_logger=logging.getLogger)
module("vllm_omni.platforms", current_omni_platform=torch.cpu)
module("vllm_omni.diffusion.offloader")
module("vllm_omni.diffusion.models")
hooks = module("vllm_omni.diffusion.hooks")
from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook

hooks.HookRegistry, hooks.ModelHook = HookRegistry, ModelHook
data = module("vllm_omni.diffusion.data", OmniDiffusionConfig=object, math=math)
load_function(data, "validate_dlo_host_registration_options")
# This experiment never selects the unified weight stack.
load_function(module("vllm_omni.diffusion.weight_management.startup"), "is_unified")
