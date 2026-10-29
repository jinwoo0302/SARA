# hooks/hicache_hook.py

import copy
from typing import Any, Dict, List, Optional, Union, Type, Callable

import torch
import torch.nn as nn

from hicache_lib.hicache_fast_impl import (
    derivative_approximation,
    taylor_formula,
    taylor_cache_init,
)
from hicache_lib.cal_type import cal_type
from hicache_lib.cache_init import cache_init
try:
    from hooks.hook import SARAHook
except ImportError:
    class SARAHook:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass


class HiCacheHook:
    """
    Official HiCache/Taylor-style cache-then-forecast adapter.

    Design:
      - schedule (full vs cache) is decided ONCE per diffusion step
      - wrapped components only read the decided step type
      - in base mode, HiCacheHook itself advances diffusion steps
      - in non-base mode, HiCacheSARAHook advances diffusion steps
    """

    def __init__(
        self,
        pipe,
        method: str = "HiCache",
        model_kwargs: Optional[Dict[str, Any]] = None,
        block_classes: Optional[Union[Type[nn.Module], List[Type[nn.Module]]]] = None,
        components_to_wrap: Optional[List[str]] = None,
        block_name_map: Optional[Dict[str, str]] = None,
        stream_getter: Optional[Callable[[str, tuple, dict], str]] = None,
        verbose: bool = False,
        mode: str = "base",
    ):
        self.pipe = pipe
        self.model = getattr(pipe, "unet", getattr(pipe, "transformer", None))
        if self.model is None:
            raise ValueError("Pipeline must have a 'unet' or 'transformer' attribute.")

        self.mode = mode
        self.method = method
        self.model_kwargs = model_kwargs or {}
        self.block_classes = (
            block_classes
            if isinstance(block_classes, list)
            else ([block_classes] if block_classes is not None else [])
        )
        self.components_to_wrap = components_to_wrap or []
        self.block_name_map = block_name_map or {}
        self.stream_getter = stream_getter
        self.verbose = verbose

        # official cache state
        self.cache_dic, self.current = cache_init(self.method, self.model_kwargs)
        self.cache_dic["current_image_idx"] = 0

        # runtime state
        self.original_forwards: Dict[str, Callable] = {}
        self.current_steps: Dict[str, int] = {}
        self.global_step: int = 0
        self.enabled: bool = False

        # model-level hooks
        self._model_pre_hook = None
        self._model_post_hook = None

    # -------------------------------------------------------------------------
    # lifecycle
    # -------------------------------------------------------------------------
    def __enter__(self):
        self.enable()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disable()

    def enable(self):
        if self.enabled:
            return

        self.enabled = True
        self.reset_state()
        self.wrap_components()

        # Decide step type once per diffusion step
        self._model_pre_hook = self.model.register_forward_pre_hook(
            self._on_model_forward_begin, with_kwargs=True
        )

        # In base mode, HiCache itself must advance diffusion step.
        # In non-base mode, HiCacheSARAHook._post_forward() will do it.
        if self.mode == "base":
            self._model_post_hook = self.model.register_forward_hook(
                self._on_model_forward_end
            )

    def disable(self):
        if not self.enabled:
            return

        self.enabled = False
        self.unwrap_components()

        if self._model_pre_hook is not None:
            self._model_pre_hook.remove()
            self._model_pre_hook = None

        if self._model_post_hook is not None:
            self._model_post_hook.remove()
            self._model_post_hook = None

    def reset_state(self):
        self.cache_dic, self.current = cache_init(self.method, self.model_kwargs)
        self.cache_dic["current_image_idx"] = self.model_kwargs.get("current_image_idx", 0)
        self.current_steps.clear()
        self.global_step = 0

        # shared current state for this diffusion step
        self.current["step"] = 0
        if "activated_steps" not in self.current:
            self.current["activated_steps"] = [0]

    # -------------------------------------------------------------------------
    # model-level step control
    # -------------------------------------------------------------------------
    def _on_model_forward_begin(self, module, args, kwargs):
        """
        Called once per diffusion step, before transformer/unet forward.
        This is the right place to run official cal_type().
        """
        self.current["step"] = self.global_step
        if "activated_steps" not in self.current:
            self.current["activated_steps"] = [0]

        cal_type(self.cache_dic, self.current)

        if self.verbose:
            print(
                f"[HiCache-Step] step={self.global_step:03d} "
                f"type={self.current.get('type', 'full')} "
                f"activated_steps={self.current.get('activated_steps', [])[-3:]}"
            )

    def _on_model_forward_end(self, module, inputs, output):
        """
        In base mode only, one model forward == one diffusion step.
        """
        if self.mode == "base":
            self.step_end()
        return output

    # -------------------------------------------------------------------------
    # public helpers
    # -------------------------------------------------------------------------
    def set_image_idx(self, image_idx: int):
        self.cache_dic["current_image_idx"] = int(image_idx)

    def is_full_global_step(self, step_idx: Optional[int] = None) -> bool:
        """
        Conservative helper for SARA-side rank update logic.
        Replays official cal_type() schedule at diffusion-step granularity.
        """
        step = self.global_step if step_idx is None else int(step_idx)

        tmp_cache, tmp_current = cache_init(self.method, self.model_kwargs)
        tmp_cache["current_image_idx"] = self.cache_dic.get("current_image_idx", 0)
        tmp_current["step"] = 0
        if "activated_steps" not in tmp_current:
            tmp_current["activated_steps"] = [0]

        for s in range(step + 1):
            tmp_current["step"] = s
            cal_type(tmp_cache, tmp_current)

        return tmp_current.get("type", "full") == "full"

    def step_end(self):
        self.global_step += 1
        self.current["step"] = self.global_step

    # -------------------------------------------------------------------------
    # wrapping
    # -------------------------------------------------------------------------
    def wrap_components(self):
        for block_name, block in self.model.named_modules():
            if self.block_classes and not any(isinstance(block, cls) for cls in self.block_classes):
                continue
            self._wrap_block_components(block, block_name)

    def _wrap_block_components(self, block: nn.Module, block_name: str):
        for comp_name in self.components_to_wrap:
            parent_module, attr_name, full_name = self._resolve_component(block, block_name, comp_name)
            if parent_module is None:
                continue

            component = getattr(parent_module, attr_name)
            if not callable(getattr(component, "forward", None)):
                continue

            self.original_forwards[full_name] = component.forward
            component.forward = self._create_wrapped_forward(
                full_name=full_name,
                original_forward=component.forward,
                block_name=block_name,
                comp_name=comp_name,
            )

    def unwrap_components(self):
        for full_name, original_forward in self.original_forwards.items():
            module = self.get_module_by_name(self.model, full_name)
            if module is not None:
                module.forward = original_forward
        self.original_forwards.clear()

    def _resolve_component(self, block: nn.Module, block_name: str, comp_name: str):
        parts = comp_name.split(".")
        parent = block
        for p in parts[:-1]:
            if not hasattr(parent, p):
                return None, None, None
            parent = getattr(parent, p)

        attr_name = parts[-1]
        if not hasattr(parent, attr_name):
            return None, None, None

        full_name = f"{block_name}.{comp_name}"
        return parent, attr_name, full_name

    # -------------------------------------------------------------------------
    # main wrapped forward
    # -------------------------------------------------------------------------
    def _create_wrapped_forward(
        self,
        full_name: str,
        original_forward: Callable,
        block_name: str,
        comp_name: str,
    ):
        def wrapped_forward(*args, **kwargs):
            local_step = self.current_steps.get(full_name, 0)
            self.current_steps[full_name] = local_step + 1

            current = copy.deepcopy(self.current)

            layer_idx = self._parse_layer_index(block_name)
            block_key = self._map_block_name(comp_name)
            stream_key = self._get_stream_name(full_name, args, kwargs)

            current["layer"] = layer_idx
            current["block"] = block_key
            current["model"] = stream_key
            current["stream"] = stream_key
            current["module"] = "%s::%s" % (block_name, block_key)

            if "activated_steps" not in current:
                current["activated_steps"] = [0]

            taylor_cache_init(self.cache_dic, current)

            calc_type = current.get("type", "full")

            if self.verbose:
                print(
                    f"[HiCache] step={self.global_step:03d} "
                    f"layer={current['layer']} block={current['block']} "
                    f"stream={current['model']} type={calc_type}"
                )

            # -----------------------------
            # FULL STEP
            # -----------------------------
            if calc_type == "full":
                out = original_forward(*args, **kwargs)

                if torch.is_tensor(out):
                    derivative_approximation(self.cache_dic, current, out)
                    return out

                # tuple/list of tensors
                if isinstance(out, (tuple, list)):
                    cached_items = []
                    tensor_items = []
                    structure = []

                    for item in out:
                        if torch.is_tensor(item):
                            tensor_items.append(item)
                            structure.append("tensor")
                        else:
                            structure.append("other")
                        cached_items.append(item)

                    if len(tensor_items) > 0:
                        derivative_approximation(self.cache_dic, current, tensor_items[0])

                        for idx_extra, tensor_item in enumerate(tensor_items[1:], start=1):
                            current_extra = copy.deepcopy(current)
                            current_extra["module"] = f"{block_key}__tuple{idx_extra}"
                            current_extra["block"] = f"{block_key}__tuple{idx_extra}"
                            taylor_cache_init(self.cache_dic, current_extra)
                            derivative_approximation(self.cache_dic, current_extra, tensor_item)

                    meta_key = f"{full_name}__tuple_meta"
                    self.cache_dic[meta_key] = {
                        "is_tuple": True,
                        "length": len(out),
                        "structure": structure,
                    }
                    return out

                return out

            # -----------------------------
            # CACHE STEP
            # -----------------------------
            elif calc_type in ("taylor_cache", "grouped_taylor_cache"):
                meta_key = f"{full_name}__tuple_meta"
                tuple_meta = self.cache_dic.get(meta_key, None)

                if tuple_meta is not None and tuple_meta.get("is_tuple", False):
                    restored = []
                    tensor_idx = 0

                    for i, kind in enumerate(tuple_meta["structure"]):
                        if kind == "tensor":
                            if tensor_idx == 0:
                                val = taylor_formula(self.cache_dic, current)
                            else:
                                current_extra = copy.deepcopy(current)
                                current_extra["module"] = f"{block_key}__tuple{tensor_idx}"
                                current_extra["block"] = f"{block_key}__tuple{tensor_idx}"
                                val = taylor_formula(self.cache_dic, current_extra)
                            restored.append(val)
                            tensor_idx += 1
                        else:
                            return original_forward(*args, **kwargs)

                    return tuple(restored)

                cached = taylor_formula(self.cache_dic, current)
                if cached is None:
                    return original_forward(*args, **kwargs)
                return cached

            return original_forward(*args, **kwargs)

        return wrapped_forward

    # -------------------------------------------------------------------------
    # utilities
    # -------------------------------------------------------------------------
    def get_module_by_name(self, model: nn.Module, full_name: str):
        module = model
        for name in full_name.split("."):
            if hasattr(module, name):
                module = getattr(module, name)
            else:
                return None
        return module

    def _parse_layer_index(self, block_name: str) -> int:
        parts = block_name.split(".")
        for token in reversed(parts):
            if token.isdigit():
                return int(token)
        return 0

    def _map_block_name(self, comp_name: str) -> str:
        if comp_name in self.block_name_map:
            return self.block_name_map[comp_name]

        name = comp_name.lower()
        if "attn" in name:
            return "img_attn"
        if "mlp" in name or "ff" in name:
            return "img_mlp"
        return comp_name

    def _get_stream_name(self, full_name: str, args: tuple, kwargs: dict) -> str:
        if self.stream_getter is not None:
            stream = self.stream_getter(full_name, args, kwargs)
            return stream if stream in ("cond", "uncond") else "cond"
        return "cond"


class HiCacheSARAHook(SARAHook):
    """
    SARA + HiCache integration.

    - HiCache decides full/cache at diffusion-step granularity
    - SARA updates rank only on full steps
    - In non-base mode, SARA-side post hook advances HiCache diffusion step
    """

    def __init__(
        self,
        pipe,
        rank_strategy,
        hicache_hook: Optional[HiCacheHook] = None,
        mode: str = "ours",
        num_skip: int = 1,
        c_val: float = 1.0,
    ):
        super().__init__(pipe=pipe, rank_strategy=rank_strategy, mode=mode, num_skip=num_skip, c_val=c_val)
        self.hicache_hook = hicache_hook
        from .edm_tangent import get_prediction_type
        self.prediction_type = get_prediction_type(pipe.scheduler)

    def __enter__(self):
        if self.hicache_hook is not None:
            self.hicache_hook.enable()
        return super().__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb):
        super().__exit__(exc_type, exc_val, exc_tb)
        if self.hicache_hook is not None:
            self.hicache_hook.disable()

    def _post_forward(self, module, *args, **kwargs):
        output = args[-1]
        input_args = args[0] if len(args) > 0 else None

        # -------------------------------------------------
        # -------------------------------------------------
        x_t = None

        if kwargs:
            if 'hidden_states' in kwargs and kwargs['hidden_states'] is not None:
                x_t = kwargs['hidden_states']
            elif 'sample' in kwargs and kwargs['sample'] is not None:
                x_t = kwargs['sample']
            elif 'latents' in kwargs and kwargs['latents'] is not None:
                x_t = kwargs['latents']

        if x_t is None and input_args and isinstance(input_args[0], torch.Tensor):
            x_t = input_args[0]

        # -------------------------------------------------
        # -------------------------------------------------
        noise_pred = output.sample if hasattr(output, 'sample') else (output[0] if isinstance(output, tuple) else output)

        use_cfg = noise_pred.shape[0] > 1 and noise_pred.shape[0] % 2 == 0
        eval_pred = noise_pred.chunk(2)[1] if use_cfg else noise_pred

        if x_t is not None and use_cfg and x_t.shape[0] == noise_pred.shape[0]:
            x_t = x_t.chunk(2)[1]

        if x_t is not None and x_t.shape != eval_pred.shape:
            x_t = None


        noise_pred = output.sample if hasattr(output, "sample") else (
            output[0] if isinstance(output, tuple) else output
        )
        eval_pred = noise_pred.chunk(2)[1] if noise_pred.shape[0] > 1 and noise_pred.shape[0] % 2 == 0 else noise_pred

        scheduler = self.pipe.scheduler
        t_val = None
        if isinstance(input_args, (tuple, list)) and len(input_args) > 1:
            t = input_args[1]
            t_val = t.item() if isinstance(t, torch.Tensor) else t

        try:
            timesteps = scheduler.timesteps
            idx = (
                (timesteps == t_val).nonzero(as_tuple=True)[0][0].item()
                if isinstance(timesteps, torch.Tensor)
                else timesteps.index(t_val)
            )
            sigma_t = (
                float(scheduler.sigmas[idx])
                if hasattr(scheduler, "sigmas")
                else 1.0 - (self.step_idx / len(timesteps))
            )
        except Exception:
            sigma_t = 1.0 - (self.step_idx / 100.0)

        self.prev_r = self.current_opt_r

        is_full = True
        if self.hicache_hook is not None:
            is_full = self.hicache_hook.is_full_global_step(self.step_idx)

        if is_full and (self.step_idx % self.num_skip == 0):
            new_rank = self.rank_strategy.get_rank(
                noise_pred=eval_pred,
                sigma_t=sigma_t,
                c_val=self.c_val,
                x_t=x_t,
                prediction_type=self.prediction_type,
                current_step=self.step_idx,
                device=eval_pred.device,
            )
            for m in self.target_modules:
                m.set_rank(new_rank, mode=self.mode)
            self.current_opt_r = new_rank

        self.step_idx += 1
        if self.hicache_hook is not None:
            self.hicache_hook.step_end()

        return output