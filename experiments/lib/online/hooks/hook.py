import time
import torch
import torch.nn as nn
import json

from .DynamicLinear import DynamicHybridLinear, patch_layers

class SARAHook:
    def __init__(self, pipe, rank_strategy, mode="ours", num_skip=1, c_val=1.0):
        self.pipe = pipe
        self.model = getattr(pipe, "unet", getattr(pipe, "transformer", None))
        if self.model is None:
            raise ValueError("Pipeline must have a 'unet' or 'transformer' attribute.")
            
        self.rank_strategy = rank_strategy
        self.mode = mode
        self.num_skip = num_skip
        self.c_val = c_val
        self.target_modules = [m for m in self.model.modules() if isinstance(m, DynamicHybridLinear)]
        
        self._pre_hook = None
        self._post_hook = None
        
        if not self.target_modules and mode != "base":
            print("Warning: No DynamicHybridLinear modules found. Did you run patch_layers()?")
        
        from .edm_tangent import get_prediction_type
        self.prediction_type = get_prediction_type(pipe.scheduler)

        self.reset_metrics()

    def reset_metrics(self):
        self.step_idx = 0
        self.total_flops = 0.0
        self.rank_history = []
        
        self.start_time = 0.0
        self.end_time = 0.0
        self.total_latency = 0.0 
        
        if self.rank_strategy:
            self.current_opt_r = self.rank_strategy.max_rank if self.mode == 'base' else self.rank_strategy.max_rank
        else:
            self.current_opt_r = 128
        
        self.prev_r = self.current_opt_r

    def __enter__(self):
        self.reset_metrics()
        init_r = int(self.rank_strategy.max_rank) if self.rank_strategy else 128
        for m in self.target_modules:
            m.set_rank(init_r, mode="base")
        if self.mode == "base":
            for m in self.target_modules:
                m.set_rank(self.current_opt_r, mode="base")
            
            print(f">>> Running in BASE mode: Hooks disabled for pure performance.")
            torch.cuda.synchronize()
            self.start_time = time.time()
            return self

        self._pre_hook = self.model.register_forward_pre_hook(self._pre_forward, with_kwargs=True)
        self._post_hook = self.model.register_forward_hook(self._post_forward, with_kwargs=True)
        
        torch.cuda.synchronize()
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        torch.cuda.synchronize() 
        self.end_time = time.time()
        self.total_latency = (self.end_time - self.start_time) * 1000

        if self._pre_hook is not None:
            self._pre_hook.remove()
        if self._post_hook is not None:
            self._post_hook.remove()

        avg_rank = sum(self.rank_history) / len(self.rank_history) if self.rank_history else 0
        print("\n" + "="*50)
        print(f"      SARA INFERENCE REPORT [{self.mode.upper()}]")
        print("-" * 50)
        print(f"Total Latency:    {self.total_latency:.2f} ms")
        print(f"Total FLOPs:      {self.total_flops / 1e12:.4f} TFLOPs")
        print(f"Average Rank:     {avg_rank:.1f}")
        print(f"Total Steps:      {self.step_idx}")
        print("="*50 + "\n")

    def _pre_forward(self, module, args, kwargs):
        self.rank_history.append(self.current_opt_r)

        sample = None
        
        if kwargs:
            if 'hidden_states' in kwargs and kwargs['hidden_states'] is not None:
                sample = kwargs['hidden_states']
            elif 'sample' in kwargs and kwargs['sample'] is not None:
                sample = kwargs['sample']
            elif 'latents' in kwargs and kwargs['latents'] is not None:
                sample = kwargs['latents']

        if sample is None and args and isinstance(args[0], torch.Tensor):
            sample = args[0]

        if sample is not None:
            B = sample.shape[0]
            seq_len = sample.shape[1] if sample.dim() == 3 else (sample.shape[2] * sample.shape[3] if sample.dim() == 4 else 1)
            self.total_flops += sum(m.get_current_flops(B, seq_len) for m in self.target_modules)
        else:
            print(f"[Warning] FLOPs will be 0. args len: {len(args)}, kwargs keys: {list(kwargs.keys()) if kwargs else 'None'}")

    def _post_forward(self, module, args, kwargs, output):
        input_args = args

        # -------------------------------------------------
        # -------------------------------------------------
        noise_pred = output.sample if hasattr(output, 'sample') else (output[0] if isinstance(output, tuple) else output)

        use_cfg = noise_pred.shape[0] > 1 and noise_pred.shape[0] % 2 == 0
        eval_pred = noise_pred.chunk(2)[1] if use_cfg else noise_pred

        # -------------------------------------------------
        # -------------------------------------------------
        scheduler = self.pipe.scheduler
        t_val = None

        if len(input_args) > 1:
            t = input_args[1]
            t_val = t.item() if isinstance(t, torch.Tensor) else t
        if t_val is None:
            for key in ["timestep", "timesteps", "t", "time_step"]:
                if key in kwargs:
                    t = kwargs[key]
                    if isinstance(t, torch.Tensor):
                        t_val = t.detach().flatten()[0].item()
                    else:
                        t_val = t
                    break
        
        try:
            if hasattr(scheduler, "sigmas") and self.step_idx < len(scheduler.sigmas):
                sigma_t = float(scheduler.sigmas[self.step_idx])
            elif hasattr(scheduler, "timesteps"):
                sigma_t = 1.0 - (self.step_idx / max(len(scheduler.timesteps), 1))
            else:
                sigma_t = 1.0 - (self.step_idx / 100.0)
        except Exception:
            sigma_t = 1.0 - (self.step_idx / 100.0)

        self.prev_r = self.current_opt_r

        new_rank = self.rank_strategy.get_rank(
            noise_pred=eval_pred,
            sigma_t=sigma_t,
            c_val=self.c_val,
            current_step=self.step_idx,
            device=eval_pred.device
        )

        if self.step_idx % self.num_skip == 0:
            for m in self.target_modules:
                m.set_rank(new_rank, mode=self.mode)
            self.current_opt_r = new_rank

        self.step_idx += 1
        return output