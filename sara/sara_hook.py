import time
import torch

from sara.dynamic_linear import DynamicHybridLinear

class SARAHook:
    """
    Context manager that injects the SARA (dynamic rank) logic into a diffusers pipeline.
    """
    def __init__(self, pipe, rank_strategy, mode="ours", num_skip=1, c_val=1.0):
        self.pipe = pipe
        # Extract unet or transformer depending on the pipeline type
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

        self.reset_metrics()

    def reset_metrics(self):
        """Reset the metrics collected for each inference run."""
        self.step_idx = 0
        self.total_flops = 0.0
        self.rank_history = []

        # Timing metrics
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
        # 1. Base mode: no hooks
        if self.mode == "base":
            for m in self.target_modules:
                m.set_rank(self.current_opt_r, mode="base")

            print(f">>> Running in BASE mode: Hooks disabled for pure performance.")
            torch.cuda.synchronize() # wait for prior work to finish
            self.start_time = time.time()
            return self

        # 2. Ours mode: measurement includes the algorithm overhead (hook execution time)
        self._pre_hook = self.model.register_forward_pre_hook(self._pre_forward, with_kwargs=True)
        self._post_hook = self.model.register_forward_hook(self._post_forward, with_kwargs=True)

        torch.cuda.synchronize() # wait until ready
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Synchronize at the actual end of computation
        torch.cuda.synchronize()
        self.end_time = time.time()
        self.total_latency = (self.end_time - self.start_time) * 1000 # convert to ms

        # Remove hooks
        if self._pre_hook is not None:
            self._pre_hook.remove()
        if self._post_hook is not None:
            self._post_hook.remove()

        # Print result summary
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
        """[Ours only] Right before the forward pass: apply the dynamic rank and accumulate FLOPs."""
        self.rank_history.append(self.current_opt_r)

        sample = None

        if kwargs:
            if 'hidden_states' in kwargs and kwargs['hidden_states'] is not None:
                sample = kwargs['hidden_states']
            elif 'sample' in kwargs and kwargs['sample'] is not None:
                sample = kwargs['sample']
            elif 'latents' in kwargs and kwargs['latents'] is not None:
                sample = kwargs['latents']

        # Fallback in case the sample arrived as a positional argument
        if sample is None and args and isinstance(args[0], torch.Tensor):
            sample = args[0]

        if sample is not None:
            B = sample.shape[0]
            # Handle 3D (B, L, D) or 4D (B, C, H, W)
            seq_len = sample.shape[1] if sample.dim() == 3 else (sample.shape[2] * sample.shape[3] if sample.dim() == 4 else 1)
            self.total_flops += sum(m.get_current_flops(B, seq_len) for m in self.target_modules)
        else:
            print(f"[Warning] FLOPs will be 0. args len: {len(args)}, kwargs keys: {list(kwargs.keys()) if kwargs else 'None'}")

    def _sync_sigma_state(self):
        """Update the sigma_max running statistic on steps where no decision is computed,
        so the noise-scaled penalty sees the same state as the per-step formulation."""
        try:
            scheduler = self.pipe.scheduler
            if hasattr(scheduler, "sigmas") and self.step_idx < len(scheduler.sigmas):
                sig = float(scheduler.sigmas[self.step_idx])
            elif hasattr(scheduler, "timesteps"):
                sig = 1.0 - (self.step_idx / max(len(scheduler.timesteps), 1))
            else:
                sig = 1.0 - (self.step_idx / 100.0)
        except Exception:
            sig = 1.0 - (self.step_idx / 100.0)
        self.rank_strategy.sigma_max = max(self.rank_strategy.sigma_max, sig)

    def _post_forward(self, module, args, kwargs, output):
        """[Ours only] Right after the forward pass: decide the rank applied from the next step.

        The decision is computed only on apply steps (step_idx % num_skip == 0). In the
        per-step formulation, decisions computed on the remaining steps were discarded
        without affecting subsequent ranks, so skipping their computation leaves the
        decision sequence unchanged; only the sigma_max statistic is kept in sync.
        """
        if self.step_idx % self.num_skip != 0:
            self._sync_sigma_state()
            self.step_idx += 1
            return output

        input_args = args

        # Extract the tensor used for the rank decision from the output (noise_pred)
        noise_pred = output.sample if hasattr(output, 'sample') else (output[0] if isinstance(output, tuple) else output)
        # CFG handling: use only the conditional half for the rank computation
        eval_pred = noise_pred.chunk(2)[1] if noise_pred.shape[0] > 1 and noise_pred.shape[0] % 2 == 0 else noise_pred

        # Current sigma_t: from the timestep argument, positional (UNet) or keyword (DiT)
        scheduler = self.pipe.scheduler
        t_val = None

        if input_args is not None and len(input_args) > 1:
            t = input_args[1]
            t_val = t.detach().flatten()[0].item() if isinstance(t, torch.Tensor) else t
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
            timesteps = scheduler.timesteps
            idx = (timesteps == t_val).nonzero(as_tuple=True)[0][0].item() if isinstance(timesteps, torch.Tensor) else timesteps.index(t_val)
            if hasattr(scheduler, "sigmas"):
                sigma_t = float(scheduler.sigmas[idx])
            else:
                sigma_t = 1.0 - (self.step_idx / len(timesteps))
        except Exception:
            if t_val is not None:
                sigma_t = float(t_val)
            else:
                # No timestep reachable: fall back to the schedule-position proxy.
                scheduler = self.pipe.scheduler
                if hasattr(scheduler, "sigmas") and self.step_idx < len(scheduler.sigmas):
                    sigma_t = float(scheduler.sigmas[self.step_idx])
                else:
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
