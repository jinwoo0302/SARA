import os
import argparse
import json
import time
import torch
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# ==========================================
from hooks.hook import patch_layers, SARAHook
from hooks.hicache_hook import HiCacheHook, HiCacheSARAHook
from methods.methods import get_rank_strategy

try:
    from metrics.evaluate import compute_audio_metrics, compute_image_metrics
except ImportError:
    compute_audio_metrics, compute_image_metrics = None, None

try:
    from configs.config import MODEL_CONFIGS, AUDIO_MODELS, IMAGE_MODELS, load_pipeline
except ImportError:
    MODEL_CONFIGS, AUDIO_MODELS, IMAGE_MODELS, load_pipeline = {}, [], [], None

import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices("GPU")
if gpus:
    try:
        tf.config.experimental.set_visible_devices([], "GPU")
    except RuntimeError as e:
        print(e)


def seed_everything(seed=42):
    import random
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def prepare_eval_samples(model_type, base_path, limit=None):
    is_img = model_type in IMAGE_MODELS
    samples = []

    if is_img:
        print(">>> Loading COCO Captions for Image Model...")
        coco_path = os.path.join(base_path, "coco2014", "annotations", "captions_val2014.json")
        with open(coco_path, "r") as f:
            coco = json.load(f)
        seen = set()
        for ann in coco["annotations"]:
            img_id = ann["image_id"]
            if img_id in seen:
                continue
            seen.add(img_id)
            samples.append({"id": str(img_id), "caption": ann["caption"]})
            if limit and len(samples) >= limit:
                break
    else:
        print(">>> Loading AudioCaps Captions for Audio Model...")
        csv_path = os.path.join(base_path, "audiocaps", "csv_files", "test.csv")
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            cap_col = "caption_1" if "caption_1" in df.columns else "caption"
            if pd.isna(row.get(cap_col)):
                continue
            samples.append(
                {"id": str(row["file_name"]).replace(".wav", ""), "caption": str(row[cap_col])}
            )
            if limit and len(samples) >= limit:
                break

    return samples


def infer_hicache_targets(model_type, pipe):
    component_mapping = {
        "stable-audio": ["attn1", "attn2", "ff"],
        "tangoflux": ["attn", "mlp"],
        "sdxl": ["attn1", "attn2", "ff"],
        "sd3": ["attn", "ff"],
        "pixart-sigma": ["attn1", "attn2", "ff"],
        "qwen-image": ["attn", "mlp"],
        "default": ["attn", "ff", "mlp"],
    }

    components = component_mapping.get(model_type, component_mapping["default"])
    target_model = getattr(pipe, "unet", getattr(pipe, "transformer", getattr(pipe, "model", pipe)))

    target_block_class = None
    for _, module in target_model.named_modules():
        has_target = any(hasattr(module, comp.split(".")[0]) for comp in components)
        if has_target and module.__class__.__name__ not in [
            target_model.__class__.__name__,
            "ModuleList",
            "Sequential",
        ]:
            target_block_class = module.__class__
            break

    if target_block_class is None:
        raise ValueError(
            f"Failed to auto-detect HiCache block class for model_type={model_type}. "
            f"Please add a manual override."
        )

    return target_block_class, components


def build_hicache_block_name_map(components, model_type=None):
    if model_type == "sd3":
        return {
            "attn": "img_attn",
            "ff": "img_mlp",
            "ff_context": "txt_mlp",
        }

    block_name_map = {}
    for comp in components:
        comp_l = comp.lower()
        if "attn1" in comp_l:
            block_name_map[comp] = "img_attn"
        elif "attn2" in comp_l:
            block_name_map[comp] = "txt_attn"
        elif "mlp" in comp_l or "ff" in comp_l:
            block_name_map[comp] = "img_mlp"
        else:
            block_name_map[comp] = comp

    return block_name_map


def main():
    parser = argparse.ArgumentParser(description="SARA + HiCache: Unified Multimodal Evaluation (Audio & Image)")
    parser.add_argument("--mode", type=str, default="base",
                        choices=["base", "maxrank_base", "fixed", "ours4", "ours2", "dp", "dp_r_k", "ours2_r_k", "sawtooth"])
    parser.add_argument("--model_type", type=str, default="stable-audio")
    parser.add_argument("--model_id", type=str, default=None)
    parser.add_argument("--base_path", type=str, default=os.environ.get("SARA_DATA", "data"))
    parser.add_argument("--exp_name", type=str, default="dynamic_svd_hicache")
    parser.add_argument("--c_val", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--min_rank", type=int, default=32)
    parser.add_argument("--max_rank", type=int, default=128)
    parser.add_argument("--sample_limit", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--guidance_scale", type=float, default=None)
    parser.add_argument("--num_skip", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--negative_prompt", type=str, default="low quality, noise, mono, distorted")

    # HiCache args
    parser.add_argument("--use_hicache", action="store_true", help="Enable HiCache")
    parser.add_argument("--hicache_method", type=str, default="HiCache",
                        choices=["Taylor", "HiCache", "GroupedTaylor"],
                        help="Official cache method name")
    parser.add_argument("--hicache_interval", type=int, default=6)
    parser.add_argument("--hicache_max_order", type=int, default=2)
    parser.add_argument("--hicache_first_enhance", type=int, default=3)
    parser.add_argument("--hicache_scale", type=float, default=0.5)
    parser.add_argument("--hicache_verbose", action="store_true")

    args = parser.parse_args()
    seed_everything(args.seed)
    gen_device = "cuda" if torch.cuda.is_available() else "cpu"
    is_img = args.model_type in IMAGE_MODELS

    m_cfg = MODEL_CONFIGS[args.model_type] if args.model_type in MODEL_CONFIGS else {}
    model_id = args.model_id if args.model_id else m_cfg.get("model_id", "stabilityai/stable-audio-open-1.0")
    steps = args.steps if args.steps else m_cfg.get("default_steps", 100)
    sr = m_cfg.get("sample_rate", 44100)

    timestamp = time.strftime("%m%d_%H%M")
    hicache_tag = ""
    if args.use_hicache:
        hicache_tag = f"_hicache-{args.hicache_method}_i{args.hicache_interval}_o{args.hicache_max_order}_h{args.hicache_scale}"

    exp_folder_name = (
        f"{timestamp}_{args.model_type}_r{args.min_rank}-{args.max_rank}"
        f"_c{args.c_val}_skip{args.num_skip}_s{args.sample_limit}_steps{steps}{hicache_tag}"
    )

    save_dir = os.path.join(".", "experiments", args.model_type, args.mode, exp_folder_name)
    os.makedirs(save_dir, exist_ok=True)

    media_save_dir = os.path.join(save_dir, "imgs" if is_img else "wavs")
    os.makedirs(media_save_dir, exist_ok=True)

    eval_samples = prepare_eval_samples(args.model_type, args.base_path, args.sample_limit)
    id2text_dict = {s["id"]: s["caption"] for s in eval_samples}

    pipe, _ = load_pipeline(args.model_type, gen_device)
    if args.mode != "base":
        cache_name = os.path.join(os.environ.get("SARA_CACHE", "cache"), f"svd_cache_{args.model_type}_r{args.max_rank or 768}.pt")
        _, final_cache = patch_layers(
            pipe,
            max_rank=args.max_rank or 768,
            min_rank=args.min_rank,
            target_modules="auto",
            cache_path=cache_name,
        )

    # 2. Strategy
    strategy = get_rank_strategy(
        args.mode,
        args.min_rank,
        args.max_rank or 768,
        model_name=args.model_type,
        num_steps=steps,
    )

    def get_pipe_kwargs(prompts, neg_prompts, i_seed):
        kwargs = {
            "prompt": prompts,
            "num_inference_steps": steps,
            "guidance_scale": args.guidance_scale or m_cfg.get("guidance_scale", 7.0),
        }

        if not is_img:
            length_param = m_cfg.get("length_param", "audio_end_in_s")
            kwargs[length_param] = 10.0

        if m_cfg.get("is_diffusers", True):
            if not is_img:
                kwargs["negative_prompt"] = neg_prompts
            kwargs["generator"] = torch.Generator(gen_device).manual_seed(i_seed)
        else:
            kwargs["seed"] = i_seed
        return kwargs

    hicache_hook = None
    hicache_target_block_class = None
    hicache_components = None
    hicache_block_name_map = None

    if args.use_hicache:
        hicache_target_block_class, hicache_components = infer_hicache_targets(args.model_type, pipe)
        hicache_block_name_map = build_hicache_block_name_map(hicache_components)

        hicache_hook = HiCacheHook(
            pipe=pipe,
            method=args.hicache_method,
            model_kwargs={
                "interval": args.hicache_interval,
                "max_order": args.hicache_max_order,
                "first_enhance": args.hicache_first_enhance,
                "hicache_scale": args.hicache_scale,
                "num_steps": steps,
            },
            block_classes=[hicache_target_block_class],
            components_to_wrap=hicache_components,
            block_name_map=hicache_block_name_map,
            verbose=args.hicache_verbose,
            mode=args.mode,
        )

        print(">>> HiCache enabled")
        print(f"    method            : {args.hicache_method}")
        print(f"    interval          : {args.hicache_interval}")
        print(f"    max_order         : {args.hicache_max_order}")
        print(f"    first_enhance     : {args.hicache_first_enhance}")
        print(f"    hicache_scale     : {args.hicache_scale}")
        print(f"    target_block      : {hicache_target_block_class.__name__}")
        print(f"    target_components : {hicache_components}")

    # Warm-up
    print(">>> Running warm-up...")
    warmup_kwargs = get_pipe_kwargs(["warmup"], [args.negative_prompt], args.seed)
    with torch.no_grad():
        if args.use_hicache:
            with HiCacheSARAHook(
                pipe,
                strategy,
                hicache_hook=hicache_hook,
                mode=args.mode,
                num_skip=args.num_skip,
                c_val=args.c_val,
            ) as sara:
                _ = pipe(**warmup_kwargs)
        else:
            with SARAHook(pipe, strategy, mode=args.mode, num_skip=args.num_skip, c_val=args.c_val) as sara:
                _ = pipe(**warmup_kwargs)
    torch.cuda.synchronize()

    total_latency_ms = []
    total_flops = []
    total_rank_histories = []

    print(f">>> Starting generation Mode: {args.mode} | HiCache: {args.use_hicache}")
    for i in tqdm(range(0, len(eval_samples), args.batch_size)):
        batch = eval_samples[i: i + args.batch_size]
        prompts = [s["caption"] for s in batch]
        neg_prompts = [args.negative_prompt] * len(batch)

        pipe_kwargs = get_pipe_kwargs(prompts, neg_prompts, args.seed + i)

        start_evt, end_evt = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        if args.use_hicache and hicache_hook is not None:
            hicache_hook.set_image_idx(i)

        with torch.no_grad():
            if args.use_hicache:
                hook_ctx = HiCacheSARAHook(
                    pipe,
                    strategy,
                    hicache_hook=hicache_hook,
                    mode=args.mode,
                    num_skip=args.num_skip,
                    c_val=args.c_val,
                )
            else:
                hook_ctx = SARAHook(
                    pipe,
                    strategy,
                    mode=args.mode,
                    num_skip=args.num_skip,
                    c_val=args.c_val,
                )

            with hook_ctx as sara:
                start_evt.record()
                output_data = pipe(**pipe_kwargs)

                if is_img:
                    gen_outputs = output_data.images
                elif args.model_type == "tangoflux":
                    gen_outputs = pipe.model.decode(output_data[0]) if isinstance(output_data, tuple) else output_data
                else:
                    gen_outputs = output_data.audios

                end_evt.record()
                torch.cuda.synchronize()

                latency_ms = start_evt.elapsed_time(end_evt) / len(batch)
                total_latency_ms.append(latency_ms)

                if args.mode == "base":
                    do_cfg = (args.guidance_scale or m_cfg.get("guidance_scale", 7.0)) > 1.0
                    current_batch = len(batch) * (2 if do_cfg else 1)

                    if args.model_type == "stable-audio":
                        seq_len = getattr(pipe.transformer.config, "sample_size", 256)
                    elif args.model_type == "tangoflux":
                        seq_len = getattr(pipe.model, "audio_seq_len", 512)
                    elif is_img:
                        seq_len = 1024
                    else:
                        seq_len = 256

                    single_step_flops = sum(m.get_current_flops(current_batch, seq_len) for m in sara.target_modules)
                    flops = (single_step_flops * steps) / len(batch)
                else:
                    flops = sara.total_flops / len(batch)

                total_flops.append(flops)

                if hasattr(sara, "rank_history"):
                    total_rank_histories.append(sara.rank_history)
                else:
                    total_rank_histories.append([])

        for sample_info, gen_out in zip(batch, gen_outputs):
            if is_img:
                gen_out.save(os.path.join(media_save_dir, f"{sample_info['id']}.png"))
            else:
                if torch.is_tensor(gen_out):
                    audio_np = gen_out.detach().cpu().float().numpy()
                else:
                    audio_np = np.array(gen_out)

                if audio_np.ndim == 1:
                    audio_np = audio_np[np.newaxis, :]

                if audio_np.shape[0] < audio_np.shape[1] and audio_np.shape[0] < 10:
                    audio_np_t = audio_np.T
                else:
                    audio_np_t = audio_np

                import pyloudnorm as pyln
                try:
                    audio_np_norm = pyln.normalize.peak(audio_np_t, -1.0)
                except Exception:
                    audio_np_norm = audio_np_t

                sf.write(
                    os.path.join(media_save_dir, f"{sample_info['id']}.wav"),
                    audio_np_norm,
                    sr,
                    subtype="FLOAT",
                )

    # ==========================================
    # ==========================================
    def tensor_to_plain(obj):
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().numpy().tolist()
        elif isinstance(obj, dict):
            return {k: tensor_to_plain(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [tensor_to_plain(i) for i in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    performance_data = {
        "avg_latency_ms": np.mean(total_latency_ms) if total_latency_ms else 0.0,
        "all_latency_ms": total_latency_ms,
        "latency_only_diff": total_latency_ms,
        "avg_flops": np.mean(total_flops) if total_flops else 0.0,
        "all_flops": total_flops,
        "rank_histories": total_rank_histories,
    }

    clean_performance = tensor_to_plain(performance_data)

    data = {
        "mode": args.mode,
        "performance": clean_performance,
        "id2text": id2text_dict,
        "hicache": {
            "enabled": args.use_hicache,
            "method": args.hicache_method if args.use_hicache else None,
            "interval": args.hicache_interval if args.use_hicache else None,
            "max_order": args.hicache_max_order if args.use_hicache else None,
            "first_enhance": args.hicache_first_enhance if args.use_hicache else None,
            "hicache_scale": args.hicache_scale if args.use_hicache else None,
            "target_block_class": hicache_target_block_class.__name__ if hicache_target_block_class else None,
            "target_components": hicache_components,
            "block_name_map": hicache_block_name_map,
        },
    }

    json_path = os.path.join(save_dir, "raw_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

    print(f">>> Raw experiment data saved to: {json_path}")
    print(f"\n>>> Experiment Completed: {save_dir}")


if __name__ == "__main__":
    main()