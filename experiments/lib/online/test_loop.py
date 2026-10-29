import os
import json
import warnings

try:
    from metrics.evaluate import compute_audio_metrics, compute_image_metrics
except ImportError:
    print("Error: metrics.evaluate not found")
    compute_audio_metrics, compute_image_metrics = None, None

warnings.filterwarnings("ignore")

TARGET_AUDIO = ["tangoflux", "stable-audio", "audioldm2"]
TARGET_IMAGE = ["sd3", "sdxl", "pixart-sigma"]
TARGET_ALL = TARGET_AUDIO + TARGET_IMAGE

def run_evaluations(base_dir):
    if not os.path.exists(base_dir):
        print(f"Error: Directory {base_dir} does not exist.")
        return

    if compute_audio_metrics is None or compute_image_metrics is None:
        return

    print(f"🔍 Searching in: {base_dir}")
    print(f"🎯 Targets: {TARGET_ALL}")
    print("-" * 50)

    for root, dirs, files in os.walk(base_dir):
        matched_model = None
        for t in TARGET_ALL:
            if t in root:
                matched_model = t
                break
                
        if not matched_model:
            continue

        is_audio = "wavs" in dirs
        is_image = "imgs" in dirs
        
        if not (is_audio or is_image):
            continue
            
        exp_path = root
        
        summary_file = os.path.join(exp_path, "summary_results.json")
        if os.path.exists(summary_file):
            print(f"⏭️  Skipping (Already evaluated): {os.path.basename(exp_path)}")
            continue
        
        modal_type = "Audio" if is_audio else "Image"
        gen_dir = os.path.join(exp_path, "wavs" if is_audio else "imgs")
        
        id2text = None
        raw_results_path = os.path.join(exp_path, "raw_results.json")
        raw_data = {}
        if os.path.exists(raw_results_path):
            with open(raw_results_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
                id2text = raw_data.get("id2text", None)
            
        print(f"🚀 Running {modal_type} Evaluation on: {exp_path}")
        print(f"   └─ Target Model: {matched_model}")
        
        try:
            if is_audio:
                metrics = compute_audio_metrics(gen_dir=gen_dir, model_type=matched_model, id2text=id2text)
            else:
                metrics = compute_image_metrics(gen_dir=gen_dir)
                
            summary_data = {
                "model": matched_model,
                "mode": raw_data.get("mode", "unknown"),
                "metrics": metrics
            }
            
            if "performance" in raw_data:
                summary_data["performance"] = raw_data["performance"]

            with open(summary_file, "w", encoding="utf-8") as f:
                json.dump(summary_data, f, indent=4, ensure_ascii=False)
                
            print(f"✅ Successfully finished. Metrics: {metrics}")
            
        except Exception as e:
            print(f"❌ Error occurred while processing {exp_path}: {e}")
        except KeyboardInterrupt:
            print("\nTerminated by user.")
            return

        print("-" * 50)

if __name__ == "__main__":
    TARGET_DIR = "./experiments"

    run_evaluations(TARGET_DIR)