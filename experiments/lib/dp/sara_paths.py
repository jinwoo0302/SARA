import os

SARA_ROOT = os.environ.get("SARA_ROOT") or os.path.dirname(os.path.abspath(__file__))

#   $SARA_DATA/coco2017/val2017/*.jpg
#   $SARA_DATA/coco2017/annotations/captions_val2017.json
#   $SARA_DATA/audiocaps/waveforms/test/*.wav
#   $SARA_DATA/audiocaps/csv_files/test.csv
SARA_DATA = os.environ.get("SARA_DATA") or os.path.join(SARA_ROOT, "DB")

SARA_CACHE = os.environ.get("SARA_CACHE") or os.path.join(SARA_ROOT, "cache")
SARA_RESULTS = os.environ.get("SARA_RESULTS") or os.path.join(SARA_ROOT, "results")

COCO_ROOT = os.path.join(SARA_DATA, "coco2017")
COCO_VAL_IMAGES = os.path.join(COCO_ROOT, "val2017")
COCO_CAPTIONS = os.path.join(COCO_ROOT, "annotations", "captions_val2017.json")
AUDIOCAPS_ROOT = os.path.join(SARA_DATA, "audiocaps")
AUDIOCAPS_WAV_TEST = os.path.join(AUDIOCAPS_ROOT, "waveforms", "test")
AUDIOCAPS_CSV_TEST = os.path.join(AUDIOCAPS_ROOT, "csv_files", "test.csv")

CONDA_ROOT = os.environ.get("CONDA_ROOT") or os.path.expanduser("~/miniconda3")

HOME = os.environ.get("HOME") or os.path.expanduser("~")


def describe():
    for k in ("SARA_ROOT", "SARA_DATA", "SARA_CACHE", "SARA_RESULTS",
              "COCO_VAL_IMAGES", "COCO_CAPTIONS",
              "AUDIOCAPS_WAV_TEST", "AUDIOCAPS_CSV_TEST"):
        v = globals()[k]
        mark = "OK " if os.path.exists(v) else "missing"
        print(f"  [{mark}] {k:20s} = {v}")


if __name__ == "__main__":
    print("SARA paths:")
    describe()
