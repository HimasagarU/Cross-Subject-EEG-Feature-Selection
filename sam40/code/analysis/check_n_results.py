import json, glob, zipfile, os

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))

ZIPS_DIR = os.path.join(DATASET_ROOT, "runs", "loso_standard", "zips", "*.zip")

for f in sorted(glob.glob(ZIPS_DIR)):
    with zipfile.ZipFile(f) as z:
        try:
            data = json.loads(z.read('fold_complete.json').decode())
            print(f"{os.path.basename(f)}: {data.get('n_results', 0)}")
        except Exception as e:
            print(f"{os.path.basename(f)}: ERROR {e}")
