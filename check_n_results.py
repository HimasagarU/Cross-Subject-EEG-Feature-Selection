import json, glob, zipfile
for f in sorted(glob.glob('Features_SAM40/Biomarker/Classifier_Training/TrainingLogs/*.zip')):
    with zipfile.ZipFile(f) as z:
        try:
            data = json.loads(z.read('fold_complete.json').decode())
            print(f"{f}: {data.get('n_results', 0)}")
        except Exception as e:
            print(f"{f}: ERROR {e}")
