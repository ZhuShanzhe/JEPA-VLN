"""Apply both frozen heads to the exact same new held-out renders."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
FIRST=HERE.parent/'native_bound_review_20261203'
sys.path.insert(0,str(FIRST))
from train_color_head import metrics
from learned_color_head import color_features,score


def main():
    cv2.setNumThreads(1)
    folder=HERE/'color_training_private'
    rows=[r for r in (json.loads(s) for s in (folder/'manifest.jsonl').read_bytes().splitlines()) if r['split']=='test']
    feat=[color_features((folder/r['rgb']).read_bytes(),cv2.imread(str(folder/r['mask']),0)>0)[0] for r in rows]
    results={}
    for name,stage in [('first',FIRST),('second',HERE)]:
        model=json.loads((stage/'color_head.json').read_bytes())
        p=np.asarray([float(score(model,v)) if v is not None else np.nan for v in feat])
        results[name]=metrics(rows,p,model['reject'],model['accept'])
    (HERE/'paired_holdout.json').write_text(json.dumps(results,indent=2))
    print(results)


if __name__=='__main__':main()
