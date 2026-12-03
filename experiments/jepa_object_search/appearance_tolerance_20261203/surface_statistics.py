"""Describe displayed color on the four verified masks without inferring true surface reflectance."""
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'native_color_hold_20261203'))
import fixed_appearance as archive


def main():
    mask_file, = (archive.OLD / 'trials/cue_queue').glob('*/cue_actual_masks_private.npz')
    results = []
    with np.load(mask_file) as masks:
        for (action, _, mid, _, _), (data, _, proposal, _, _) in zip(archive.FIXED, archive.frozen_inputs()):
            pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            mask = masks[f"{proposal['frame_id']}_{mid}"].astype(bool)
            assert pixels.shape[:2] == mask.shape and mask.any()
            lab = cv2.cvtColor(pixels.astype(np.float32)/255, cv2.COLOR_BGR2LAB)[mask]
            median = np.median(lab, axis=0)
            results.append(dict(action=action, pixels=int(mask.sum()), L_median=round(float(median[0]), 2),
                                a_median=round(float(median[1]), 2), b_median=round(float(median[2]), 2)))
    archive.write(HERE / 'mask_color_statistics.json', dict(color_space='OpenCV float sRGB to CIELAB D65',
                                                            componentwise_pixel_medians=results))
    print(results)


if __name__ == '__main__':
    main()
