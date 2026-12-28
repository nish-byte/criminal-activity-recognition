import numpy as np

def draw_union_boxes(pair_rois, size=27):
    """
    Stub implementation for STTran.

    Args:
        pair_rois: numpy array of shape [N, 8]
                   [x1,y1,x2,y2, x1b,y1b,x2b,y2b] for each pair
        size: int, spatial mask resolution (paper uses 27)

    Returns:
        masks: numpy array of shape [N, 2, size, size]
               here just dummy zeros (centered around 0 after -0.5)
    """
    if pair_rois is None:
        return np.zeros((0, 2, size, size), dtype=np.float32)

    num_pairs = pair_rois.shape[0]
    # dummy masks: all zeros → after "- 0.5" they become -0.5 everywhere
    masks = np.zeros((num_pairs, 2, size, size), dtype=np.float32)
    return masks