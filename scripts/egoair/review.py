"""Apply explicit RGB-left review annotations to derived caches only."""
from pathlib import Path
import argparse
import json
import numpy as np

# Inclusive close and exclusive release in original RGB-left frame indices.
ANNOTATIONS = {
    "episode_20261217_113746": ("left", 440, 530),
}


def apply(cache, dest):
    dest.mkdir(parents=True,exist_ok=True)
    log = {}
    for path in sorted(cache.glob("episode_*.npz")):
        out = dest/path.name
        if path.stem not in ANNOTATIONS:
            if not out.exists():
                out.symlink_to(path.resolve())
            continue
        with np.load(path) as archive:
            z = dict(archive)
        side,start,end = ANNOTATIONS[path.stem]
        k = int(side=="right")
        mask = (z["frame_index"]>=start)&(z["frame_index"]<end)&z["valid"][:,k]
        if not mask.any() or not np.all(z["grasp"][mask,k]==0):
            raise ValueError("Unexpected input for review annotation")
        z["grasp"][mask,k] = 1
        log[path.stem] = dict(side=side,close_frame=start,release_frame=end,
                              changed=int(mask.sum()),source="manual RGB-left review")
        np.savez_compressed(out,**z)
    (dest/"annotations.json").write_text(json.dumps(log,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("dest",type=Path)
    args = parser.parse_args()
    apply(args.cache,args.dest)
