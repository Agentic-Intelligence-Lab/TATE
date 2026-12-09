"""Clone EEF datasets with real wrist cameras disabled; never overwrite parents."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_asset(src, dst):
    if Path(src).suffix == ".mp4":
        try:
            os.link(src, dst)
            return dst
        except OSError:
            pass
    return shutil.copy2(src, dst)


def build(source):
    dest = source.with_name(source.name + "_head_only")
    staging = dest.with_name(dest.name + ".building")
    if dest.exists() or staging.exists():
        raise FileExistsError(f"Refusing to overwrite {dest} or {staging}")
    info = read(source / "meta/info.json")
    assert info["features"]["policy.image_mask"]["names"] == ["head", "left", "right"]
    originals = {p.relative_to(source): digest(p) for p in source.rglob("*")
                 if p.is_file() and p.suffix != ".mp4"}
    shutil.copytree(source, staging, copy_function=copy_asset)
    counts = {"ego": {"episodes": 0, "frames": 0}, "real": {"episodes": 0, "frames": 0}}
    changed_rows = 0
    tables = sorted((source / "data").rglob("*.parquet"))
    assert len(tables) == info["total_episodes"]
    for path in tables:
        rel = path.relative_to(source)
        old = pq.read_table(path)
        domain = np.asarray(old["policy.domain"].to_pylist())
        assert len(domain) and len(np.unique(domain)) == 1 and domain[0] in (0, 1)
        mask = np.asarray(old["policy.image_mask"].to_pylist(), dtype=bool)
        desired = mask.copy()
        desired[domain == 1] = [True, False, False]
        # Ego already has head-only input; reject any unexpected source variant.
        assert np.all(desired == [True, False, False])
        changed_rows += int(np.any(mask != desired, axis=1).sum())
        new = old
        if not np.array_equal(mask, desired):
            field = old.schema.field("policy.image_mask")
            new = old.set_column(old.schema.get_field_index(field.name), field,
                                 pa.array(desired.tolist(), type=field.type))
            pq.write_table(new, staging / rel, compression="zstd")
        persisted = pq.read_table(staging / rel)
        assert persisted.schema.equals(old.schema)
        for key in old.column_names:
            expected = new[key] if key == "policy.image_mask" else old[key]
            assert persisted[key].equals(expected), (rel, key)
        group = "ego" if domain[0] == 0 else "real"
        counts[group]["episodes"] += 1
        counts[group]["frames"] += len(old)
    frames = sum(v["frames"] for v in counts.values())
    assert frames == info["total_frames"]
    policy = dict(parent=str(source), variant="head_only", image_mask=[True, False, False],
                  image_mask_order=["head", "left", "right"],
                  implementation="real policy.image_mask override; ego unchanged; wrist tensors zeroed by ArxEefInputs",
                  stored_videos="unchanged; hardlinked where supported")
    info["arx_eef"]["camera_ablation"] = policy
    write(staging / "meta/info.json", info)
    provenance = read(staging / "cotrain_provenance.json")
    assert provenance["counts"] == counts
    provenance["camera_ablation"] = policy
    provenance["image_mask_counts"] = dict(head_left_right=0, head_only=frames,
                                            head_left=0, head_right=0, none=0)
    write(staging / "cotrain_provenance.json", provenance)
    modified = {Path("meta/info.json"), Path("cotrain_provenance.json")}
    for manifest in staging.glob("*_manifest.json"):
        value = read(manifest)
        if isinstance(value.get("summary"), dict):
            value["summary"]["dataset"] = str(dest)
        value["camera_ablation"] = policy
        write(manifest, value)
        modified.add(manifest.relative_to(staging))
    for rel, sha in originals.items():
        assert digest(source / rel) == sha, ("parent changed", rel)
        if rel not in modified and rel.suffix != ".parquet":
            assert digest(staging / rel) == sha, rel
    videos = list((source / "videos").rglob("*.mp4"))
    assert len(videos) == info["total_videos"]
    for path in videos:
        out = staging / path.relative_to(source)
        assert os.path.samefile(path, out) or digest(path) == digest(out)
    report = dict(dataset=str(dest), parent=str(source), status="passed", counts=counts,
                  episodes=len(tables), frames=frames, changed_mask_rows=changed_rows,
                  videos=len(videos), checks=["all rows head-only", "all non-mask columns unchanged",
                  "ego masks unchanged", "metadata counts consistent", "videos unchanged",
                  "parent non-video checksums unchanged", "state/action statistics unchanged"])
    write(staging / "head_only_validation.json", report)
    staging.rename(dest)
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    for source in args.sources:
        build(source.resolve())
