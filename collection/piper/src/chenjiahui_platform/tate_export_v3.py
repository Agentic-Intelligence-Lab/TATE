"""Publish a LeRobot v3 dataset compatible with the ARX Data Station schema.

Runs only AFTER the passive collector has closed. No camera, CAN or robot imports.
Uses the host's existing official LeRobot v3 writer in a separate interpreter;
the original v2 capture, real timestamps and review files remain untouched.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from fractions import Fraction
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile
from datetime import datetime, timezone


SCHEMA = 'tate.lerobot_v3_arx8090.v1'
CAMERAS = {'head': 'head', 'left_wrist': 'left', 'right_wrist': 'right'}
VECTOR_NAMES = [*(f'left_joint_{i}' for i in range(1, 7)), 'left_gripper',
                *(f'right_joint_{i}' for i in range(1, 7)), 'right_gripper']
DEPENDENCIES = {
    'lerobot_dataset.py': '99f1a79d00daa7ab4c37bc807e8a550246a0f8d966a9367b34c2b6bd782a0573',
    'video_utils.py': '14d2a05dae010e7f434927619b21e1afea103b3e016e7c301c25bcc9f2b41b6e',
    'utils.py': '23de1ed626f626643dc459ddc7909ceb658137ccc6b476e49ffa85a343cb81ef',
    'compute_stats.py': '941dd3c6d0f14704e95123c9a9c49270b2b5ea589f712b734adb4ee03b8736b2',
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def checked_file(root: Path, relative: str) -> Path:
    part = Path(relative)
    if part.is_absolute() or '..' in part.parts:
        raise ValueError(f'Unsafe dataset path: {relative}')
    path = root / part
    current = root
    for name in part.parts:
        current = current / name
        if current.is_symlink():
            raise ValueError(f'Symlink in dataset input: {current}')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def export_dataset(source: Path, destination: Path) -> dict:
    # Heavy imports use the dedicated, existing v3 interpreter, never the GUI process.
    import av
    import numpy as np
    from PIL import Image
    import pyarrow.parquet as pq
    from lerobot.datasets import lerobot_dataset as writer_module
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    source = source.expanduser().resolve(strict=True)
    destination = destination.expanduser().absolute()
    if '..' in destination.parts or any(p.is_symlink() for p in (destination, *destination.parents)):
        raise ValueError('Export destination cannot contain traversal or symbolic links')
    destination = destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('Capture and export directories must be separate')
    dependency_root = Path(writer_module.__file__).resolve().parent
    if writer_module.CODEBASE_VERSION != 'v3.0':
        raise RuntimeError('This exporter requires the reviewed official LeRobot v3 writer')
    for name, expected in DEPENDENCIES.items():
        if digest(dependency_root / name) != expected:
            raise RuntimeError(f'LeRobot v3 dependency changed; review before exporting: {name}')
    info = json.loads(checked_file(source, 'meta/info.json').read_text())
    if info['codebase_version'] != 'v2.1' or info['fps'] != 30:
        raise ValueError('Expected original Piper v2.1 capture at configured 30 FPS')
    for key in ('observation.state', 'action'):
        feature = info['features'][key]
        if feature['shape'] != [14] or feature['names'] != VECTOR_NAMES:
            raise ValueError(f'Unexpected Piper state/action order: {key}')
    episodes = jsonl(checked_file(source, 'meta/episodes.jsonl'))
    if not episodes or len(episodes) != info['total_episodes']:
        raise ValueError('Capture episode metadata is empty or incomplete')
    files = {name: digest(checked_file(source, name)) for name in
             ('meta/info.json', 'meta/tasks.jsonl', 'meta/episodes.jsonl')}
    layouts = []
    for index, episode in enumerate(episodes):
        if episode['episode_index'] != index or len(episode['tasks']) != 1:
            raise ValueError('Expected contiguous episodes with one prompt each')
        fmt = {'episode_index': index, 'episode_chunk': index // info['chunks_size']}
        data_name = info['data_path'].format(**fmt)
        videos = {role: info['video_path'].format(video_key=f'observation.images.{role}', **fmt)
                  for role in CAMERAS}
        for name in (data_name, *videos.values()):
            files[name] = digest(checked_file(source, name))
        layouts.append((episode, data_name, videos))
    fingerprint = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / f'.{destination.name}.export.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = destination / 'tate_export.json'
        if destination.exists():
            if not manifest_path.is_file() or manifest_path.is_symlink():
                raise ValueError('Refusing to replace an output without a TATE export manifest')
            previous = json.loads(manifest_path.read_text())
            if previous.get('schema') != SCHEMA or previous.get('source') != str(source):
                raise ValueError('Existing export belongs to a different capture')
            if previous.get('source_sha256') == fingerprint:
                return previous

        # Set exact ARX encoder options in this child process only. Official LeRobot
        # still manages all dataset files, indices, task tables and statistics.
        def encode_rgb(imgs_dir, video_path, fps, **_kwargs):
            images = sorted(Path(imgs_dir).glob('frame-*.png'))
            if not images:
                raise ValueError('Cannot encode an empty episode')
            with av.open(str(video_path), mode='w', format='mp4') as container:
                stream = container.add_stream('libx264', rate=fps,
                    options={'g': '30', 'crf': '23', 'preset': 'veryfast'})
                with Image.open(images[0]) as image:
                    stream.width, stream.height = image.size
                stream.pix_fmt = 'yuv420p'
                stream.codec_context.thread_count = 4
                stream.time_base = Fraction(1, fps)
                for index, path in enumerate(images):
                    with Image.open(path) as image:
                        frame = av.VideoFrame.from_image(image.convert('RGB'))
                    frame.pts = index
                    frame.time_base = Fraction(1, fps)
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)

        original_encoder = writer_module.encode_video_frames
        writer_module.encode_video_frames = encode_rgb
        try:
            with tempfile.TemporaryDirectory(prefix=f'.{destination.name}.staging-', dir=destination.parent) as temp:
                staging = Path(temp) / 'dataset'
                vector = {'dtype': 'float32', 'shape': (14,), 'names': VECTOR_NAMES}
                features = {'observation.state': dict(vector), 'action': dict(vector)}
                for role in CAMERAS.values():
                    features[f'observation.images.{role}'] = {
                        'dtype': 'video', 'shape': (480, 640, 3),
                        'names': ['height', 'width', 'channels']}
                dataset = LeRobotDataset.create(
                    repo_id=f'local/{source.parents[4].name}_{source.name}', root=staging,
                    fps=30, features=features, robot_type='piper', use_videos=True,
                    image_writer_processes=0, image_writer_threads=4,
                    batch_encoding_size=1, vcodec='h264', video_backend='pyav')
                try:
                    for episode, data_name, video_names in layouts:
                        table = pq.read_table(checked_file(source, data_name))
                        states = np.asarray(table['observation.state'].to_pylist(), dtype=np.float32)
                        actions = np.asarray(table['action'].to_pylist(), dtype=np.float32)
                        if states.shape != (episode['length'], 14) or actions.shape != states.shape:
                            raise ValueError('Parquet vector dimensions or episode length do not match')
                        if not np.isfinite(states).all() or not np.isfinite(actions).all():
                            raise ValueError('Non-finite state/action values')
                        if len(states) > 1 and not np.allclose(actions[:-1], states[1:], atol=1e-8, rtol=0):
                            raise ValueError('Capture action does not match the next observation')
                        # Match the ARX recorder: final action repeats the final state.
                        actions[-1] = states[-1]
                        with ExitStack() as stack:
                            streams = {role: stack.enter_context(av.open(str(checked_file(source, name))))
                                       for role, name in video_names.items()}
                            decoders = {role: stream.decode(video=0) for role, stream in streams.items()}
                            for index in range(len(states)):
                                frame = {'observation.state': states[index], 'action': actions[index],
                                         'task': episode['tasks'][0]}
                                for role, decoder in decoders.items():
                                    try:
                                        rgb = next(decoder).to_ndarray(format='rgb24')
                                    except StopIteration as exc:
                                        raise ValueError(f'Video is shorter than parquet: {role}') from exc
                                    if rgb.shape != (480, 640, 3):
                                        raise ValueError(f'Unexpected camera resolution: {role}')
                                    frame[f'observation.images.{CAMERAS[role]}'] = np.ascontiguousarray(rgb)
                                # Official writer creates timestamp = frame_index / 30.
                                dataset.add_frame(frame)
                            for role, decoder in decoders.items():
                                if next(decoder, None) is not None:
                                    raise ValueError(f'Video is longer than parquet: {role}')
                        dataset.save_episode(parallel_encoding=False)
                finally:
                    dataset.stop_image_writer()
                    dataset.finalize()
                # Runtime validation is part of a future explicit export, never development setup.
                loaded = LeRobotDataset(repo_id=dataset.repo_id, root=staging, video_backend='pyav')
                if loaded.num_episodes != len(episodes) or len(loaded) != info['total_frames']:
                    raise ValueError('LeRobot v3 reload counts do not match capture')
                if loaded.meta.info['codebase_version'] != 'v3.0':
                    raise ValueError('Writer produced a non-v3 dataset')
                del loaded
                # Recheck capture fingerprints before publishing, in case another writer changed it.
                for name, expected in files.items():
                    if digest(checked_file(source, name)) != expected:
                        raise ValueError('Capture changed during export; output not published')
                manifest = {'schema': SCHEMA, 'source': str(source), 'source_sha256': fingerprint,
                    'source_files': files, 'total_episodes': len(episodes),
                    'total_frames': info['total_frames'], 'camera_mapping': CAMERAS,
                    'reference': 'ARX Data Station :8090, cola1103, LeRobot v3.0',
                    'writer_dependencies': DEPENDENCIES,
                    'created_at': datetime.now(timezone.utc).isoformat(),
                    'timing': 'CFR 30 FPS; timestamp=frame_index/30; original timing retained in source',
                    'action': 'next observed state, final action repeats final state',
                    'robot_type': 'piper', 'joint_units': 'rad', 'gripper_units': 'm',
                    'encoding': {'codec': 'h264', 'pix_fmt': 'yuv420p', 'g': 30, 'crf': 23, 'preset': 'veryfast'}}
                (staging / 'tate_export.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
                backup = None
                if destination.exists():
                    backup = destination.with_name(destination.name+'.backup-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f'))
                    destination.rename(backup)
                try:
                    staging.rename(destination)
                except BaseException:
                    if backup is not None:
                        backup.rename(destination)
                    raise
                # Earlier exports are retained as backups; raw captures are never changed.
                return manifest
        finally:
            writer_module.encode_video_frames = original_encoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--destination', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(export_dataset(args.source, args.destination), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
