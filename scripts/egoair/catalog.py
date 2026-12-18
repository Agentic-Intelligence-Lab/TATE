"""Reviewed recordings for the December pilot. Unseen IDs require review."""
import argparse
import json
from pathlib import Path
from scripts.egoair.geometry import Episode

# Reviewed by RGB-left first frame. Never infer labels from an open-ended time range.
SESSIONS = {
    'cola': ('20261217', '113345 113418 113439 113505 113528 113552 113619 113704 113746 113808'),
    'bowl': ('20261217', '115243 115446 115542 115658 115759 115843 120023 120057 120137 120217 '
             '120255 120332 120407 120451 120522 120554 120631 120717 120808 120849 120926 '
             '121007 121056 121143 121221 121251 121329 121407 121442 121513 121543 121621 '
             '121655 121736 121812 121844 121938 122024 122109'),
    'drawer': ('26004340_20261218', '174819 175142 175250 175341 175408 175442 175509 175535 '
               '175602 175631 175700 175743 175810 175835 175900 175924 180040 180102 180124'),
    'cube': ('26004340_20261218', '180603 180619 180634 180650 180704 180717 180736 180753 '
             '180807 180823 180838 180854 180909 180926 180942')
}
TESTS = {'episode_20261217_112223','episode_20261217_112309'}


def catalog(root, extra):
    labels = {f'episode_{prefix}_{time}':task for task,(prefix,times) in SESSIONS.items()
              for time in times.split()}
    for name,task in extra.items():
        if name in labels or task not in SESSIONS or name in TESTS:
            raise ValueError(f'invalid new label {name} {task}')
        labels[name] = task
    groups = {task:[] for task in SESSIONS}
    pending = {}
    for path in sorted(root.glob('episode_*')):
        if path.name in TESTS:
            continue
        if path.name not in labels:
            pending[path.name] = 'needs task review'
            continue
        try:
            Episode(path)
        except (OSError,ValueError,KeyError) as e:
            pending[path.name] = str(e)
            continue
        groups[labels[path.name]].append(path.name)
    return groups,pending


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--extra',type=Path)
    args = p.parse_args()
    groups,pending = catalog(args.root,json.loads(args.extra.read_text()) if args.extra else {})
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/'tasks.json').write_text(json.dumps(groups,indent=2))
    (args.out/'pending.json').write_text(json.dumps(pending,indent=2))
    print({k:len(v) for k,v in groups.items()},'pending',pending)
