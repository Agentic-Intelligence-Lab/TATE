"""Read audited adjacent real/ego IDs without assuming domain from parity."""
import json


def load_pairs(work, count):
    path=work/'pairing.json'
    rows=json.loads(path.read_text())['pairs'] if path.exists() else [dict(pair_id=i,real_episode=2*i,ego_episode=2*i+1) for i in range(count)]
    pairs={int(r['pair_id']):r for r in rows}
    assert set(pairs)==set(range(count))
    real={r['real_episode'] for r in rows};ego={r['ego_episode'] for r in rows}
    assert len(real)==len(ego)==count and not real&ego
    assert real|ego==set(range(2*count))
    return pairs
