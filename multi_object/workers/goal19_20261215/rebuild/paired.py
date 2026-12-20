"""Freeze GT-free paired solver outputs first, then score in a clean interpreter."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import re
import sys
from types import SimpleNamespace
from zipfile import ZipFile

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

SCRIPT = Path(__file__).resolve()
D = SCRIPT.parent
B = D.parents[1]
H = B / 'goal17_20261215/rebuild'
PACKAGE = D.parent / 'package/recovery'
INSTALL = PACKAGE / 'installed'
PROOF = D / 'verified.json'
WHEEL_SHA = 'd4cc58103d57c9294f5f1cfb926aef121e02538b2ac598e0561d3e3906f57c82'
PROOF_SHA = '36ddfb7d0dd7f31913804b9e26757e960e49089b40b10a7401783c21244b32fd'
EARLY_WHEEL = 'd9dd36a3b844cadff371e4e7030709a85ac2af5e0f1cc7044526718d66580363'
OLD_WHEEL = '8b5709797a461df43671ed88963ebee70e30f4c31a630f60eaaf88c670f860bf'
OLD_PROOF = '842c9ac4882f68f9b8fd83f9065713b0a1ec807526dc5f345638464c1e9b37a1'
EVAL_SHA = '98fbab6af87b29929e057051bc899d516400ea0d37967234f8ee7d0898c6ce28'
SOLVED = D / 'solved.json'
PAIRED = D / 'paired.json'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(path, expected):
    assert sha(path) == expected, path
    return path


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    data = json.dumps(value, allow_nan=False)
    with path.open('x') as stream:
        stream.write(data)
    print(path.name, sha(path), flush=True)


def pool(n):
    return ProcessPoolExecutor(n, mp_context=multiprocessing.get_context('fork'))


def load(folder, row):
    from cog4d.contracts import PairMatchRequest
    from cog4d.grounding import HypothesisData
    with np.load(check(folder / 'cache.npz', row['cache']), allow_pickle=False) as arrays:
        metadata = json.loads(arrays['metadata'].tobytes())
        x, y, w = [arrays[k] for k in ('x', 'y', 'w')]
    hs = []
    start = 0
    for r in metadata:
        end = start + r.pop('size')
        r.pop('retry', None)
        r['render_request'] = PairMatchRequest.from_dict(r['render_request'])
        hs.append(HypothesisData(**r, canonical_points=x[start:end],
                                 scene_points=y[start:end], weights=w[start:end]))
        start = end
    assert len(hs) == row['hypotheses'] and start == len(w) == len(x) == len(y) == row['points']
    assert len({(h.frame_index, h.candidate_index) for h in hs}) == len(hs)
    return tuple(hs)


def solve_batches(batches, cfg):
    from cog4d.grounding import solve_track_grounding
    poses, logs = {}, []
    for batch in batches:
        frames = sorted({h.frame_id for h in batch})
        record = dict(frames=frames, converged=False, iterations=None)
        logs.append(record)
        if not batch:
            record['error'] = 'no_candidates'
            continue
        try:
            sol = solve_track_grounding(batch, cfg)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            record['error'] = str(exc)
            continue
        record.update(iterations=int(sol.iterations), converged=bool(sol.converged))
        if sol.converged:
            for o in sol.observations:
                assert o.frame_id in frames and o.frame_id not in poses
                poses[o.frame_id] = dict(scale=sol.shared_scale, rotation=o.pose.rotation.tolist(),
                                         translation=o.pose.translation.tolist(), sha=o.hypothesis_sha256)
    return poses, logs


def solve_one(job):
    name, t, configs = job
    folder = D / name
    path = folder / 'report.json'
    row = read(path)
    s, u = t['scene'], t['uid']
    i = t['index']
    if i in (2, 4):
        mode, script, wheel, proof = 'native', H/'match.py', OLD_WHEEL, OLD_PROOF
        check(H.parent/'native/all.json', OLD_PROOF)
    elif i in (10, 11):
        mode, script, wheel, proof = 'area_support', D/'fixmatch.py', WHEEL_SHA, PROOF_SHA
    else:
        mode, script, wheel, proof = 'area', D/'match.py', EARLY_WHEEL, PROOF_SHA
    assert (row['scene'], row['uid'], row['mode'], row['seed']) == (s, u, mode, 0)
    assert row['wheel'] == wheel and row['proof'] == proof and row['mesh'] == t['mesh']
    native = read(check(B / 'goal10_20261215/match/native/lock.json', read(PROOF)['native']))
    assert row['source_pi3'] == native['scenes'][s]['hash']
    assert row['preparation'] == sha(H / 'preparation.json') == '02ef2a9a41af4bd3f3322cbeb88a0224b09df93d5720847f67e10e6651243f08'
    assert row['script'] == sha(script) and row['grounding'] == asdict(configs['joint'])
    assert row['reference'] == t['preferred']
    check(folder / 'objects' / u / 'canonical.ply', row['mesh'])
    canonical = folder / 'canonical_record.json'
    obj = read(canonical)
    assert obj['mesh']['artifact']['sha256'] == row['mesh'] and obj['random_seed'] == 0
    assert obj['track_uid'] == u and int(obj['actual_reference_frame']) == row['reference']
    hs = load(folder, row)
    groups = defaultdict(list)
    for h in hs:
        assert h.track_uid == u and h.sequence_id == t['seq']
        groups[h.frame_id].append(h)
    assert len(groups) == row['valid']
    frames = [tuple(groups[k]) for k in sorted(groups)]
    poses, logs = {}, {}
    for key, cfg in configs.items():
        poses[key], logs[key] = solve_batches(frames if key.endswith('framewise') else [hs], cfg)
    print(name, s, u, len(hs), {k: len(v) for k, v in poses.items()}, flush=True)
    return dict(s=s, u=u, folder=name, report=sha(path), mesh=row['mesh'], canonical=sha(canonical),
                cache=row['cache'], candidates=len(hs), pairs=row['points'], valid=row['valid'],
                poses=poses, logs=logs)


def solve(args):
    assert not SOLVED.exists()
    wheel = check(next(PACKAGE.glob('*.whl')), WHEEL_SHA)
    with ZipFile(wheel) as z:
        for name in z.namelist():
            if name.startswith('cog4d/') and name.endswith('.py'):
                assert z.read(name) == (INSTALL / name).read_bytes(), name
            if '/share/cog4d/configs/' in name and name.endswith('.yaml'):
                assert z.read(name) == (INSTALL / 'share' / name.split('/share/', 1)[1]).read_bytes(), name
    sys.path.insert(0, str(INSTALL))
    from cog4d.cli import load_full_config
    from cog4d.grounding import solve_track_grounding
    assert Path(sys.modules[solve_track_grounding.__module__].__file__).is_relative_to(INSTALL)
    cfg = load_full_config('full_pi3_area', INSTALL / 'share/cog4d/configs').grounding
    assert (cfg.selection_algorithm, cfg.max_iterations) == ('direct_completion_balanced_v1', 32)
    original = replace(cfg, selection_algorithm='direct_current_state_argmin_v1', max_iterations=8)
    configs = dict(joint=cfg, framewise=cfg, original_joint=original, original_framewise=original)
    plan = read(check(PROOF, PROOF_SHA))['rows']
    assert [t['index'] for t in plan] == list(range(16))
    assert not args.override
    def folder(i):
        if i in (2,4):
            return f'../../goal17_20261215/rebuild/m{i}a'
        return f'm{i}b' if i in (10,11) else f'm{i}a'
    jobs = [(folder(i), t, configs) for i, t in enumerate(plan)]
    with pool(min(16, args.workers)) as executor:
        rows = list(executor.map(solve_one, jobs))
    assert len({(t['s'], t['u']) for t in rows}) == 16
    prev = read(check(H/'solved.json','7d755750f84c92d36f2af52babc93ee5601e367119dc0fc0d739fb5e9da8b79d'))
    assert prev['configs'] == {k: asdict(v) for k, v in configs.items()}
    for i in (2, 4):
        for key in ['s','u','report','mesh','cache','canonical','poses']:
            assert rows[i][key] == prev['rows'][i][key], (i,key)
    save(SOLVED, dict(script=sha(SCRIPT), wheel=WHEEL_SHA, proof=PROOF_SHA, seed=0,
                      python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                      configs={k: asdict(v) for k, v in configs.items()}, rows=rows))


def measure(r):
    s, i, u, k = (r[z] for z in ('s', 'i', 'u', 'k'))
    m = e.meta[s][i]
    f, anchor = m['frame'], m['anchors'][k]
    assert m['i'] == i == int(f) and e.cfg['scenes'][s]['mapping'][k] == u and anchor['oid'] == r['oid']
    with np.load(e.check(e.ref / s / (f + '.npz'), m['sha256'])) as z:
        y = z['y' + k]
    p, g = e.p, e.g
    scores = {}
    for name, poses in predictions[s, u].items():
        q = poses.get(f)
        sg = e.SurfaceMetrics.zero()
        if q is not None:
            x = e._scene_object_points(shapes[s, u], q['scale'], q['rotation'], q['translation'])
            sg = g.surface_metrics(g.apply_similarity(x, static[s]), y, p.sg_threshold_m, p.nn_chunk_size)
        result = dict(sg=sg.to_dict(), status='ok' if q is not None else 'missing')
        if name == 'joint':
            oa = e.SurfaceMetrics.zero()
            result.update(oa_status=result['status'], icp=None)
            if q is not None:
                try:
                    fit = g.estimate_proper_similarity(x, y, p, g.stable_seed(0, anchor['key'] + ':oa'))
                except ValueError:
                    result['oa_status'] = 'alignment_failed'
                else:
                    result['icp'] = bool(fit.converged)
                    oa = g.surface_metrics(g.apply_similarity(x, fit.transform), y, p.oa_threshold_m, p.nn_chunk_size)
            result['oa'] = oa.to_dict()
        scores[name] = result
    return dict(s=s, i=i, u=u, k=k, oid=r['oid'], scores=scores)


def aggregate(rows):
    scores = {}
    for name in rows[0]['scores']:
        observations = []
        for r in rows:
            v = r['scores'][name]
            observations.append(SimpleNamespace(sequence_id=r['s'], object_id=r['oid'], predicted_track_uid=r['u'],
                sg=e.SurfaceMetrics.from_dict(v['sg']),
                oa=e.SurfaceMetrics.from_dict(v['oa']) if name == 'joint' else e.SurfaceMetrics.zero()))
        agg = e.aggregate_metrics('G19_diagnostic', tuple(observations))[-1].to_dict()
        agg['failures'] = sum(r['scores'][name]['status'] != 'ok' for r in rows)
        if name == 'joint':
            agg['oa_status'] = dict(Counter(r['scores'][name]['oa_status'] for r in rows))
            agg['icp_converged'] = sum(r['scores'][name]['icp'] is True for r in rows)
        else:
            agg.pop('oa')
        scores[name] = agg
        print(name, agg, flush=True)
    return scores


def score(workers):
    global e, static, predictions, shapes
    assert not PAIRED.exists() and 'cog4d' not in sys.modules
    j = B / 'goal12_20261215/joint'
    check(j / 'eval12.py', EVAL_SHA)
    sys.path.insert(0, str(j))
    import eval12 as e
    assert str(e.wheel) in e.g.__file__
    lock = sha(SOLVED)
    doc = read(SOLVED)
    assert doc['script'] == sha(SCRIPT) and doc['wheel'] == WHEEL_SHA and doc['proof'] == sha(PROOF) == PROOF_SHA
    static = {s: e.AlignmentEstimate.from_dict(v['new']).transform for s, v in e.a['static'].items()}
    predictions, shapes = {}, {}
    for row in doc['rows']:
        s, u = row['s'], row['u']
        folder = D / row['folder']
        check(folder / 'report.json', row['report'])
        mesh = check(folder / 'objects' / u / 'canonical.ply', row['mesh'])
        v, f, _ = e.read_ascii_mesh_ply(mesh)
        shapes[s, u] = e.g.sample_mesh_surface(v, f, e.p.surface_sample_count, e.g.stable_seed(0, u + ':mesh'))
        predictions[s, u] = row['poses']
    assert set(predictions) == set(e.models) and len(doc['rows']) == 16
    rows = []
    with pool(workers) as executor:
        for r in executor.map(measure, e.a['rows'], chunksize=3):
            rows.append(r)
            if len(rows) % 400 == 0:
                print('scored', len(rows), flush=True)
    assert len({(r['s'], r['u'], r['i']) for r in rows}) == len(rows) == 1944
    assert {(r['s'], r['u']) for r in rows} == set(predictions)
    check(SOLVED, lock)
    save(PAIRED, dict(formal=False, script=sha(SCRIPT), lock=lock, eval=EVAL_SHA, paired=sha(e.paired),
                      static='new', protocol=e.a['protocol'], kernel=e.a['kernel'], configs=doc['configs'],
                      scores=aggregate(rows), rows=rows))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Verification requires Python assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--override', nargs='+', default=[])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--solve-only', action='store_true')
    mode.add_argument('--score-only', action='store_true')
    args = parser.parse_args()
    if args.score_only:
        assert not args.override
        score(args.workers)
    else:
        solve(args)
        if not args.solve_only:
            os.execv(sys.executable, [sys.executable, '-u', str(SCRIPT), '--score-only', '--workers', str(args.workers)])
