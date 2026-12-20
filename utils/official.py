# -*- coding: utf-8 -*-
# DDIN: Domain-aware Disentangled Interaction Network for Multimodal Fake News Detection (accepted by WISE 2026)

from collections import Counter
import pickle
from io import StringIO
import ntpath
from pathlib import Path
import pandas as pd
from utils.features import metadata_hash
from utils.partition import eligible_rows, normalized_text, verify_role

def verify_files(dataset, paths, source_root):
    root = Path(source_root)
    if dataset not in ('weibo', 'weibo21', 'finefake'):
        raise ValueError('Unknown benchmark dataset')
    if root.is_absolute() or str(source_root).startswith(("/", "\\")) or ntpath.isabs(str(source_root)) or ntpath.splitdrive(str(source_root))[0]:
        raise ValueError('Official reference root must be relative')
    if not paths or not set(paths) <= {'train', 'val', 'test'}:
        raise ValueError('Supply named benchmark partitions')
    if dataset == 'finefake' and set(paths) != {'train', 'val', 'test'}:
        raise ValueError('Supply all three benchmark partitions')
    for path in paths.values():
        if ntpath.isabs(str(path)) or ntpath.splitdrive(str(path))[0] or str(path).startswith(('/', '\\', '~/')):
            raise ValueError('Prepared dataset paths must be relative')
    if dataset == 'finefake':
        from utils.fsplit import reference
        frames = {name: pd.read_csv(path, dtype=str, keep_default_na=False) for name, path in paths.items()}
        seeds = {value for frame in frames.values() for value in frame.get('split_seed', ())}
        if len(seeds) != 1:
            raise ValueError('FineFake requires one recorded partition source across all three files')
        seed = seeds.pop()
        expected = reference(root, None if seed == 'released' else int(seed))
        for name, part in expected.items():
            original = pd.read_csv(StringIO(part.to_csv(index=False)), dtype=str, keep_default_na=False)
            if not original.equals(frames[name]):
                raise ValueError('FineFake rows differ from the recorded source partition: ' + name)
        signature = metadata_hash(root / 'FineFake.pkl')
        return dict.fromkeys(paths, signature)
    sources = {'train': 'train_id.pickle', 'val': 'validate_id.pickle', 'test': 'test_id.pickle'} if dataset == 'weibo' else {name: name + '.pkl' for name in paths}
    signatures, seen = {}, set()
    for name, value in paths.items():
        source = root / sources[name]
        if not source.is_file():
            raise FileNotFoundError('Provide the released reference partition: ' + str(source))
        frame = pd.read_excel(value) if Path(value).suffix.lower() in ('.xlsx', '.xls') else pd.read_csv(value, dtype={'post_id': 'string'})
        if frame.empty:
            raise ValueError('An official partition cannot be empty')
        verify_role(frame, name)
        with source.open('rb') as stream:
            reference = pickle.load(stream)
        if dataset == 'weibo':
            if 'post_id' not in frame or frame['post_id'].isna().any():
                raise ValueError('Weibo annotations must preserve the released post IDs')
            allowed = {item.decode('ascii') if isinstance(item, bytes) else str(item) for item in reference}
            if seen.intersection(allowed):
                raise ValueError('Weibo IDs cross released partitions')
            seen.update(allowed)
            actual = frame['post_id'].astype(str).tolist()
            if len(set(actual)) != len(actual) or set(actual) != allowed:
                raise ValueError('Prepared rows differ from the released ' + name + ' IDs')
        else:
            if not isinstance(reference, pd.DataFrame) or not {'content', 'label'}.issubset(reference):
                raise ValueError('MDFEND reference partitions must be annotation DataFrames')
            if not {'content', 'label'}.issubset(frame):
                raise ValueError('Prepared Weibo21 rows require content and label')
            # Filter undetermined categories before matching rows.
            verify_role(reference, name)
            reference = eligible_rows(reference, dataset)
            frame = eligible_rows(frame, dataset)
            if any(not data['label'].isin([0, 1]).all() for data in (reference, frame)):
                raise ValueError('MDFEND annotations require exact binary labels')
            allowed = Counter((normalized_text(text), int(label)) for text, label in zip(reference['content'], reference['label']))
            actual = Counter((normalized_text(text), int(label)) for text, label in zip(frame['content'], frame['label']))
            if actual != allowed:
                raise ValueError('Prepared rows differ from the released ' + name + ' annotations')
        signatures[name] = metadata_hash(source)
    return signatures

# Author: Weiliang Zhu; Other main author: Yaming Lv
# Email: wlzchina05@gmail.com
