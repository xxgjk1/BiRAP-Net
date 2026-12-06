"""Export group-level statistics from archived runs; pass the experiment root."""
import json
import shutil
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
out = Path(__file__).resolve().parent / 'evidence'
seeds = (25, 42, 3407)
for side in ('test', 'later'):
    matrices, groups = [], []
    for file in sorted((root/'fullres_self_control_v1'/side).glob('*.npz')):
        with (np.load(file) as self_run,
              np.load(root/'feeding_implicit_temporal_locked_eval_v1'/side/file.name) as bins_run,
              np.load(root/'feeding_acaf_baseline_20261203_v1'/side/file.name) as acaf):
            y = self_run['y']
            for src in (bins_run, acaf):
                for field in ('ids', 'y'):
                    np.testing.assert_array_equal(self_run[field], src[field])
                for seed in seeds:
                    np.testing.assert_array_equal(src[f'dense_{seed}'].argmax(1), self_run[f'dense_{seed}'].argmax(1))
            assert len(np.unique(self_run['ids'])) == len(y)
            group = []
            for name, src in [('dense',self_run),('self_read',self_run),('fixed4',bins_run),('acaf',acaf)]:
                group.append([np.bincount(4*y+src[f'{name}_{s}'].argmax(1),minlength=16).reshape(4,4) for s in seeds])
            groups.append(file.stem)
            matrices.append(group)
    assert len(groups) == {'test':8, 'later':28}[side]
    np.savez_compressed(out/f'feeding_{side}_groups.npz', groups=groups, cm=matrices)
with np.load(root/'fullres_self_control_v1/mosei/predictions_25.npz') as z:
    _, group_index = np.unique(z['groups'],return_inverse=True)
    np.savez_compressed(out/'mosei_group_index.npz',group_index=group_index)
for method in ('mmml','fuse'):
    r=json.loads((root/f'recent_mosei_baselines_20261202/{method}_v1/run/evaluation.json').read_text())
    (out/f'{method}_paired.json').write_text(json.dumps(r['paired_cross_minus_adapted'],indent=2))
for name in ('decisions.npz','paired.csv'):
    shutil.copy2(root/'feeding_implicit_temporal_full_v1'/name,out/'feeding_implicit_temporal_full_v1'/name)
