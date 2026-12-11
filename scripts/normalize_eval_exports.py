"""Correct export metadata/roundoff only; retain originals and all raw measurements.

For suites generated before the unborn-Git metadata fix. This is an explicit
postprocessing step, not a rerun or a replacement of measured scientific values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from maze_robot.app.experiments import git_revision, rows_to_csv
from maze_robot.app.hil_eval import _scientific_digest, aggregate_rows, verify_eval_artifacts


def normalize(root: Path) -> None:
    manifest=verify_eval_artifacts(root)
    if 'postprocessing' in manifest:
        raise ValueError('Already normalized; refusing to overwrite provenance')
    original_dir=root/'provenance/before_export_normalization'
    original_dir.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(root/'manifest.json',original_dir/'manifest.json')
    changed=[]

    def backup(path: Path) -> None:
        target=original_dir/path.relative_to(root)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
        changed.append(path.relative_to(root).as_posix())

    for path in (root/'algorithm_runs').rglob('report.json'):
        data=json.loads(path.read_text(encoding='utf-8'))
        if data.get('git_commit')=='HEAD':
            backup(path)
            data['git_commit']=None
            path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    specifications=(
        ('multi_size_summary.json','algorithms',('size','algorithm'),
         ('path_length','path_efficiency','evaluation_seconds','training_seconds')),
        ('open_vs_closed_summary.json','control',('size','condition','mode'),
         ('wall_collisions','path_efficiency','commands_sent','recoveries','final_distance_to_goal_cm',
          'elapsed_sim_s','path_length_m','disturbance_recovered','latency_ms','processing_fps')),
        ('vision_accuracy_summary.json','vision',('size','view'),
         ('position_error_cm','position_error_mm','angular_error_deg','latency_ms')),
    )
    for name,key,groups,metrics in specifications:
        path=root/name
        data=json.loads(path.read_text(encoding='utf-8'))
        before=_scientific_digest(data['rows'])
        assert before==manifest['scientific_digests'][key]
        backup(path)
        data['aggregate']=aggregate_rows(data['rows'],groups,metrics)
        assert _scientific_digest(data['rows'])==before
        path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        if key=='algorithms':
            path=root/'multi_size_aggregate.csv'
            backup(path)
            path.write_text(rows_to_csv(data['aggregate']),encoding='utf-8')
    if manifest.get('git_commit')=='HEAD':
        # HEAD was never a valid object ID. Do not substitute a newer commit.
        manifest['git_commit']=None
    manifest['postprocessing']={
        'timestamp':datetime.now(UTC).isoformat(),
        'script':'scripts/normalize_eval_exports.py',
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'description':'Unborn git HEAD -> null; clamp Wilson CI roundoff into [0,1]. Raw measurements/digests unchanged.',
        'verified_current_git_revision':git_revision(),
        'measurement_source_snapshot':'artifacts/measurement_source/src',
        'changed_files':changed,
        'raw_scientific_digests_unchanged':True,
    }
    manifest['files']={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in root.rglob('*') if p.is_file() and p!=root/'manifest.json'}
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    verify_eval_artifacts(root)
    print(f'{root}: corrected metadata/derived roundoff; {len(changed)} originals preserved')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directories',nargs='+',type=Path)
    for directory in parser.parse_args().directories:
        normalize(directory)
