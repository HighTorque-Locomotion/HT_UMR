"""Validate and summarize the completed unified benchmark (offline, stdlib only)."""
import argparse
import json
import math
from pathlib import Path
import statistics


def summarize(report):
    names = ('python', 'cpp', 'cpp_core', 'full_native')
    protocol = report['protocol']
    assert protocol['rounds'] == 5 and protocol['frames'] == 3945
    assert protocol['threads'] == 1 and protocol['worker_count'] == 1
    for key in ('pure_boundary', 'source', 'initialization', 'order', 'warmup'):
        assert isinstance(protocol[key], str) and protocol[key], key
    assert 'excludes prep/read/save/render' in protocol['pure_boundary']
    assert 'no source cache' in protocol['source']
    assert 'offline compilation excluded' in protocol['initialization']
    trials = report['trials']
    assert len(trials) == 20, 'Need all 20 completed trials'
    summary = {'protocol': protocol, 'backends': {}}
    for index, name in enumerate(names):
        selected = [t for t in trials if t['backend'] == name]
        assert sorted(t['round'] for t in selected) == list(range(1, 6)), name
        warm = report['initialization'][name]
        expected_diff = warm['first_request']['vs_python']['differences']
        values = []
        for record in [warm['first_request']] + [t['result'] for t in selected]:
            assert record['code'] == 0
            parity = record['repeat_parity']
            assert parity['exact'] and parity['fields'] == 12 and parity['frames'] == 3945
            original = record['vs_python']
            assert original['fields'] == 12 and original['frames'] == 3945
            assert original['differences'] == expected_diff, (name, 'varying original differences')
            assert original['exact'] == (not original['differences'])
            if name in ('python', 'full_native'):
                assert original['exact'], name
            if name == 'python':
                independent = record['independent_original']
                assert independent['exact'] and independent['fields'] == 12
                assert 'robot_xml' in independent['metadata_rule']
                assert 'hashes must match' in independent['metadata_rule']
            assert math.isfinite(record['pure_seconds']) and record['pure_seconds'] > 0
            assert math.isclose(record['mean_frame_ms'], record['pure_seconds'] / 3945 * 1000)
        values = [t['result']['pure_seconds'] for t in selected]
        median = statistics.median(values)
        assert math.isfinite(warm['total_seconds']) and warm['total_seconds'] > 0
        summary['backends'][name] = {
            'samples_seconds': values,
            'median_seconds': median,
            'min_seconds': min(values),
            'max_seconds': max(values),
            'mean_frame_ms_from_median': median / 3945 * 1000,
            'initialization_seconds_single_observation': warm['total_seconds'],
            'startup_seconds': warm['process_to_ready_seconds'],
            'warmup_pure_seconds': warm['first_request']['pure_seconds'],
            'differences_from_python': expected_diff,
            'all_repeats_exact_to_own_warmup': True,
        }
    for round_id in range(1, 6):
        observed = [t['backend'] for t in trials if t['round'] == round_id]
        offset = (round_id - 1) % 4
        assert observed == list(names[offset:] + names[:offset]), 'Unexpected rotation'
    baseline = summary['backends']['python']['median_seconds']
    for result in summary['backends'].values():
        result['speedup_vs_python'] = baseline / result['median_seconds']
    summary['full_native_speedup_vs_cpp_core'] = (
        summary['backends']['cpp_core']['median_seconds'] /
        summary['backends']['full_native']['median_seconds']
    )
    summary['scope'] = 'Five complete single-thread full-motion trials per backend; initialization observed once; no rendering; full source preparation excluded from pure solve/selection/filter timer.'
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(json.loads(args.report.read_text()))
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
