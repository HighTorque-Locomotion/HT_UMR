"""Derive paired scaling and per-task slowdown from an accepted replica benchmark."""
import argparse
import json
from pathlib import Path
import statistics


def summarize(report):
    if not report['accepted'] or not report['unchanged']:
        raise ValueError('Only a completed, unchanged, accepted benchmark is valid')
    if report['trajectory_count'] != 8 or report['frames'] != 31560:
        raise ValueError('Expected eight complete 3945-frame trajectories')
    trials = report['trials']
    by_round = {}
    for row in trials:
        if not row['exact'] or not row['timing_valid']:
            raise ValueError('Unaccepted timing or output')
        group = by_round.setdefault(row['round'], {})
        if row['case'] in group:
            raise ValueError('Duplicate case within round')
        group[row['case']] = row
    if len(by_round) < 3 or any(set(group) != {'process_1', 'process_8', 'thread_8'}
                               for group in by_round.values()):
        raise ValueError('At least three complete paired rounds are required')
    rounds = []
    for number, group in sorted(by_round.items()):
        serial = group['process_1']
        baseline = {item['task_id']: item for item in serial['production_summary']['results']}
        if set(baseline) != set(range(1, 9)):
            raise ValueError('Invalid serial task coverage')
        for case, row in group.items():
            tasks = row['production_summary']['results']
            if len(tasks) != 8 or {task['task_id'] for task in tasks} != set(baseline):
                raise ValueError('Invalid concurrent task coverage')
            records = []
            for task in sorted(tasks, key=lambda x: x['task_id']):
                original = baseline[task['task_id']]
                if task['motion'] != original['motion']:
                    raise ValueError('Paired task input differs')
                duration = task['wall_seconds']
                records.append({'task_id': task['task_id'], 'seconds': duration,
                                'serial_seconds': original['wall_seconds'],
                                'slowdown_ratio': duration / original['wall_seconds'],
                                'started_after_seconds': task['started_after_seconds'],
                                'finished_after_seconds': task['started_after_seconds'] + duration})
            durations = [item['seconds'] for item in records]
            finishes = [item['finished_after_seconds'] for item in records]
            speedup = serial['seconds'] / row['seconds']
            rounds.append({'round': number, 'case': case, 'batch_seconds': row['seconds'],
                           'paired_speedup': speedup,
                           'efficiency': speedup / (1 if case == 'process_1' else 8),
                           'min_task_seconds': min(durations), 'max_task_seconds': max(durations),
                           'mean_task_seconds': statistics.mean(durations),
                           'completion_spread_seconds': max(finishes) - min(finishes),
                           'mean_task_slowdown': statistics.mean(item['slowdown_ratio'] for item in records),
                           'serial_equal_split_seconds': serial['seconds'] / 8,
                           'serial_longest_task_seconds': max(t['wall_seconds'] for t in baseline.values()),
                           'tasks': records})
    cases = {}
    for case in ('process_1', 'process_8', 'thread_8'):
        rows = [row for row in rounds if row['case'] == case]
        cases[case] = {key: statistics.median(row[key] for row in rows) for key in (
            'batch_seconds', 'paired_speedup', 'efficiency', 'min_task_seconds',
            'max_task_seconds', 'mean_task_seconds', 'mean_task_slowdown',
            'completion_spread_seconds')}
        cases[case]['amortized_ms_per_frame'] = cases[case]['batch_seconds'] * 1000 / 31560
    return {'accepted': True, 'interpretation': 'Eight byte-identical complete inputs; homogeneous cache-friendly full-pipeline scaling, not diverse-workload throughput or pure CPU solve scaling',
            'frames_per_copy': 3945, 'copies': 8, 'total_frames': 31560,
            'summary_medians': cases, 'rounds': rounds}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = summarize(json.loads(args.report.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['summary_medians'], indent=2))
