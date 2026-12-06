"""Compare three frozen Chronos-2 alert rules on the same scored hours.

Based on optimize_alert.py from the supplied Chronos2_Alert_Optimization.zip.
Uses only saved predictions; Python standard library is sufficient.
"""
import argparse
import csv
import gzip
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

EVENT_THRESHOLD = 218
VALIDATION_FPR_LIMIT = .10
VALIDATION = Path('results/development/20261110T112553Z_09d6633c/validation_predictions.csv')
EXTERNAL = Path('results/external/uci501_2015_2016')
OUTPUT = EXTERNAL / 'alert_rule_comparison'
VALIDATION_SNAPSHOT = OUTPUT / 'validation_chronos2_24h.csv.gz'


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def valid_rows(reader):
    for row in reader:
        if (row['model'], row['horizon'], row['target_valid'], row['input_valid']) != ('chronos_2', '24', 'True', 'True'):
            continue
        if all(math.isfinite(float(row[key])) for key in ('prediction', 'target')):
            yield row


def score(rows, cutoff):
    tp = fp = fn = tn = 0
    for observed, prediction in rows:
        positive, alert = observed > EVENT_THRESHOLD, prediction > cutoff
        if positive:
            tp += alert
            fn += not alert
        else:
            fp += alert
            tn += not alert
    return dict(recall=tp/(tp+fn), false_alarm_rate=fp/(fp+tn),
                precision=tp/(tp+fp) if tp+fp else None, csi=tp/(tp+fp+fn),
                tp=tp, fp=fp, fn=fn, tn=tn, n=tp+fp+fn+tn)


def run(root, out):
    if (root / VALIDATION).is_file():
        with (root / VALIDATION).open(encoding='utf-8', newline='') as f:
            fields = ('forecast_origin', 'target_time', 'target', 'prediction')
            val = [{k: r[k] for k in fields} for r in valid_rows(csv.DictReader(f))]
    else:
        with gzip.open(root / VALIDATION_SNAPSHOT, 'rt', encoding='utf-8', newline='') as f:
            val = list(csv.DictReader(f))
    assert len(val) == 6572 and all(r['target_time'].startswith('2013-') for r in val)
    v = [(float(r['target']), float(r['prediction'])) for r in val]
    sweep = [dict(cutoff=c, **score(v, c)) for c in range(501)]
    selected = min((r for r in sweep if r['false_alarm_rate'] <= VALIDATION_FPR_LIMIT),
                   key=lambda r: (-r['recall'], r['false_alarm_rate'], -r['cutoff']))
    cutoff = selected['cutoff']

    point_files = sorted((root / EXTERNAL / 'predictions').glob('*_chronos_2.csv.gz'))
    assert len(point_files) == 24
    groups = defaultdict(list)
    for path in point_files:
        stem = path.name.removesuffix('_chronos_2.csv.gz')
        qpath = root / EXTERNAL / 'quantile_predictions' / f'{stem}_chronos2_quantiles.csv.gz'
        with gzip.open(qpath, 'rt', encoding='utf-8', newline='') as f:
            quantiles = {}
            for r in csv.DictReader(f):
                if r['horizon'] == '24':
                    key = r['forecast_origin'], float(r['target'])
                    assert key not in quantiles
                    quantiles[key] = float(r['q90'])
        with gzip.open(path, 'rt', encoding='utf-8', newline='') as f:
            for r in valid_rows(csv.DictReader(f)):
                target = float(r['target'])
                q90 = quantiles.pop((r['forecast_origin'], target))
                assert math.isfinite(q90)
                groups[r['station']].append((target, float(r['prediction']), q90))
        assert not quantiles, f'Unmatched quantile rows: {qpath}'
    assert len(groups) == 12 and sum(map(len, groups.values())) == 127868

    station, macro = [], []
    for name, column, c in [('point_218', 1, EVENT_THRESHOLD), ('point_validated', 1, cutoff), ('q90_218', 2, EVENT_THRESHOLD)]:
        rows = [dict(rule=name, station=site, cutoff=c,
                     **score([(r[0], r[column]) for r in rs], c)) for site, rs in sorted(groups.items())]
        station.extend(rows)
        macro.append(dict(rule=name, cutoff=c, stations=len(rows), n=sum(r['n'] for r in rows),
                          **{key: mean(r[key] for r in rows) for key in ('recall','false_alarm_rate','precision','csi')}))

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'validation_sweep.csv', sweep)
    write_csv(out/'external_by_station.csv', station)
    write_csv(out/'external_macro.csv', macro)
    (out/'selected_rule.json').write_text(json.dumps(dict(
        observed_high_pollution_threshold=EVENT_THRESHOLD, selected_forecast_cutoff=cutoff, horizon=24,
        validation_year=2013, validation_file=VALIDATION.as_posix(), validation_snapshot=VALIDATION_SNAPSHOT.as_posix(),
        validation_false_alarm_limit=VALIDATION_FPR_LIMIT, validation_score=selected,
        cutoff_search=dict(minimum=0, maximum=500, step=1),
        selection_order=['highest recall','lowest false-alarm rate','highest cutoff']), indent=2)+'\n', encoding='utf-8')
    # Preserve just the selected model/horizon inputs so the check works without the full development run.
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fieldnames=list(val[0])); w.writeheader(); w.writerows(val)
    (out/VALIDATION_SNAPSHOT.name).write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))
    print(f'Validation cutoff: {cutoff} (false-alarm rate {selected["false_alarm_rate"]:.2%})')
    for r in macro:
        print(f'{r["rule"]}: recall {r["recall"]:.2%}; false-alarm rate {r["false_alarm_rate"]:.2%}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    run(root, args.output_dir or root / OUTPUT)


if __name__ == '__main__':
    main()
