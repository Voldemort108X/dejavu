"""Compare run summaries with the paper's numbers.

    python -m dejavu_eval.compare results/          # every results/*/summary.json of a full-set run
"""
import glob
import json
import os
import sys

import yaml

PAPER = os.path.join(os.path.dirname(__file__), '..', 'configs', 'paper_numbers.yaml')


def main(root):
    paper = yaml.safe_load(open(PAPER))['keypoint_transfer']
    print(f'{"method":14s} {"benchmark":20s} {"protocol":8s} {"ours (this run)":24s} {"paper":24s} max|diff|')
    for f in sorted(glob.glob(os.path.join(root, '*', 'summary.json'))):
        s = json.load(open(f))
        ref = paper.get(s['method'], {}).get(s['benchmark'])
        if ref is None or s['subsample'] or s.get('shard') or s.get('categories'):   # full-set runs only
            continue
        for proto in ('per_kpt', 'per_img'):
            mine = s['pck']['dejavu'][proto]
            d = max(abs(a - b) for a, b in zip(mine, ref[proto]))
            print(f'{s["method"]:14s} {s["benchmark"]:20s} {proto:8s} {"/".join(f"{x:.2f}" for x in mine):24s} '
                  f'{"/".join(f"{x:.2f}" for x in ref[proto]):24s} {d:.2f}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results')
