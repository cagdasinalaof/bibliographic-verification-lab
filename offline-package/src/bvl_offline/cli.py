"""Small offline CLI for public fictional-catalogue evaluation."""
import argparse
import json
from .benchmark_core import CASES, reference
from .benchmark_v2 import COMPARATOR_V1, COMPARATOR_V2, reference_versioned


def bounded_object(raw):
    if len(raw.encode('utf-8')) > 4096:
        raise ValueError('record too large')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result: raise ValueError('duplicate record key')
            result[key] = value
        return result
    data = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(data, dict): raise ValueError('record must be an object')
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description='Offline BVL synthetic catalogue comparator; never calls AI models or networks.')
    subs = p.add_subparsers(dest='command', required=True)
    subs.add_parser('demo', help='Recompute public historical 24-case deterministic reference labels (not AI results).')
    cmp = subs.add_parser('compare', help='Compare one fictional record pair with explicit comparator version.')
    cmp.add_argument('--comparator', choices=[COMPARATOR_V1, COMPARATOR_V2], required=True)
    cmp.add_argument('--candidate', required=True)
    cmp.add_argument('--evidence', required=True)
    a = p.parse_args(argv)
    try:
        if a.command == 'demo':
            rows = [{'case_id': row[0], 'reference': reference(row[2],row[3])} for row in CASES]
            result = {'comparator': COMPARATOR_V1, 'scope': 'public fictional deterministic reference only; no model', 'rows': rows}
        else:
            if a.comparator == COMPARATOR_V2:
                candidate, evidence = bounded_object(a.candidate), bounded_object(a.evidence)
            else:
                if max(len(a.candidate.encode('utf-8')),len(a.evidence.encode('utf-8'))) > 4096: raise ValueError('record too large')
                candidate, evidence = a.candidate, a.evidence
            result = {'comparator': a.comparator, 'scope': 'fictional deterministic reference only; no model', 'reference': reference_versioned(candidate,evidence,comparator_version=a.comparator)}
        print(json.dumps(result, ensure_ascii=False)); return 0
    except (ValueError, TypeError, RecursionError):
        p.error('Invalid or oversized fictional catalogue record')

if __name__ == '__main__': raise SystemExit(main())
