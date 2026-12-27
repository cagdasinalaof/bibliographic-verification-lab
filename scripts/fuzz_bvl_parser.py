"""Candidate bounded coverage-guided fuzzer for the synthetic BVL parser.
With --self-test, use only the Python standard library; Atheris is not imported.
"""
import json
import math
import random
import sys

def unique_pairs(pairs):
    if len(pairs) != len({k for k, _ in pairs}):
        raise ValueError("duplicate")
    return dict(pairs)

def reject_constant(_):
    raise ValueError("nonstandard")

def oracle(raw):
    if len(raw)>4096:
        return None
    try:
        obj=json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=reject_constant)
        if type(obj) is not dict or set(obj)!={"case_id","label","confidence"}:
            return None
        if obj["case_id"]!="F001" or type(obj["label"]) is not str or obj["label"] not in ("MATCH","REVIEW","CONFLICT"):
            return None
        conf=obj["confidence"]
        if type(conf) not in (int,float) or not math.isfinite(conf) or not 0<=conf<=1:
            return None
        return obj["label"],float(conf)
    except (ValueError,TypeError,OverflowError,RecursionError):
        return None

def check(data, parser):
    try:
        raw=data.decode("utf-8")
    except UnicodeDecodeError:
        return
    result=parser(raw,model="synthetic-fuzz-fixture",case_id="F001",gold="MATCH")
    wanted=oracle(raw)
    if wanted is None:
        assert (result.status,result.label,result.confidence)==("invalid",None,None)
    else:
        assert (result.status,result.label,result.confidence)==("valid",*wanted)

def self_test():
    from benchmark_v2 import parse_prediction_json
    rng=random.Random(27019)
    seeds=[b'{"case_id":"F001","label":"MATCH","confidence":0.5}',
           b'{"case_id":"F001","label":"REVIEW","confidence":1}',
           b'{"case_id":"F001","label":"CONFLICT","confidence":0}',
           b'{"case_id":"F001","label":"MATCH","confidence":true}',
           b'{"case_id":"F001","label":"MATCH","confidence":0.5,"label":"MATCH"}',
           b'{"case_id":"F001","label":"MATCH","confidence":1e999}',
           b'wrong',b'\xff',b' '*4097]
    for seed in seeds:
        check(seed,parse_prediction_json)
    for _ in range(2000):
        data=bytearray(rng.choice(seeds))
        if data:
            data[rng.randrange(len(data))]=rng.randrange(256)
        check(bytes(data),parse_prediction_json)
    print("2,009 deterministic smoke cases passed; NOT coverage-guided execution")

def main():
    if sys.argv[1:]==["--self-test"]:
        self_test()
        return
    import atheris
    with atheris.instrument_imports():
        from benchmark_v2 import parse_prediction_json
    @atheris.instrument_func
    def target(data):
        check(data,parse_prediction_json)
    atheris.Setup(sys.argv,target)
    atheris.Fuzz()

if __name__=="__main__":
    main()
