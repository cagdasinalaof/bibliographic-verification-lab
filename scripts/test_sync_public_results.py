from pathlib import Path
import importlib.util,json,csv,io,copy,argparse
parser=argparse.ArgumentParser();parser.add_argument('--fixtures',default=str(Path(__file__).resolve().parent.parent));root=Path(parser.parse_args().fixtures)
spec=importlib.util.spec_from_file_location('mirror',Path(__file__).resolve().with_name('sync_public_results.py'))
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
j=(root/'public-results.json').read_bytes(); c=(root/'public-results.csv').read_bytes()
assert mod.validate(j,c)==8
data=json.loads(j)
def make(d):
 result=json.dumps(d,ensure_ascii=False).encode()
 sio=io.StringIO(newline='');w=csv.DictWriter(sio,fieldnames=mod.FIELDS,lineterminator='\n');w.writeheader();w.writerows(d['records']);return result,sio.getvalue().encode()
def reject(fn, label):
 try: fn()
 except (ValueError,TypeError,KeyError): print('rejected',label)
 else: raise AssertionError('Accepted '+label)
reject(lambda:mod.validate(j,c.replace(b'11,',b'12,',1)),'CSV mismatch')
for name,mut in [
 ('extra private field',lambda x:x['records'][0].update(email='fictional@example.invalid')),
 ('unapproved provider',lambda x:x['records'][0].update(provider='unapproved')),
 ('unapproved source URL',lambda x:x['records'][0].update(source_url='https://example.invalid/private')),
 ('source hash mismatch',lambda x:x['records'][0].update(source_sha256='0'*64)),
 ('duplicate record',lambda x:x['records'].append(copy.deepcopy(x['records'][0]))),
 ('failed run scored',lambda x:x['records'][-1].update(correct=0)),
 ('invalid completed count',lambda x:x['records'][0].update(correct=50)),
]:
 d=copy.deepcopy(data);mut(d)
 if name=='extra private field':reject(lambda:mod.validate(json.dumps(d).encode(),c),name)
 else:reject(lambda:mod.validate(*make(d)),name)
print('9 tests including valid archive, CSV mismatch, privacy, provenance, duplicate and score checks passed')
