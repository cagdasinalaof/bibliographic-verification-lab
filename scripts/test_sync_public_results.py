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

# Exact public approval and count drift tests, independent from mutable source.
import hashlib, tempfile
approval_raw=(root/mod.APPROVAL_NAME).read_bytes()
approval=mod.parse_approval(approval_raw)
assert mod.validate_approved(j,c,approval)==8
assert approval['sha256']=={mod.FILES[0]:hashlib.sha256(j).hexdigest(),mod.FILES[1]:hashlib.sha256(c).hexdigest()}
drift=copy.deepcopy(data);drift['records'][0]['correct']-=1
dj,dc=make(drift)
assert mod.validate(dj,dc)==8
reject(lambda:mod.validate_approved(dj,dc,approval),'schema-valid changed score and regenerated CSV')
added=copy.deepcopy(data);x=copy.deepcopy(added['records'][0]);x['record_id']='2026-12-26-archive-99';added['records'].append(x)
aj,ac=make(added)
assert mod.validate(aj,ac)==9
reject(lambda:mod.validate_approved(aj,ac,approval),'unapproved additional reviewed-source row')
reject(lambda:mod.validate_approved(j+b'\n',c,approval),'changed JSON whitespace')
reject(lambda:mod.validate_approved(j,c+b'\n',approval),'changed CSV whitespace')
wrong_count=copy.deepcopy(approval);wrong_count['expected']['correct']-=1
wrong_count=mod.parse_approval(json.dumps(wrong_count).encode())
reject(lambda:mod.validate_approved(j,c,wrong_count),'expected correct count drift despite valid hashes')
wrong_hash=copy.deepcopy(approval);wrong_hash['sha256']={mod.FILES[0]:hashlib.sha256(dj).hexdigest(),mod.FILES[1]:hashlib.sha256(dc).hexdigest()}
wrong_hash=mod.parse_approval(json.dumps(wrong_hash).encode())
reject(lambda:mod.validate_approved(dj,dc,wrong_hash),'reviewed counts still detect score drift after hash edit')
for label,change in [
 ('additional approval field',lambda a:a.update(extra='not allowed')),
 ('unapproved manifest scope',lambda a:a.update(publication_scope='other')),
 ('invalid immutable commit',lambda a:a.update(immutable_hf_commit='main')),
 ('invalid digest',lambda a:a['sha256'].update({'public-results.csv':'not-a-hash'})),
 ('extra approved path',lambda a:a['sha256'].update({'private.csv':'0'*64})),
 ('absent approved file',lambda a:a['sha256'].pop('public-results.csv')),
 ('invalid row count sanity',lambda a:a['expected'].update(records=99)),
 ('invalid bool count',lambda a:a['expected'].update(completed=True)),
]:
 changed=copy.deepcopy(approval);change(changed)
 reject(lambda:mod.parse_approval(json.dumps(changed).encode()),label)
reject(lambda:mod.parse_approval(b'{"manifest_version":"1.0","manifest_version":"1.0"}'),'duplicate approval key')
def fixture_dir(path):
    (path/mod.APPROVAL_NAME).write_bytes(approval_raw)
    (path/mod.FILES[0]).write_bytes(j)
    (path/mod.FILES[1]).write_bytes(c)
def unchanged(path):
    return (path/mod.FILES[0]).read_bytes()==j and (path/mod.FILES[1]).read_bytes()==c
def no_temp(path):
    return not any(path.glob('public-results.*.tmp'))
real_fetch=mod.fetch
try:
 with tempfile.TemporaryDirectory() as d:
    path=Path(d);fixture_dir(path)
    mod.fetch=lambda n: {mod.FILES[0]:dj,mod.FILES[1]:dc}[n]
    reject(lambda:mod.mirror(path),'mirror rejects tampered export pair')
    assert unchanged(path) and no_temp(path)
    (path/mod.APPROVAL_NAME).unlink()
    mod.fetch=lambda n: (_ for _ in ()).throw(AssertionError('unexpected network'))
    reject(lambda:mod.mirror(path),'missing approval before fetch')
    assert unchanged(path) and no_temp(path)
    fixture_dir(path)
    (path/mod.FILES[0]).write_bytes(b'old local copy')
    mod.fetch=lambda n:{mod.FILES[0]:j,mod.FILES[1]:c}[n]
    mod.mirror(path,check_only=True)
    assert (path/mod.FILES[0]).read_bytes()==b'old local copy' and no_temp(path)
    (path/(mod.FILES[1]+'.tmp')).write_bytes(b'fixture')
    reject(lambda:mod.mirror(path),'unsafe second temporary file')
    assert (path/mod.FILES[0]).read_bytes()==b'old local copy'
    (path/(mod.FILES[1]+'.tmp')).unlink()
    mod.mirror(path)
    assert unchanged(path) and no_temp(path)
finally:
 mod.fetch=real_fetch
print('Approval gate passed: exact bytes, count sanity, schema-consistent score/row drift, malformed manifests, no-fetch/no-write fail-closed, approved recovery and check-only.')
