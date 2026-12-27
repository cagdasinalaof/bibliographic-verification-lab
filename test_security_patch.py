import ast, datetime, json, pathlib, re, subprocess, unittest, unicodedata
from types import SimpleNamespace

SOURCE=pathlib.Path(__file__).with_name('app.py')
tree=ast.parse(SOURCE.read_text(encoding="utf-8"))
functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
selected=['sanitize_model_text','sanitize_model_result','csv_safe_cell','csv_safe_rows','valid_session','project_member_status','project_member_key','header_logout','session_logout','project_member_refresh','dataset_storage','dataset_manager_js','project_pages_js','validate_member_records']
class GatewayError(Exception):pass
ns=dict(re=re,json=json,unicodedata=unicodedata,datetime=datetime.datetime,timezone=datetime.timezone,GatewayError=GatewayError,gr=SimpleNamespace(skip=lambda:'SKIP'),project_pages_html=lambda lang,key,part,suspended_key=None:(lang,key,part,suspended_key))
logout_copy=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='LOGOUT_UNCONFIRMED' for t in n.targets))
ns['gr'].update=lambda **kwargs:kwargs
ns['sc']=lambda lang: ['']*7+['Session ended']
ns['header_update']=lambda state,lang:('signed out',)
exec(compile(ast.Module(body=[logout_copy]+[functions[x] for x in selected],type_ignores=[]),str(SOURCE),'exec'),ns)

class Tests(unittest.TestCase):
 def setUp(self):
  self.token='a'*64
  self.state={'token':self.token,'expires':'2099-12-31T00:00:00.000Z','username':'synthetic'}
  ns['configured_url']=lambda:'https://example.invalid/compare'
  ns['quota_transport']=lambda *a:(_ for _ in ()).throw(AssertionError('must not call backend'))
  ns['session_request']=lambda *a:{'username':'synthetic'}
 def test_csv(self):
  for val in ('=1+1','  +1','\t@X','\u200b=1+1','\uff1d1+1','\u202e-1','\n-1'):
   self.assertEqual(ns['csv_safe_cell'](val),"'"+val)
  for val in ('abc',42,'A Turkish İ title','café','한글','中文'):
   self.assertEqual(ns['csv_safe_cell'](val),val)
 def test_secret_redaction(self):
  val='prefix '+'hf_'+'X'*30+' suffix';self.assertNotIn('X'*30,ns['sanitize_model_text'](val))
  val='Bearer '+ 'X'*30;self.assertEqual(ns['sanitize_model_text'](val),'[redacted credential]')
  self.assertEqual(ns['sanitize_model_text']('MATCH'),'MATCH')
 def test_session(self):
  key=ns['project_member_key'](self.state)
  self.assertIsNotNone(key)
  self.assertEqual(ns['dataset_storage'](None,'{}'),'{"ok": false, "member_view": null}')
  initial=ns['project_member_refresh'](self.state,'en')
  self.assertEqual(initial[2],{'status':'verified','key':key})
  ns['session_request']=lambda *a:(_ for _ in ()).throw(GatewayError('timeout'))
  unknown=ns['project_member_refresh'](self.state,'en',initial[2])
  self.assertEqual(unknown[1],('en',None,'content',key))
  self.assertEqual(unknown[2],{'status':'unknown','key':key})
  self.assertIsNone(ns['project_member_key'](self.state))
  self.assertFalse(json.loads(ns['dataset_storage'](self.state,'{"action":"load"}'))['ok'])
  # Unverified alternate session cannot inherit the previous verified key.
  alternate={**self.state,'token':'b'*64}
  self.assertEqual(ns['project_member_refresh'](alternate,'en',unknown[2])[2],{'status':'denied','key':None})
  ns['session_request']=lambda *a:{'username':'synthetic'}
  self.assertEqual(ns['project_member_refresh'](self.state,'fr',unknown[2])[1],('fr',key,'content',None))
  ns['session_request']=lambda *a:(_ for _ in ()).throw(GatewayError('authentication_failed'))
  self.assertEqual(ns['project_member_refresh'](self.state,'en',unknown[2])[2],{'status':'denied','key':None})
  self.assertEqual(ns['project_member_refresh'](None,'en',unknown[2])[2],{'status':'denied','key':None})
  expired={**self.state,'expires':'2000-01-01T00:00:00.000Z'}
  self.assertEqual(ns['project_member_status'](expired),('denied',None))
 def test_local_logout(self):
  # A failed upstream revocation does not keep local permission active.
  ns['session_request']=lambda *a:(_ for _ in ()).throw(GatewayError('network_failure'))
  for lang in ('en','tr','ko','fr','zh'):
   result=ns['header_logout'](self.state,lang)
   self.assertIsNone(result[0]);self.assertEqual(result[1],ns['LOGOUT_UNCONFIRMED'][lang])
  ns['session_request']=lambda *a:{'ok':True}
  self.assertEqual(ns['header_logout'](self.state,'en')[1],'Session ended')
  ns['session_request']=lambda *a:(_ for _ in ()).throw(GatewayError('authentication_failed'))
  self.assertEqual(ns['header_logout'](self.state,'en')[1],'Session ended')
 def test_csv_classification_label(self):
  raw='=1+1'
  row=['model','D01','category','title','title','MATCH','INVALID',raw,'Incorrect']
  exported=ns['csv_safe_rows']([row])[0]
  self.assertEqual(exported[5:7],row[5:7]);self.assertEqual(exported[8],row[8]);self.assertEqual(exported[7],"'"+raw)
  self.assertEqual(row[7],raw)
 def test_member_title_contact_validation(self):
  row=['S1','Fictional title','2027','100','Fictional title','2027','100']
  validate=ns['validate_member_records']
  for title in ('Fictional (İstanbul) title','Répertoire @ home','한글 도서','中文目录','Archive a.b','Archive a@b','Archive a@.b','A'*200,'Ab'+'.'*196+'@b'):
   for column in (1,4):
    test=row.copy();test[column]=title
    self.assertEqual(validate([test])[0][column],title)
  for title in ('Fictional https://example.invalid','Fictional HTTP://example.invalid','Fictional a@b.example','Fictional a@b..c','Fictional 安@文.字','Fictional a@b.example@other','a'*201,'x'*50000,'x@'+'a'*100+'.'*96+'b','a'*50000+'@b.example'):
   for column in (1,4):
    test=row.copy();test[column]=title
    with self.assertRaisesRegex(ValueError,'title'):validate([test])
 def test_js_parse(self):
  for name in ('dataset_manager_js','project_pages_js'):
   source=ns[name]()
   p=subprocess.run(['node','--check'],input='('+source+')',capture_output=True,text=True,encoding='utf-8',timeout=10)
   self.assertEqual(p.returncode,0,p.stderr)

if __name__=='__main__':unittest.main(verbosity=2)
