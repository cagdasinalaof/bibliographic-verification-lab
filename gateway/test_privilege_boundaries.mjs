import {DatabaseSync} from 'node:sqlite';
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import worker from './worker.mjs';
const db=new DatabaseSync(':memory:');db.exec(readFileSync(new URL('./schema.sql',import.meta.url),'utf8'));
const D1={prepare(sql){return {async all(){return {results:db.prepare(sql).all()}},bind(...p){return {
 async first(){return db.prepare(sql).get(...p)},async run(){return db.prepare(sql).run(...p)},async all(){return {results:db.prepare(sql).all(...p)}}
}}}},async batch(items){db.exec('BEGIN');try{for(const item of items)await item.run();db.exec('COMMIT')}catch(e){db.exec('ROLLBACK');throw e}}};
const password='fictional-admin-fixture-only', guestPwd='fictional-member-fixture-only', memberB='fictional-other-fixture-only';
let providerCalls=0;
const env={DB:D1,LAB_SESSION_BINDING_KEY:'a'.repeat(64),LAB_ACCESS_PASSWORD:password,NVIDIA_API_KEY:'fixture-api-only',AI:{async run(){providerCalls++;throw Error('Provider calls forbidden')}}};
globalThis.fetch=async()=>{providerCalls++;throw Error('Provider calls forbidden')};
const basic=(u,p)=>'Basic '+Buffer.from(u+':'+p).toString('base64');
const request=(path,auth,body={},headers={})=>worker.fetch(new Request('https://fixture.invalid/v1/session/'+path,{method:'POST',headers:{Authorization:auth??'','Content-Type':'application/json',...headers},body:JSON.stringify(body)}),env);
const login=async(u,p)=>{const r=await request('login',basic(u,p));assert.equal(r.status,200);const data=await r.json();assert.equal(data.username,u);return 'Bearer '+data.token};
const hash=async(s)=>Buffer.from(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(s))).toString('hex');
for(const [u,p,salt] of [['fixture-member-a',guestPwd,'fictional-salt-a'],['fixture-member-b',memberB,'fictional-salt-b']]){
 db.prepare('INSERT INTO guest_access(username,salt,password_hash,expires,max_calls) VALUES (?,?,?,?,60)').run(u,salt,await hash(salt+'\0'+p),new Date(Date.now()+3600_000).toISOString());
}
const A=await login('fixture-member-a',guestPwd),B=await login('fixture-member-b',memberB),admin=await login('admin',password);
const fixtureRole={role:'admin',username:'admin',owner:'admin',token:admin.slice(7),session_id:'fake-session'};
const spoofHeaders={'X-Role':'admin','X-User':'admin','X-Account':'admin','Cookie':'role=admin; username=admin'};
for(const path of ['admin-dashboard','records']){
 assert.equal((await request(path,'',fixtureRole,spoofHeaders)).status,401);
 assert.equal((await request(path,'Bearer '+'0'.repeat(64),fixtureRole,spoofHeaders)).status,401);
 assert.equal((await request(path,A,fixtureRole,spoofHeaders)).status,403);
 assert.equal((await request(path,B,fixtureRole,spoofHeaders)).status,403);
}
// Legacy/missing session epoch binding fails closed; a fresh login creates one.
const legacy=await login('fixture-member-b',memberB);
db.prepare('DELETE FROM member_dataset_sessions WHERE session_id=(SELECT session_id FROM operator_sessions WHERE token_hash=?)').run(await hash(legacy.slice(7)));
assert.equal((await request('status',legacy)).status,401);
assert.equal((await request('status',B)).status,200);
const status=await request('status',A,fixtureRole,spoofHeaders);assert.equal(status.status,200);assert.equal((await status.json()).username,'fixture-member-a');
assert.equal((await request('login',basic('admin',guestPwd),fixtureRole,spoofHeaders)).status,401);
assert.equal((await request('login',basic('fixture-member-b',guestPwd),fixtureRole,spoofHeaders)).status,401);
const dashboard=await request('admin-dashboard',admin);assert.equal(dashboard.status,200);
const serialized=JSON.stringify(await dashboard.json());
for(const value of [password,guestPwd,memberB,A.slice(7),B.slice(7),admin.slice(7),'password_hash','token_hash','fictional-salt-a','fictional-salt-b','fixture-api-only'])assert(!serialized.includes(value));
const row=['A1','Fictional Member A','2020','10','Fictional Member A','2020','10'];
const save=await request('datasets/save',A,{synthetic_only:true,records:[row],owner:'fixture-member-b',username:'admin',role:'admin'},spoofHeaders);assert.equal(save.status,200);
const loadOther=await request('datasets/load',B,{owner:'fixture-member-a',username:'fixture-member-a'},spoofHeaders);assert.equal(loadOther.status,200);assert.deepEqual((await loadOther.json()).records,[]);
const loadAdmin=await request('datasets/load',admin,{owner:'fixture-member-a'});assert.equal(loadAdmin.status,200);assert.deepEqual((await loadAdmin.json()).records,[]);
const loadSelf=await request('datasets/load',A,{owner:'fixture-member-b'});assert.equal(loadSelf.status,200);assert.deepEqual((await loadSelf.json()).records,[row]);
assert.equal((await request('datasets/delete',B,{owner:'fixture-member-a'})).status,200);
assert.deepEqual((await (await request('datasets/load',A)).json()).records,[row]);
// Explicit session expiry and revocation.
db.prepare('UPDATE operator_sessions SET expires=? WHERE token_hash=?').run(new Date(Date.now()-1000).toISOString(),await hash(B.slice(7)));
for(const path of ['status','local','records','admin-dashboard','datasets/load'])assert.equal((await request(path,B)).status,401);
db.prepare('UPDATE guest_access SET revoked=1 WHERE username=?').run('fixture-member-a');
for(const path of ['status','local','records','admin-dashboard','datasets/load'])assert.equal((await request(path,A)).status,401);
// Logout admin invalidates bearer; no role bypass via request data.
assert.equal((await request('logout',admin)).status,200);assert.equal((await request('admin-dashboard',admin,fixtureRole,spoofHeaders)).status,401);
// Synthetic bucket limit: cannot bypass by spoofing caller role or credentials.
const bucket=String(Math.floor(Date.now()/900000));
db.prepare('INSERT INTO auth_attempts(bucket,attempts) VALUES (?,30) ON CONFLICT(bucket) DO UPDATE SET attempts=30').run(bucket);
assert.equal((await request('login',basic('admin',password),fixtureRole,spoofHeaders)).status,429);
assert.equal(providerCalls,0);
console.log('PASS privilege boundaries: unauthenticated/forged 401, guest admin/records 403, spoofed role/user ignored, wrong account login 401, admin allow only legitimate session, private dataset ownership preserved, expiry/revocation/logout 401, login throttle 429, no provider calls');
