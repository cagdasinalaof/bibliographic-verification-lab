import {DatabaseSync} from 'node:sqlite';
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import worker from './worker.mjs';
const db=new DatabaseSync(':memory:');db.exec(readFileSync(new URL('./schema.sql',import.meta.url),'utf8'));
const D1={prepare(sql){return {async all(){return {results:db.prepare(sql).all()}},bind(...p){return {
 async first(){return db.prepare(sql).get(...p)},
 async run(){return db.prepare(sql).run(...p)},
 async all(){return {results:db.prepare(sql).all(...p)}}
}}}},async batch(items){for(const item of items)await item.run()}};
let calls=0;const env={DB:D1,LAB_SESSION_BINDING_KEY:'a'.repeat(64),LAB_ACCESS_PASSWORD:'TestPassword89!',NVIDIA_API_KEY:'fake-nvidia-key',CF_FREE_ENABLED:'true',AI:{async run(){calls++;return {response:'MATCH'}}}};
db.exec("CREATE TABLE visits(started INTEGER,seconds INTEGER,country TEXT,device TEXT,ip_tag TEXT)");
db.prepare("INSERT INTO visits VALUES(?,?,?,?,?)").run(Math.floor(Date.now()/1000),40,"TR","desktop","rotating-pseudonym-test");
env.ANALYTICS=D1;
const req=(path,auth,body={})=>worker.fetch(new Request('https://lab.example/v1/'+path,{method:'POST',headers:{Authorization:auth,'Content-Type':'application/json'},body:JSON.stringify(body)}),env);
const basic='Basic '+Buffer.from('admin:'+env.LAB_ACCESS_PASSWORD).toString('base64');
let r=await req('session/login',basic);assert.equal(r.status,200);let j=await r.json();assert.equal(j.username,'admin');assert.equal(j.token.length,64);const auth='Bearer '+j.token;
assert(!JSON.stringify(db.prepare('SELECT * FROM operator_sessions').all()).includes(j.token));assert(!JSON.stringify(db.prepare('SELECT * FROM operator_sessions').all()).includes(env.LAB_ACCESS_PASSWORD));
r=await req('session/status',auth);assert.equal(r.status,200);r=await req('session/local',auth);assert.equal(r.status,200);
const b={provider:'cloudflare',model:'@cf/ibm-granite/granite-4.0-h-micro',case_count:6,max_tokens:12};
r=await req('compare',auth,b);assert.equal(r.status,200);assert.equal(calls,6);
r=await req('session/records',auth);assert.equal(r.status,200);j=await r.json();assert.equal(j.sessions[0].remote_runs,1);assert.equal(j.sessions[0].reserved_calls,6);assert.equal(j.sessions[0].local_runs,1);assert.equal(j.runs[0].status,'complete');
r=await req('session/admin-dashboard',auth);assert.equal(r.status,200);j=await r.json();
assert.equal(j.users[0].username,'admin');assert.equal(j.users[0].used_calls,6);assert.equal(j.users[0].remaining,54);
assert.equal(j.summary.today_calls,6);assert.equal(j.summary.total_runs,1);assert.equal(j.summary.local_runs,1);
assert.equal(j.events[0].username,'admin');assert.equal(j.events[0].case_count,6);
assert.equal(j.analytics.visits_30d,1);assert.equal(j.analytics.distinct_recent_networks,1);assert.equal(j.analytics.countries[0].country,'TR');assert(!JSON.stringify(j).includes('rotating-pseudonym-test'));assert.equal(j.sessions[0].network_hash,null);assert.equal(j.sessions[0].country,null);
assert(!JSON.stringify(j).includes(env.LAB_ACCESS_PASSWORD));assert(!JSON.stringify(j).includes(auth.slice(7)));assert(!JSON.stringify(j).includes('token_hash'));
r=await req('session/logout',auth);assert.equal(r.status,200);r=await req('compare',auth,b);assert.equal(r.status,401);assert.equal(calls,6);
r=await req('session/records',auth);assert.equal(r.status,401);assert(db.prepare('SELECT signed_out FROM operator_sessions').get().signed_out);
const password='test-guest-password-very-long';const salt='salt-random-test';const hash=Buffer.from(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(salt+'\0'+password))).toString('hex');
db.prepare('INSERT INTO guest_access(username,salt,password_hash,expires,max_calls,used_calls,revoked) VALUES (?,?,?,?,12,0,0)').run('guest-test',salt,hash,new Date(Date.now()+3600000).toISOString());
r=await req('session/login','Basic '+Buffer.from('guest-test:'+password).toString('base64'));assert.equal(r.status,200);const g='Bearer '+(await r.json()).token;r=await req('session/records',g);assert.equal(r.status,403);r=await req('session/admin-dashboard',g);assert.equal(r.status,403);r=await req('session/admin-dashboard',auth);assert.equal(r.status,401);r=await req('session/admin-dashboard','');assert.equal(r.status,401);
db.prepare('UPDATE guest_access SET revoked=1 WHERE username=?').run('guest-test');r=await req('compare',g,b);assert.equal(r.status,401);assert.equal(calls,6);
console.log('PASS hashed token, login, run, audit, logout, guest isolation and immediate revocation; mocked provider only');
