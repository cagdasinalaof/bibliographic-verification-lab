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

let calls=0,fail=false;
const env={DB:D1,LAB_SESSION_BINDING_KEY:'a'.repeat(64),LAB_ACCESS_PASSWORD:'TestPassword89!',NVIDIA_API_KEY:'fake-nvidia-key',CF_FREE_ENABLED:'true',AI:{async run(){calls++;if(fail)throw Error('simulated failure');return {response:'MATCH'}}}};
globalThis.fetch=async()=>{calls++;return fail?new Response('',{status:429}):new Response(JSON.stringify({choices:[{message:{content:'MATCH'}}]}))};
const req=(path,auth,body={})=>worker.fetch(new Request('https://lab.example/v1/'+path,{method:'POST',headers:{Authorization:auth,'Content-Type':'application/json'},body:JSON.stringify(body)}),env);
const basic='Basic '+Buffer.from('admin:'+env.LAB_ACCESS_PASSWORD).toString('base64');
const login=async a=>{const r=await req('session/login',a);assert.equal(r.status,200);return 'Bearer '+(await r.json()).token};
const admin=await login(basic),d=new Date().toISOString().slice(0,10);
db.prepare('INSERT INTO user_daily_quota VALUES(?,?,?)').run(d,'admin',54);
const b={provider:'nvidia',model:'nvidia/nemotron-3.5-lightning-30b-a3b',case_count:6,max_tokens:12};
let r=await req('compare',admin,{...b,model:'google/gemma-3-4b-it'});assert.equal(r.status,404);assert.equal(calls,0);
r=await req('compare',admin,b);assert.equal(r.status,200);assert.equal((await r.json()).remaining_daily_calls,0);assert.equal(calls,6);
r=await req('compare',admin,b);assert.equal(r.status,429);assert.equal((await r.json()).error,'personal_daily_quota_reached');assert.equal(calls,6);
const password='test-guest-password-very-long',salt='test-random-salt',hash=Buffer.from(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(salt+'\0'+password))).toString('hex');
db.prepare('INSERT INTO guest_access VALUES(?,?,?,?,60,0,0)').run('guest-test',salt,hash,new Date(Date.now()+3600000).toISOString());
const guest=await login('Basic '+Buffer.from('guest-test:'+password).toString('base64'));
r=await req('compare',guest,b);assert.equal(r.status,200);assert.equal((await r.json()).remaining_daily_calls,54);assert.equal(calls,12);
fail=true;r=await req('compare',guest,b);assert.equal(r.status,200);let j=await r.json();assert.equal(j.audit.length,1);assert.equal(j.remaining_daily_calls,53);assert.equal(db.prepare('SELECT used_calls FROM guest_access WHERE username=?').get('guest-test').used_calls,7);
db.prepare('INSERT INTO cf_safety_quota VALUES(?,60)').run(d);
r=await req('compare',guest,{...b,provider:'cloudflare',model:'@cf/ibm-granite/granite-4.0-h-micro'});assert.equal(r.status,429);assert.equal((await r.json()).error,'provider_safety_limit_reached');
assert.equal(db.prepare('SELECT calls FROM user_daily_quota WHERE day=? AND username=?').get(d,'guest-test').calls,7);
console.log('PASS independent user quota, existing guest lifetime cap, provider safeguard distinct, blocked Gemma no calls, partial refunds unattempted calls');
