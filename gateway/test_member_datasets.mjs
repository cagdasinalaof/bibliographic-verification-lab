import {DatabaseSync} from 'node:sqlite';
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import worker from './worker.mjs';
const db=new DatabaseSync(':memory:');
db.exec(readFileSync(new URL('./schema.sql',import.meta.url),'utf8'));
const D1={
 prepare(sql){ return {
  async all(){return {results:db.prepare(sql).all()}},
  bind(...p){return {async first(){return db.prepare(sql).get(...p)},
                    async run(){return db.prepare(sql).run(...p)},
                    async all(){return {results:db.prepare(sql).all(...p)}}}}
 }},async batch(items){db.exec('BEGIN');try{for(const item of items)await item.run();db.exec('COMMIT')}catch(err){db.exec('ROLLBACK');throw err}}
};
let calls=0;
const env={DB:D1,LAB_SESSION_BINDING_KEY:'a'.repeat(64),LAB_ACCESS_PASSWORD:'MockAdminOnly!1234',NVIDIA_API_KEY:'mock-only',AI:{async run(){calls++;throw Error('Unexpected provider call')}}};
globalThis.fetch=async()=>{calls++;throw Error('Unexpected network call')};
const req=(path,auth,body={})=>worker.fetch(new Request('https://fixture.invalid/v1/session/'+path,{method:'POST',headers:{Authorization:auth??'','Content-Type':'application/json'},body:JSON.stringify(body)}),env);
const basic=(u,p)=>'Basic '+Buffer.from(u+':'+p).toString('base64');
const login=async(u,p)=>{const r=await req('login',basic(u,p));assert.equal(r.status,200);const data=await r.json();assert.equal(data.username,u);return 'Bearer '+data.token};
const pwdA='mock-only-password-alpha-001',pwdB='mock-only-password-beta-002',pwdNew='mock-only-password-alpha-new-003';
async function guest(username,pwd,salt){
 const sha=Buffer.from(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(salt+'\0'+pwd))).toString('hex');
 db.prepare('INSERT INTO guest_access(username,salt,password_hash,expires,max_calls,used_calls,revoked) VALUES (?,?,?,?,60,0,0) ON CONFLICT(username) DO UPDATE SET salt=excluded.salt,password_hash=excluded.password_hash,expires=excluded.expires,revoked=0').run(username,salt,sha,new Date(Date.now()+3600000).toISOString());
}
await guest('fixture-alpha',pwdA,'fixture-salt-alpha');
await guest('fixture-beta',pwdB,'fixture-salt-beta');
const A=await login('fixture-alpha',pwdA),B=await login('fixture-beta',pwdB),admin=await login('admin',env.LAB_ACCESS_PASSWORD);
const rowA=['A1','Fictional Amber Atlas','2020','10','Fictional Amber Atlas','2020','11'];
const rowB=['B1','Fictional Blue Atlas','2021','20','Fictional Blue Atlas','2021','20'];
const action=(name,auth,body)=>req('datasets/'+name,auth,body);
async function jsonOK(resp){assert.equal(resp.status,200);const d=await resp.json();assert.equal(d.ok,true);assert(!Object.keys(d).includes('owner_key'));return d;}
for(const path of ['load','save','delete']){
 const result=await action(path,'',{synthetic_only:true,records:[rowA]});assert.equal(result.status,401);
}
for(const body of [
 {records:[rowA]},
 {synthetic_only:true,records:[]},
 {synthetic_only:true,records:[rowA,rowA]},
 {synthetic_only:true,records:[rowA,['A2',...rowA.slice(1)]]},
 {synthetic_only:true,records:[[rowA[0],'=invalid-formula',...rowA.slice(2)]]},
 {synthetic_only:true,records:[[rowA[0],'example@example.invalid',...rowA.slice(2)]]},
 {synthetic_only:true,records:[[rowA[0],'Fictional;semicolon',...rowA.slice(2)]]},
 {synthetic_only:true,records:[[rowA[0],rowA[1],'nonnumeric',...rowA.slice(3)]]},
 {synthetic_only:true,records:Array.from({length:151},(_,i)=>['X'+i,...rowA.slice(1)])},
 {synthetic_only:true,records:[['A1','X'.repeat(351000),...rowA.slice(2)]]}
])assert.equal((await action('save',A,body)).status,400);
assert.equal(db.prepare('SELECT COUNT(*) n FROM member_datasets').get().n,0);
assert.deepEqual((await jsonOK(await action('load',A))).records,[]);
await jsonOK(await action('save',A,{synthetic_only:true,records:[rowA],owner_key:'not-trusted'}));
assert.deepEqual((await jsonOK(await action('load',A))).records,[rowA]);
assert.deepEqual((await jsonOK(await action('load',B))).records,[]);
assert.deepEqual((await jsonOK(await action('load',admin))).records,[]);
await jsonOK(await action('save',B,{synthetic_only:true,records:[rowB]}));
assert.deepEqual((await jsonOK(await action('load',B))).records,[rowB]);
assert.deepEqual((await jsonOK(await action('load',A))).records,[rowA]);
await jsonOK(await action('delete',B));
assert.deepEqual((await jsonOK(await action('load',B))).records,[]);
assert.deepEqual((await jsonOK(await action('load',A))).records,[rowA]);
assert.equal((await req('logout',A)).status,200);
assert.equal((await action('load',A)).status,401);
const newA=await login('fixture-alpha',pwdA);
assert.deepEqual((await jsonOK(await action('load',newA))).records,[rowA]);
// Credential reissuance: the old session cannot inherit the reissued account dataset.
await guest('fixture-alpha',pwdNew,'fixture-salt-alpha-new');
assert.equal((await action('load',newA)).status,401);
const staleStatus=await req('status',newA);
const staleLocal=await req('local',newA);
console.log('Defensive candidate stale bearer after credential reissue: status='+staleStatus.status+' local='+staleLocal.status);
assert.equal(staleStatus.status,401);
assert.equal(staleLocal.status,401);
const reissued=await login('fixture-alpha',pwdNew);
assert.deepEqual((await jsonOK(await action('load',reissued))).records,[]);
const full=Array.from({length:150},(_,i)=>['X'+i,'Fictional Case '+i,'2024',String(i+1),'Fictional Case '+i,'2024',String(i+2)]);
assert.equal((await jsonOK(await action('save',reissued,{synthetic_only:true,records:full}))).records_count,150);
assert.deepEqual((await jsonOK(await action('load',reissued))).records,full);
await jsonOK(await action('delete',reissued));
assert.deepEqual((await jsonOK(await action('load',reissued))).records,[]);
db.prepare('UPDATE guest_access SET revoked=1 WHERE username=?').run('fixture-alpha');
assert.equal((await action('save',reissued,{synthetic_only:true,records:[rowA]})).status,401);
assert.equal((await action('delete',reissued)).status,401);
assert.equal(calls,0);
const stored=JSON.stringify(db.prepare('SELECT * FROM member_datasets').all());
for(const s of [pwdA,pwdB,pwdNew,A.slice(7),B.slice(7),'fixture-alpha','fixture-beta'])assert(!stored.includes(s));
console.log('PASS private dataset storage: unauthenticated blocked, input/cap validations, cross-member/admin isolation, 150-case save/load/delete, logout/reissue/revocation and no provider calls');
