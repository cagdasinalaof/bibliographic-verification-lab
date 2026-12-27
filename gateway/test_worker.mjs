import assert from 'node:assert/strict';
import {webcrypto,randomUUID} from 'node:crypto';
if(!globalThis.crypto)globalThis.crypto={subtle:webcrypto.subtle,randomUUID};
import worker from './worker.mjs';
let attempts=0,quota=0,cfQuota=0,calls=0,callsAI=0,stored=0;
const env={LAB_SESSION_BINDING_KEY:'a'.repeat(64),LAB_ACCESS_PASSWORD:"Test2!xx",NVIDIA_API_KEY:"fake-test-key",CF_FREE_ENABLED:"false",DB:{prepare(sql){return {bind(){return {async first(){if(sql.includes("auth_attempts"))return attempts<30?{attempts:++attempts}:null;if(sql.startsWith("SELECT calls FROM user_daily_quota"))return {calls:quota};if(sql.includes("INSERT INTO user_daily_quota"))return quota<=54?{calls:quota+=6}:null;if(sql.includes("cf_safety_quota"))return cfQuota<=54?{calls:cfQuota+=6}:null;throw Error("bad SQL")},async run(){stored++;return {success:true}}}}}}},AI:{async run(){callsAI++;return {response:"MATCH"}}}};
globalThis.fetch=async (url,o)=>{assert.equal(url,"https://integrate.api.nvidia.com/v1/chat/completions");assert.equal(o.redirect,"error");assert.equal(o.headers.Authorization,"Bearer fake-test-key");const p=JSON.parse(o.body);assert.equal(p.max_tokens,12);assert(!JSON.stringify(p).includes("fake-test-key"));calls++;return new Response(JSON.stringify({choices:[{message:{content:"MATCH"}}],model:p.model,usage:{prompt_tokens:57,completion_tokens:1}}))};
const b={provider:"nvidia",model:"nvidia/nemotron-3.5-lightning-30b-a3b",case_count:6,max_tokens:12};
function req(body=b,credentials="admin:Test2!xx",url="https://lab.example/v1/compare"){return new Request(url,{method:"POST",headers:{"Content-Type":"application/json",...(credentials?{Authorization:"Basic "+Buffer.from(credentials).toString("base64")}: {})},body:JSON.stringify(body)})}
let r=await worker.fetch(req(b,''),env);assert.equal(r.status,401);assert.equal(calls,0);r=await worker.fetch(req(b,"admin:bad"),env);assert.equal(r.status,401);assert.equal(calls,0);
r=await worker.fetch(req({...b,prompt:"untrusted"}),env);assert.equal(r.status,400);assert.equal(quota,0);
r=await worker.fetch(req({...b,model:"unknown"}),env);assert.equal(r.status,403);assert.equal(calls,0);
r=await worker.fetch(req({...b,provider:"cloudflare",model:"@cf/ibm-granite/granite-4.0-h-micro"}),env);assert.equal(r.status,403);assert.equal(callsAI,0);
r=await worker.fetch(req(),env);assert.equal(r.status,200);let j=await r.json();assert.equal(j.status,"complete");assert.equal(j.rows.length,6);assert.equal(calls,6);assert.equal(quota,6);assert.equal(stored,1);assert(!JSON.stringify(j).includes("fake-test-key"));assert(!JSON.stringify(j).includes("Test2!xx"));
quota=60;r=await worker.fetch(req(),env);assert.equal(r.status,429);assert.equal(calls,6);
attempts=30;quota=0;r=await worker.fetch(req(),env);assert.equal(r.status,429);assert.equal(calls,6);
attempts=0;r=await worker.fetch(req(),{...env,LAB_ACCESS_PASSWORD:"short"});assert.equal(r.status,503);assert.equal(calls,6);
env.CF_FREE_ENABLED="true";r=await worker.fetch(req({...b,provider:"cloudflare",model:"@cf/ibm-granite/granite-4.0-h-micro"}),env);assert.equal(r.status,200);assert.equal(callsAI,6);j=await r.json();assert.equal(j.rows.length,6);
console.log("PASS: auth, wrong credentials, fixed payload, unknown model, CF disabled, six-call quota, daily cap, login throttle, short-password lock, mock CF binding, secrets not leaked");
