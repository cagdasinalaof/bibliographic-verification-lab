import {DatabaseSync} from 'node:sqlite';
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import worker from './worker.mjs';
const db=new DatabaseSync(':memory:');db.exec(readFileSync(new URL('./schema.sql',import.meta.url),'utf8'));
const D1={prepare(sql){return {async all(){return {results:db.prepare(sql).all()}},bind(...p){return {
 async first(){return db.prepare(sql).get(...p)},async run(){return db.prepare(sql).run(...p)},async all(){return {results:db.prepare(sql).all(...p)}}
}}}},async batch(items){for(const item of items)await item.run()}};
let providerCalls=0;
const env={DB:D1,LAB_SESSION_BINDING_KEY:'a'.repeat(64),LAB_ACCESS_PASSWORD:'fixture-admin-dummy-pass',NVIDIA_API_KEY:'fixture-only-key',AI:{async run(){providerCalls++;throw Error('network forbidden')}}};
globalThis.fetch=async()=>{providerCalls++;throw Error('network forbidden')};
const headers={Authorization:'Basic '+Buffer.from('admin:'+env.LAB_ACCESS_PASSWORD).toString('base64'),'Content-Type':'application/json'};
let pulls=0,cancelled=false;
const stream=new ReadableStream({pull(controller){pulls++;if(pulls<=10)controller.enqueue(new Uint8Array(512).fill(88));else controller.close()},cancel(){cancelled=true}},{highWaterMark:0});
const r=await worker.fetch(new Request('https://fixture.invalid/v1/compare',{method:'POST',headers,body:stream,duplex:'half'}),env);
console.log('Finite synthetic oversized body: HTTP',r.status,'stream cancelled',cancelled,'chunks requested',pulls,'provider calls',providerCalls);
assert.equal(r.status,413);assert.equal(providerCalls,0);assert(cancelled);assert(pulls<=4);
const malformed=await worker.fetch(new Request('https://fixture.invalid/v1/compare',{method:'POST',headers,body:'not-json'}),env);
assert.equal(malformed.status,400);assert.equal(providerCalls,0);
assert.equal(db.prepare('SELECT COUNT(*) n FROM user_daily_quota').get().n,0);
console.log('PASS bounded streaming rejection, malformed requests before quota reservation, no provider call');
