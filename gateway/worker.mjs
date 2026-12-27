const NVA=new Set(["google/gemma-3-12b-it","google/gemma-3-4b-it","minimaxai/minimax-m3.1-flash","moonshotai/kimi-k3.1-pro","nvidia/nemotron-3-nano-omni-30b-a3b-reasoning","nvidia/nemotron-3-ultra-550b-a55b","nvidia/nemotron-3.5-bolt-e4b","nvidia/nemotron-3.5-lightning-30b-a3b","nvidia/nemotron-3.5-super-vl-120b-a12b","poolside/laguna-xs-2.1","qwen/qwen4-35b-a3b","stepfun-ai/step-5-preview","thinkingmachines/inkling-2-mini","thinkingmachines/inkling-2-small","z-ai/glm-5.3-flash"]); const CFA=new Set(["@cf/aisingapore/gemma-sea-lion-v4-27b-it","@cf/deepseek-ai/deepseek-r1-distill-qwen-32b","@cf/google/gemma-3-12b-it","@cf/google/gemma-4-26b-a4b-it","@cf/ibm-granite/granite-4.0-h-micro","@cf/meta/llama-2-7b-chat-fp16","@cf/meta/llama-3-8b-instruct","@cf/meta/llama-3-8b-instruct-awq","@cf/meta/llama-3.1-70b-instruct-fp8-fast","@cf/meta/llama-3.1-8b-instruct","@cf/meta/llama-3.1-8b-instruct-awq","@cf/meta/llama-3.1-8b-instruct-fp8","@cf/meta/llama-3.1-8b-instruct-fp8-fast","@cf/meta/llama-3.2-11b-vision-instruct","@cf/meta/llama-3.2-1b-instruct","@cf/meta/llama-3.2-3b-instruct","@cf/meta/llama-3.3-70b-instruct-fp8-fast","@cf/meta/llama-4-scout-17b-16e-instruct","@cf/mistral/mistral-7b-instruct-v0.1","@cf/mistralai/mistral-small-3.1-24b-instruct","@cf/moonshotai/kimi-k2.5","@cf/nvidia/nemotron-3-120b-a12b","@cf/openai/gpt-oss-120b","@cf/openai/gpt-oss-20b","@cf/qwen/qwen2.5-coder-32b-instruct","@cf/qwen/qwen3-30b-a3b-fp8","@cf/qwen/qwen3.8-27b","@cf/qwen/qwq-32b","@cf/zai-org/glm-4.7-flash"]); const CASES=[["D01","Exact match","Paper Lantern Atlas; 2024; 116","Paper Lantern Atlas; 2024; 116","MATCH"],["D02","Missing pages","The Violet Index; 2019; -","The Violet Index; 2019; 207","REVIEW"],["D03","Year conflict","A Garden of Glass; 2018; 144","A Garden of Glass; 2020; 144","CONFLICT"],["D04","Title case","Moonlit Terraces; 2023; 125","moonlit terraces; 2023; 125","MATCH"],["D05","Missing evidence title","The Copper Orchard; 2022; 191","-; 2022; 191","REVIEW"],["D06","Conflict despite missing field","Maps of Lichen; -; 92","Maps of Lichen; 2021; 97","CONFLICT"]]; const RULE="Compare fictional catalogue records: fields in order title; year; pages. All three fields are required. For title only, trim and collapse whitespace and ignore case; never change spelling, punctuation or word order. Compare years and page counts numerically. A dash means missing. If any corresponding pair of nonmissing values disagrees, output CONFLICT even if another field is missing. Otherwise if either record has a missing value, output REVIEW. Otherwise output MATCH. Return exactly one label MATCH, REVIEW or CONFLICT. Do not infer missing data.";
const CF_UNAVAILABLE=new Set(["@cf/deepseek-ai/deepseek-r1-distill-qwen-32b","@cf/google/gemma-3-12b-it","@cf/meta/llama-2-7b-chat-fp16","@cf/meta/llama-3-8b-instruct","@cf/meta/llama-3-8b-instruct-awq","@cf/meta/llama-3.1-70b-instruct-fp8-fast","@cf/meta/llama-3.1-8b-instruct","@cf/meta/llama-3.1-8b-instruct-awq","@cf/meta/llama-3.1-8b-instruct-fp8","@cf/meta/llama-3.1-8b-instruct-fp8-fast","@cf/meta/llama-3.2-1b-instruct","@cf/meta/llama-3.2-3b-instruct","@cf/mistral/mistral-7b-instruct-v0.1","@cf/moonshotai/kimi-k2.5","@cf/nvidia/nemotron-3-120b-a12b","@cf/qwen/qwen3-30b-a3b-fp8","@cf/qwen/qwq-32b"]);
const CF_CURRENT=new Set(["@cf/aisingapore/gemma-sea-lion-v4-27b-it","@cf/google/gemma-4-26b-a4b-it","@cf/ibm-granite/granite-4.0-h-micro","@cf/meta/llama-3.2-11b-vision-instruct","@cf/meta/llama-3.3-70b-instruct-fp8-fast","@cf/meta/llama-4-scout-17b-16e-instruct","@cf/mistralai/mistral-small-3.1-24b-instruct","@cf/openai/gpt-oss-120b","@cf/openai/gpt-oss-20b","@cf/qwen/qwen2.5-coder-32b-instruct","@cf/qwen/qwen3.8-27b","@cf/zai-org/glm-4.7-flash"]);
const DATASET="public-synthetic-v1.0";const LIMIT=60;const BATCH=6;const MAX_TOKENS=12;
const common={"Content-Type":"application/json; charset=utf-8","Cache-Control":"no-store","X-Content-Type-Options":"nosniff","Referrer-Policy":"no-referrer"};
function reply(data,status=200){return new Response(JSON.stringify(data),{status,headers:common})}
async function fixedEqual(a,b){const enc=new TextEncoder();const x=new Uint8Array(await crypto.subtle.digest("SHA-256",enc.encode(a))); const y=new Uint8Array(await crypto.subtle.digest("SHA-256",enc.encode(b)));let d=0;for(let i=0;i<32;i++)d|=x[i]^y[i];return d===0}
async function guestDigest(salt,password){const enc=new TextEncoder();const d=await crypto.subtle.digest("SHA-256",enc.encode(salt+"\0"+password));return Array.from(new Uint8Array(d),b=>b.toString(16).padStart(2,"0")).join("")}
async function authenticate(request,env){
  if(typeof env.LAB_ACCESS_PASSWORD!=="string"||env.LAB_ACCESS_PASSWORD.length<8||!env.DB)return {status:503};
  const hdr=request.headers.get("Authorization")||"";
  if(!hdr.startsWith("Basic ")||hdr.length>512)return {status:401};
  let supplied;try{supplied=new TextDecoder("utf-8",{fatal:true}).decode(Uint8Array.from(atob(hdr.slice(6)),c=>c.charCodeAt(0)))}catch{return {status:401}}
  const colon=supplied.indexOf(":");if(colon<1)return {status:401};
  const username=supplied.slice(0,colon),password=supplied.slice(colon+1);
  if(!/^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$/.test(username)||password.length>120)return {status:401};
  const bucket=String(Math.floor(Date.now()/900000));let allowed;
  try{allowed=await env.DB.prepare("INSERT INTO auth_attempts(bucket,attempts) VALUES(?1,1) ON CONFLICT(bucket) DO UPDATE SET attempts=attempts+1 WHERE attempts<30 RETURNING attempts").bind(bucket).first()}catch{return {status:503}}
  if(!allowed)return {status:429};
  if(username==="admin")return {status:(await fixedEqual(supplied,"admin:"+env.LAB_ACCESS_PASSWORD))?200:401,username:"admin"};
  // Guest credentials are owner-created random high-entropy passwords; never accept self-registration.
  if(password.length<20)return {status:401};
  let guest;try{guest=await env.DB.prepare("SELECT username,salt,password_hash FROM guest_access WHERE username=?1 AND revoked=0 AND expires>?2 AND used_calls < max_calls").bind(username,new Date().toISOString()).first()}catch{return {status:503}}
  const actual=await guestDigest(guest?.salt||"unused-dummy-salt",password);
  if(!guest||!(await fixedEqual(actual,guest.password_hash)))return {status:401};
  return {status:200,guest:guest.username,username:guest.username,guestSalt:guest.salt};
}
// Server-issued random bearer tokens; only SHA-256 digests are stored. No full IP or passwords.
const SESSION_MS=30*60*1000;
const hex=bytes=>Array.from(bytes,b=>b.toString(16).padStart(2,"0")).join("");
async function tokenHash(token){return hex(new Uint8Array(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(token))))}
// Separate secret solely for per-session admin credential binding; never exposed.
async function adminSessionBinding(env,sessionId){
 const key=env.LAB_SESSION_BINDING_KEY;
 if(typeof key!=="string"||!(/^[a-f0-9]{64}$/i.test(key))||
    typeof env.LAB_ACCESS_PASSWORD!=="string"||env.LAB_ACCESS_PASSWORD.length<8)return null;
 const enc=new TextEncoder();
 const raw=Uint8Array.from(key.match(/../g),v=>parseInt(v,16));
 const signingKey=await crypto.subtle.importKey("raw",raw,{name:"HMAC",hash:"SHA-256"},false,["sign"]);
 return hex(new Uint8Array(await crypto.subtle.sign("HMAC",signingKey,
   enc.encode("bvl-admin-session-binding-v1\0"+sessionId+"\0"+env.LAB_ACCESS_PASSWORD))));
}
async function sessionAuth(request,env){
 const header=request.headers.get("Authorization")||"";
 if(!/^Bearer [a-f0-9]{64}$/.test(header)||!env.DB)return {status:401};
 const hash=await tokenHash(header.slice(7)), now=new Date().toISOString();
 const row=await env.DB.prepare("SELECT session_id,username,signed_in,expires,last_seen FROM operator_sessions WHERE token_hash=?1 AND signed_out IS NULL AND expires>?2").bind(hash,now).first();
 if(!row)return {status:401};
 if(row.username==="admin"){
  const current=await adminSessionBinding(env,row.session_id);
  if(!current)return {status:401};
  const binding=await env.DB.prepare("SELECT binding_digest FROM admin_session_bindings WHERE session_id=?1").bind(row.session_id).first();
  // Legacy admin bearers without an epoch binding fail closed; re-login required.
  if(!binding||!(await fixedEqual(binding.binding_digest,current)))return {status:401};
 }else{
  const g=await env.DB.prepare("SELECT username,salt FROM guest_access WHERE username=?1 AND revoked=0 AND expires>?2").bind(row.username,now).first();
  if(!g?.salt)return {status:401};
  // Bind each guest bearer to its credential epoch on every session route.
  // A revoked or reissued account may not inherit an earlier authenticated session.
  const owner=await tokenHash("bvl-member-dataset-v1:"+row.username+"\0"+g.salt);
  const binding=await env.DB.prepare("SELECT owner_key FROM member_dataset_sessions WHERE session_id=?1").bind(row.session_id).first();
  if(!binding||!(await fixedEqual(binding.owner_key,owner)))return {status:401};
 }
 return {status:200,username:row.username,guest:row.username==="admin"?undefined:row.username,session:row,hash};
}
// Private, explicitly saved fictional catalogue datasets. One bounded dataset per account.
// No username, session token, or credentials are stored in this table.
const DATASET_BODY_LIMIT=350000;
async function privateDatasetOwner(env,auth,now){
 if(auth.username==="admin")return tokenHash("bvl-member-dataset-v1:admin");
 // Credential reissue receives a new salt/owner; another account cannot inherit the old dataset.
 const row=await env.DB.prepare("SELECT salt FROM guest_access WHERE username=?1 AND revoked=0 AND expires>?2").bind(auth.username,now).first();
 if(!row?.salt)return null;
 return tokenHash("bvl-member-dataset-v1:"+auth.username+"\0"+row.salt);
}
async function boundedRequestJSON(request,limit){
 const declared=request.headers.get("Content-Length");
 if(declared!==null&&(!/^\d+$/.test(declared)||Number(declared)>limit))throw Error("request_too_large");
 if(!request.body)throw Error("invalid_json");
 const reader=request.body.getReader(),chunks=[];let n=0;
 try{while(true){const {value,done}=await reader.read();if(done)break;n+=value.byteLength;if(n>limit){try{await reader.cancel()}catch{}throw Error("request_too_large")}chunks.push(value)}}finally{reader.releaseLock()}
 const all=new Uint8Array(n);let offset=0;for(const chunk of chunks){all.set(chunk,offset);offset+=chunk.byteLength}
 return JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(all));
}
async function boundedDatasetJSON(request){return boundedRequestJSON(request,DATASET_BODY_LIMIT)}
function validatedDataset(records){
 if(!Array.isArray(records)||records.length<1||records.length>150)throw Error("invalid_dataset");
 const ids=new Set(),pairs=new Set();
 return records.map(row=>{
  if(!Array.isArray(row)||row.length!==7||row.some(x=>typeof x!=="string"))throw Error("invalid_dataset");
  const checked=row.map((raw,i)=>{
   const v=raw.trim();
   if(i===0){if(!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,49}$/.test(v))throw Error("invalid_dataset");return v}
   if(v===""||v==="-")return "-";
   if(/^[=+@-]/.test(v)||/[\u0000-\u001f\u007f]/.test(v))throw Error("invalid_dataset");
   if(i===1||i===4){if(v.length>200||v.includes(";")||/\bhttps?:\/\/|\b[^\s@]+@[^\s@]+\.[^\s@]+\b/i.test(v))throw Error("invalid_dataset");return v}
   if(!/^[0-9]{1,12}$/.test(v))throw Error("invalid_dataset");
   return v;
  });
  const pair=JSON.stringify(checked.slice(1).map((v,i)=>v==="-"?null:i%3===0?v.replace(/\s+/gu," ").toLowerCase():BigInt(v).toString()));
  if(ids.has(checked[0])||pairs.has(pair))throw Error("invalid_dataset");ids.add(checked[0]);pairs.add(pair);
  return checked;
 });
}
async function privateDatasetRoute(path,request,env,auth,now){
 const owner=await privateDatasetOwner(env,auth,now);
 const binding=owner&&await env.DB.prepare("SELECT owner_key FROM member_dataset_sessions WHERE session_id=?1").bind(auth.session.session_id).first();
 if(!owner||!binding||!(await fixedEqual(binding.owner_key,owner)))return reply({error:"authentication_required"},401);
 if(path==="/v1/session/datasets/load"){
  const row=await env.DB.prepare("SELECT records_json,updated_at FROM member_datasets WHERE owner_key=?1").bind(owner).first();
  if(!row)return reply({ok:true,records:[],updated_at:null});
  let records;try{records=validatedDataset(JSON.parse(row.records_json))}catch{return reply({error:"dataset_integrity_failed"},503)}
  return reply({ok:true,records,updated_at:row.updated_at});
 }
 if(path==="/v1/session/datasets/delete"){
  await env.DB.prepare("DELETE FROM member_datasets WHERE owner_key=?1").bind(owner).run();
  return reply({ok:true});
 }
 if(path==="/v1/session/datasets/save"){
  let records;try{const body=await boundedDatasetJSON(request);if(body.synthetic_only!==true)throw Error("invalid_dataset");records=validatedDataset(body.records)}catch{return reply({error:"invalid_dataset"},400)}
  await env.DB.prepare("INSERT INTO member_datasets(owner_key,records_json,records_count,updated_at) VALUES(?1,?2,?3,?4) ON CONFLICT(owner_key) DO UPDATE SET records_json=excluded.records_json,records_count=excluded.records_count,updated_at=excluded.updated_at").bind(owner,JSON.stringify(records),records.length,now).run();
  return reply({ok:true,records_count:records.length,updated_at:now});
 }
 return reply({error:"not_found"},404);
}

async function sessionRoute(path,request,env){
 if(path==="/v1/session/login"){
  const auth=await authenticate(request,env);if(auth.status!==200)return reply({error:"authentication_required"},auth.status);
  const now=new Date(), signed_in=now.toISOString(), expires=new Date(now.getTime()+SESSION_MS).toISOString();
  const token=hex(crypto.getRandomValues(new Uint8Array(32))), hash=await tokenHash(token), session_id=crypto.randomUUID();
  const datasetOwner=await tokenHash("bvl-member-dataset-v1:"+auth.username+(auth.username==="admin"?"":"\0"+auth.guestSalt));
  const adminBinding=auth.username==="admin"?await adminSessionBinding(env,session_id):null;
  if(auth.username==="admin"&&!adminBinding)return reply({error:"session_unavailable"},503);
  // Limited operational records. Expired sessions are closed at their last observed activity, not claimed as actual logout.
  await env.DB.batch([
   env.DB.prepare("UPDATE operator_sessions SET signed_out=last_seen,end_reason='expired' WHERE signed_out IS NULL AND expires<=?1").bind(signed_in),
   env.DB.prepare("DELETE FROM operator_session_runs WHERE created<?1").bind(new Date(now.getTime()-30*86400000).toISOString()),
   env.DB.prepare("DELETE FROM operator_sessions WHERE signed_in<?1").bind(new Date(now.getTime()-30*86400000).toISOString()),
   env.DB.prepare("DELETE FROM admin_session_bindings WHERE created_at<?1").bind(new Date(now.getTime()-30*86400000).toISOString()),
   env.DB.prepare("INSERT INTO operator_sessions(token_hash,session_id,username,signed_in,expires,last_seen) VALUES(?1,?2,?3,?4,?5,?4)").bind(hash,session_id,auth.username,signed_in,expires),
   env.DB.prepare("DELETE FROM member_dataset_sessions WHERE created_at<?1").bind(new Date(now.getTime()-30*86400000).toISOString()),
   env.DB.prepare("INSERT INTO member_dataset_sessions(session_id,owner_key,created_at) VALUES(?1,?2,?3)").bind(session_id,datasetOwner,signed_in),
   ...(adminBinding?[env.DB.prepare("INSERT INTO admin_session_bindings(session_id,binding_digest,created_at) VALUES(?1,?2,?3)").bind(session_id,adminBinding,signed_in)]:[])
  ]);
  return reply({username:auth.username,signed_in,expires,token,remaining_daily_calls:await remaining(env,auth.username)});
 }
 const auth=await sessionAuth(request,env);if(auth.status!==200)return reply({error:"authentication_required"},401);
 const now=new Date().toISOString();
 if(path.startsWith("/v1/session/datasets/"))return privateDatasetRoute(path,request,env,auth,now);
 if(path==="/v1/session/logout"){
  await env.DB.prepare("UPDATE operator_sessions SET signed_out=?1,last_seen=?1,end_reason='logout' WHERE token_hash=?2 AND signed_out IS NULL").bind(now,auth.hash).run();
  return reply({signed_out:now});
 }
 if(path==="/v1/session/status"){
  await env.DB.prepare("UPDATE operator_sessions SET last_seen=?1 WHERE token_hash=?2 AND signed_out IS NULL").bind(now,auth.hash).run();
  return reply({username:auth.username,signed_in:auth.session.signed_in,expires:auth.session.expires,remaining_daily_calls:await remaining(env,auth.username)});
 }
 if(path==="/v1/session/catalog"){
  if(!env.NVIDIA_API_KEY)return reply({error:"provider_not_configured"},503);
  try{
   const result=await fetch("https://integrate.api.nvidia.com/v1/models",{method:"GET",redirect:"error",headers:{Authorization:"Bearer "+env.NVIDIA_API_KEY,Accept:"application/json"},signal:AbortSignal.timeout(10000)});
   if(!result.ok)return reply({cloudflare:[...CF_CURRENT],nvidia_status:"provider_http_"+result.status},200);
   const content=await result.text();if(content.length>500000)return reply({error:"oversize_response"},503);
   const data=JSON.parse(content);if(!Array.isArray(data.data))return reply({error:"invalid_catalog"},503);
   const advertised=new Set(data.data.map(x=>x.id).filter(x=>typeof x==="string"));
   return reply({cloudflare:[...CF_CURRENT],nvidia_listed:[...NVA].filter(m=>advertised.has(m)),nvidia_not_listed:[...NVA].filter(m=>!advertised.has(m)),nvidia_status:"catalog_verified"});
  }catch{return reply({cloudflare:[...CF_CURRENT],nvidia_status:"catalog_unavailable"},200)}
 }
 if(path==="/v1/session/admin-dashboard"){
  if(auth.username!=="admin")return reply({error:"access_denied"},403);
  const day=now.slice(0,10), cutoff=new Date(Date.now()-30*86400000).toISOString();
  const [guestRows,adminQuota,sessionRows,eventRows,totals,cloudQuota]=await Promise.all([
   env.DB.prepare("SELECT g.username,g.expires AS expires_at,g.revoked,g.max_calls,g.used_calls,COALESCE(q.calls,0) AS today_calls FROM guest_access g LEFT JOIN user_daily_quota q ON g.username=q.username AND q.day=?1 ORDER BY g.username LIMIT 500").bind(day).all(),
   env.DB.prepare("SELECT calls FROM user_daily_quota WHERE day=?1 AND username='admin'").bind(day).first(),
   env.DB.prepare("SELECT username,signed_in AS started_at,signed_out AS ended_at,expires AS expires_at,last_seen,end_reason,remote_runs AS query_count,local_runs,CAST(MAX(0,(julianday(COALESCE(signed_out,last_seen))-julianday(signed_in))*86400) AS INTEGER) AS duration_seconds FROM operator_sessions WHERE signed_in>=?1 ORDER BY signed_in DESC LIMIT 200").bind(cutoff).all(),
   env.DB.prepare("SELECT s.username,r.model,r.provider,r.status,r.created AS at,CASE WHEN json_valid(p.payload) THEN json_array_length(json_extract(p.payload,'$.audit')) ELSE NULL END AS case_count FROM operator_session_runs r JOIN operator_sessions s ON s.session_id=r.session_id LEFT JOIN results p ON p.run_id=r.run_id WHERE r.created>=?1 ORDER BY r.created DESC LIMIT 300").bind(cutoff).all(),
   env.DB.prepare("SELECT COUNT(*) AS total_sessions,COALESCE(SUM(remote_runs),0) AS total_runs,COALESCE(SUM(local_runs),0) AS local_runs,COALESCE(SUM(CASE WHEN signed_out IS NULL AND expires>?2 THEN 1 ELSE 0 END),0) AS active_sessions,(SELECT COALESCE(SUM(calls),0) FROM user_daily_quota WHERE day=?3) AS today_calls FROM operator_sessions WHERE signed_in>=?1").bind(cutoff,now,day).first(),
   env.DB.prepare("SELECT calls FROM cf_safety_quota WHERE day=?1").bind(day).first()
  ]);
  const count=Math.max(0,Number(adminQuota?.calls)||0);
  const users=[{username:"admin",role:"admin",active:true,expires_at:null,used_calls:count,remaining:Math.max(0,LIMIT-count),quota:LIMIT,lifetime_remaining:null},...guestRows.results.map(g=>({username:g.username,role:"guest",active:!g.revoked&&g.expires_at>now&&g.used_calls<g.max_calls,expires_at:g.expires_at,used_calls:g.today_calls,remaining:Math.min(Math.max(0,LIMIT-g.today_calls),Math.max(0,g.max_calls-g.used_calls)),quota:LIMIT,lifetime_remaining:Math.max(0,g.max_calls-g.used_calls)}))];
  const sessions=sessionRows.results.map(r=>({...r,role:r.username==="admin"?"admin":"guest",country:null,network_hash:null,end_reason:r.end_reason||(r.expires_at<=now?"expired":"active")}));
  let analytics={available:false};
  if(env.ANALYTICS){try{
   const unix=Math.floor(Date.now()/1000), since=unix-30*86400, recent=unix-86400;
   const [a,c,d]=await Promise.all([
    env.ANALYTICS.prepare("SELECT COUNT(*) AS visits_30d,ROUND(AVG(seconds)) AS avg_seconds,COUNT(DISTINCT CASE WHEN started>=?2 THEN ip_tag END) AS distinct_recent_networks FROM visits WHERE started>=?1").bind(since,recent).first(),
    env.ANALYTICS.prepare("SELECT country,COUNT(*) AS visits FROM visits WHERE started>=?1 GROUP BY country ORDER BY visits DESC LIMIT 50").bind(since).all(),
    env.ANALYTICS.prepare("SELECT device,COUNT(*) AS visits FROM visits WHERE started>=?1 GROUP BY device ORDER BY visits DESC LIMIT 20").bind(since).all()
   ]);
   analytics={available:true,visits_30d:a.visits_30d,avg_seconds:a.avg_seconds,distinct_recent_networks:a.distinct_recent_networks,countries:c.results,devices:d.results,note:"Opt-in visitor analytics only, separate from operator accounts; 30-day aggregate visits, rotating network pseudonyms counted over the last 24 hours, not unique people."};
  }catch{}}
  return reply({users,sessions,events:eventRows.results,analytics,summary:{total_users:users.length,active_users:users.filter(u=>u.active).length,active_sessions:totals.active_sessions,total_sessions:totals.total_sessions,today_calls:totals.today_calls,total_runs:totals.total_runs,local_runs:totals.local_runs,cloudflare_guard_used:cloudQuota?.calls||0,cloudflare_guard_limit:CF_SAFETY_LIMIT},privacy:{retention_days:30,network_note:"No full IP is stored; optional visitor analytics is separate from operator accounts. A proxy address is not a visitor IP.",limits:{users:500,sessions:200,events:300},quota_day:day}});
 }
 if(path==="/v1/session/records"){
  if(auth.username!=="admin")return reply({error:"access_denied"},403);
  const result=await env.DB.prepare("SELECT session_id,username,signed_in,expires,last_seen,signed_out,end_reason,remote_runs,reserved_calls,local_runs,CAST((julianday(COALESCE(signed_out,last_seen))-julianday(signed_in))*86400 AS INTEGER) AS observed_seconds FROM operator_sessions ORDER BY signed_in DESC LIMIT 100").all();
  const runs=await env.DB.prepare("SELECT run_id,session_id,created,provider,model,status,calls_reserved FROM operator_session_runs ORDER BY created DESC LIMIT 100").all();
  return reply({sessions:result.results,runs:runs.results});
 }
 if(path==="/v1/session/local"){
  await env.DB.prepare("UPDATE operator_sessions SET local_runs=local_runs+1,last_seen=?1 WHERE token_hash=?2 AND signed_out IS NULL").bind(now,auth.hash).run();
  return reply({ok:true});
 }
 return reply({error:"not_found"},404);
}
const CF_SAFETY_LIMIT=60; // separate conservative account-level cost guard for Workers AI, NOT personal quota
const dayUTC=()=>new Date().toISOString().slice(0,10);
async function remaining(env,user,day=dayUTC()){
 const q=await env.DB.prepare("SELECT calls FROM user_daily_quota WHERE day=?1 AND username=?2").bind(day,user).first();
 return Math.max(0,LIMIT-(q?.calls||0));
}
async function refund(env,auth,day,n,cf,guest){
 if(n<=0)return;
 const q=[env.DB.prepare("UPDATE user_daily_quota SET calls=MAX(0,calls-?1) WHERE day=?2 AND username=?3").bind(n,day,auth.username)];
 if(cf)q.push(env.DB.prepare("UPDATE cf_safety_quota SET calls=MAX(0,calls-?1) WHERE day=?2").bind(n,day));
 if(guest)q.push(env.DB.prepare("UPDATE guest_access SET used_calls=MAX(0,used_calls-?1) WHERE username=?2").bind(n,auth.guest));
 await env.DB.batch(q);
}
async function reserveUser(env,auth,provider){
 const day=dayUTC();
 const q=await env.DB.prepare("INSERT INTO user_daily_quota(day,username,calls) VALUES(?1,?2,6) ON CONFLICT(day,username) DO UPDATE SET calls=calls+6 WHERE calls<=54 RETURNING calls").bind(day,auth.username).first();
 if(!q)return {error:"personal_daily_quota_reached"};
 let cf=false,guest=false;
 try{
  if(provider==="cloudflare"){
   const c=await env.DB.prepare("INSERT INTO cf_safety_quota(day,calls) VALUES(?1,6) ON CONFLICT(day) DO UPDATE SET calls=calls+6 WHERE calls<=54 RETURNING calls").bind(day).first();
   if(!c){await refund(env,auth,day,6,false,false);return {error:"provider_safety_limit_reached"}}
   cf=true;
  }
  if(auth.guest){
   const g=await env.DB.prepare("UPDATE guest_access SET used_calls=used_calls+6 WHERE username=?1 AND revoked=0 AND expires>?2 AND used_calls+6<=max_calls RETURNING used_calls").bind(auth.guest,new Date().toISOString()).first();
   if(!g){await refund(env,auth,day,6,cf,false);return {error:"guest_quota_or_expiry"}}
   guest=true;
  }
 }catch{return {error:"quota_unavailable"}}
 return {day,cf,guest};
}
function cfError(e){
 const msg=String(e?.message||"").slice(0,600);
 const internal=String(e?.code||"")||((msg.match(/\b(5007|3042|5028|5035|5018|3041|5016|3023|3036|3040|3007|3008|3006)\b/)||[])[1]||"");
 const statuses={"5007":404,"3042":404,"5028":410,"5035":403,"5018":403,"3041":403,"5016":403,"3023":403,"3036":429,"3040":429,"3007":408,"3008":408,"3006":413};
 if(statuses[internal])return "provider_http_"+statuses[internal];
 if(/deprecated|no such model|invalid model name/i.test(msg))return "provider_http_410";
 if(/requires.*paid plan|not allowed|agreement/i.test(msg))return "provider_http_403";
 if(/rate limit|quota|allocation|capacity/i.test(msg))return "provider_http_429";
 if(/timeout/i.test(msg))return "provider_http_408";
 return "provider_call_failed";
}
function activeSecrets(env){return [env.NVIDIA_API_KEY,env.LAB_ACCESS_PASSWORD,env.LAB_SESSION_BINDING_KEY].filter(s=>typeof s==="string"&&s.length>=8)}
function safeRaw(v,env){if(typeof v!=="string")return "";let raw=v;for(const s of activeSecrets(env))raw=raw.split(s).join("[redacted]");return raw.slice(0,4000).trim()}
function safeReportedModel(v,env,requested){return typeof v==="string"&&v.length<=200&&(v===requested||NVA.has(v)||CF_CURRENT.has(v))&&!activeSecrets(env).some(s=>v.includes(s))?v:null}
function safeUsage(v){if(!v||typeof v!=="object")return null;const out={};for(const k of ["prompt_tokens","completion_tokens","total_tokens"])if(Number.isSafeInteger(v[k])&&v[k]>=0&&v[k]<=10000000)out[k]=v[k];return out}
async function infer(provider,model,a,b,env){const messages=[{role:"user",content:RULE+"\nCandidate: "+a+"\nEvidence: "+b}];if(provider==="nvidia"){const result=await fetch("https://integrate.api.nvidia.com/v1/chat/completions",{method:"POST",redirect:"error",headers:{"Authorization":"Bearer "+env.NVIDIA_API_KEY,"Content-Type":"application/json","Accept":"application/json"},body:JSON.stringify({model,messages,max_tokens:MAX_TOKENS,temperature:0,stream:false}),signal:AbortSignal.timeout(15000)});if(!result.ok)return {error:"provider_http_"+result.status};const j=await result.json();return {text:j?.choices?.[0]?.message?.content,reported_model:typeof j?.model==="string"?j.model:null,usage:j?.usage??null}}const result=await env.AI.run(model,{messages,max_tokens:MAX_TOKENS,temperature:0});return {text:result?.response??result?.choices?.[0]?.message?.content,reported_model:null,usage:result?.usage??null};}
export default {async fetch(request,env){const u=new URL(request.url);if(u.pathname==="/health"&&request.method==="GET")return reply({service:"bibliographic-verification-operator",auth_required:true,case_count:BATCH,daily_call_limit:LIMIT,daily_limit_scope:"per_user",cloudflare_safety_limit:CF_SAFETY_LIMIT,cloudflare_enabled:env.CF_FREE_ENABLED==="true",dataset:DATASET});if(u.protocol!=="https:")return reply({error:"https_required"},403);if(request.method==="POST"&&u.pathname.startsWith("/v1/session/")){try{return await sessionRoute(u.pathname,request,env)}catch{return reply({error:"session_unavailable"},503)}}if(request.method!=="POST"||u.pathname!=="/v1/compare")return reply({error:"not_found"},404);
const auth=(request.headers.get("Authorization")||"").startsWith("Bearer ")?await sessionAuth(request,env):await authenticate(request,env);if(auth.status!==200)return reply({error:auth.status===401?"authentication_required":auth.status===429?"login_rate_limit":"service_locked"},auth.status);if(!request.headers.get("Content-Type")?.toLowerCase().startsWith("application/json"))return reply({error:"json_required"},415);let body;try{body=await boundedRequestJSON(request,1024)}catch(e){return e?.message==="request_too_large"?reply({error:"request_too_large"},413):reply({error:"invalid_json"},400)}
if(!body||typeof body!=="object"||Array.isArray(body)||Object.keys(body).sort().join(",")!=="case_count,max_tokens,model,provider"||body.case_count!==BATCH||body.max_tokens!==MAX_TOKENS)return reply({error:"fixed_six_cases_only"},400);
const {provider,model}=body;if(provider==="nvidia"){if(model==="google/gemma-3-4b-it"||model==="google/gemma-3-12b-it")return reply({error:"model_endpoint_unavailable"},404);if(!NVA.has(model)||!env.NVIDIA_API_KEY)return reply({error:"unavailable_model_or_provider"},403)}else if(provider==="cloudflare"){if(CF_UNAVAILABLE.has(model))return reply({error:"model_endpoint_unavailable"},404);if(!CF_CURRENT.has(model)||!CFA.has(model)||env.CF_FREE_ENABLED!=="true"||!env.AI)return reply({error:"cloudflare_free_access_not_enabled"},403)}else return reply({error:"unavailable_provider"},403);
let quota;try{quota=await reserveUser(env,auth,provider)}catch{return reply({error:"quota_unavailable"},503)}if(quota.error)return reply({error:quota.error},quota.error==="quota_unavailable"?503:429);const start=Date.now(),run_id=crypto.randomUUID();const rows=[],audit=[];
if(auth.session){try{await env.DB.batch([env.DB.prepare("UPDATE operator_sessions SET remote_runs=remote_runs+1,reserved_calls=reserved_calls+6,last_seen=?1 WHERE token_hash=?2").bind(new Date().toISOString(),auth.hash),env.DB.prepare("INSERT INTO operator_session_runs(run_id,session_id,created,provider,model,status,calls_reserved) VALUES(?1,?2,?3,?4,?5,'started',6)").bind(run_id,auth.session.session_id,new Date().toISOString(),provider,model)]);}catch{try{await refund(env,auth,quota.day,6,quota.cf,quota.guest)}catch{}return reply({error:"session_log_unavailable"},503)}}
const qualified=(provider==="nvidia"?"NVIDIA NIM:":"Cloudflare Workers AI:")+model;
for(const [id,category,a,b,gold] of CASES){let r;try{r=await infer(provider,model,a,b,env)}catch(e){r={error:provider==="cloudflare"?cfError(e):"provider_call_failed"}}if(r.error){audit.push({id,status:r.error});break}const raw=safeRaw(r.text,env);const label=/^(MATCH|REVIEW|CONFLICT)$/.test(raw.toUpperCase())?raw.toUpperCase():"INVALID";rows.push([qualified,id,category,a,b,gold,label,raw,label===gold?"Correct":"Incorrect"]);audit.push({id,status:"complete",reported_model:safeReportedModel(r.reported_model,env,model),usage:safeUsage(r.usage)});}
// Reserve six to prevent concurrent overrun, return only the unattempted portion after a partial response.
try{await refund(env,auth,quota.day,BATCH-audit.length,quota.cf,quota.guest)}catch{return reply({error:"quota_unavailable"},503)}
const response={dataset:DATASET,provider,requested_model:model,status:rows.length===BATCH?"complete":"partial",rows,audit,elapsed_seconds:(Date.now()-start)/1000,run_id,remaining_daily_calls:await remaining(env,auth.username,quota.day),settings:{max_tokens:MAX_TOKENS,temperature:0,case_count:BATCH}};
try{await env.DB.prepare("INSERT INTO results(run_id,created,provider,model,payload) VALUES(?1,?2,?3,?4,?5)").bind(run_id,new Date().toISOString(),provider,model,JSON.stringify(response)).run()}catch{return reply({error:"result_storage_failed"},503)}if(auth.session){try{await env.DB.batch([env.DB.prepare("UPDATE operator_session_runs SET status=?1 WHERE run_id=?2").bind(response.status,run_id),env.DB.prepare("UPDATE operator_sessions SET last_seen=?1 WHERE token_hash=?2 AND signed_out IS NULL").bind(new Date().toISOString(),auth.hash)]);}catch{return reply({error:"session_log_unavailable"},503)}}return reply(response);}};

