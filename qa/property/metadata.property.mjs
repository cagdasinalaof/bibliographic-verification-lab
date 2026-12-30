import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import * as fc from 'fast-check';

// Exercise the actual public hydration script in a synthetic DOM model. No
// browser/network, private records, model requests or authentication are used.
const source = fs.readFileSync(new URL('../../public_metadata.js', import.meta.url), 'utf8');
const script = new vm.Script(source);
const canonical = 'https://cagdasinal-bibliographic-verification-demo.hf.space/';
const description = 'Early-stage civilian research prototype exploring AI model agreement, correctness and independent evidence through fictional library catalogue records.';
const title = 'Bibliographic Verification Lab';
const expected = [
  ['link','rel','canonical','href',canonical],
  ['link','rel','ard','href',canonical+'.well-known/ard.json'],
  ['meta','name','description','content',description],
  ['meta','property','og:title','content',title],
  ['meta','property','og:description','content',description],
  ['meta','property','og:url','content',canonical],
  ['meta','property','og:type','content','website'],
  ['meta','name','twitter:title','content',title],
  ['meta','name','twitter:description','content',description],
  ['meta','name','twitter:card','content','summary'],
];
const configurable = [
  ...expected.map(([tag,key,name,valueKey]) => ({tag,key,name,valueKey})),
  ...[['meta','property','og:image'],['meta','name','twitter:image'],['meta','name','twitter:creator'],
      ['meta','name','viewport'],['meta','name','robots'],['meta','name','x-prototype-marker'],
      ['meta','property','og:locale'],['meta','name','twitter:site'],['link','rel','stylesheet'],
      ['link','rel','alternate']].map(([tag,key,name]) => ({tag,key,name,valueKey:tag==='link'?'href':'content'})),
];
const platformDefaults = new Set(['@Gradio','https://raw.githubusercontent.com/gradio-app/gradio/main/js/_website/src/lib/assets/img/header-image.jpg']);
const removable = new Set(['meta|property|og:image','meta|name|twitter:image','meta|name|twitter:creator']);
const fixed = new Set(expected.map(x=>x.slice(0,3).join('|')));
const keyOf = ({tag,key,name})=>[tag,key,name].join('|');
const isRemoved = spec=>removable.has(keyOf(spec))&&platformDefaults.has(spec.value);

const arbitrarySpec = fc.record({
  field: fc.constantFrom(...configurable),
  value: fc.oneof(fc.string({maxLength:80}),fc.constantFrom('', '@Gradio', ...platformDefaults,
    'é e\u0301 中文 한국어 Türkçe', 'https://example.invalid/public-metadata')),
}).map(({field,value})=>({...field,value}));

function makeDOM(specs) {
  let items=[];
  class Element {
    constructor(tag, attrs={}) {this.tag=tag;this.attrs={...attrs};this.isConnected=false;}
    setAttribute(k,v){this.attrs[k]=String(v);}
    getAttribute(k){return Object.hasOwn(this.attrs,k)?this.attrs[k]:null;}
    remove(){items=items.filter(x=>x!==this);this.isConnected=false;}
  }
  const head={
    append(el){assert.equal(el.isConnected,false);el.isConnected=true;items.push(el);},
    querySelectorAll(selector){
      return items.filter(el=>selector.split(',').some(s=>{
        const m=s.match(/^([a-z]+)\[([a-z]+)="([^"]+)"\]$/);
        assert.ok(m,'Synthetic DOM only supports the explicit selectors exercised by public_metadata.js');
        return el.tag===m[1]&&el.attrs[m[2]]===m[3];
      }));
    },
  };
  specs.forEach((s,index)=>head.append(new Element(s.tag,{[s.key]:s.name,[s.valueKey]:s.value,'data-fixture-index':String(index)})));
  return {document:{head,createElement:tag=>new Element(tag)},snapshot:()=>items.map(el=>({tag:el.tag,attrs:{...el.attrs}}))};
}
function assertMetadata(specs, executable=script) {
  const fixture=makeDOM(specs);
  const before=fixture.snapshot();
  const context={document:fixture.document};
  executable.runInNewContext(context,{timeout:250});
  const after=fixture.snapshot();
  // Assert canonical and every fixed metadata record are unique, exact and
  // independent of supplied metadata values, including replacement order.
  for(const [tag,key,name,valueKey,value] of expected){
    const matches=after.filter(x=>x.tag===tag&&x.attrs[key]===name);
    assert.equal(matches.length,1,`${tag} ${key} ${name}`);
    assert.equal(matches[0].attrs[valueKey],value);
  }
  // Check all non-targeted metadata keeps its original values, attributes,
  // identities and relative order; remove only the recognised defaults.
  const untouched=before.filter((_,i)=>!fixed.has(keyOf(specs[i]))&&!isRemoved(specs[i]));
  const keptIds=new Set(untouched.map(x=>x.attrs['data-fixture-index']));
  const actualUntouched=after.filter(x=>keptIds.has(x.attrs['data-fixture-index']));
  assert.deepEqual(actualUntouched,untouched);
  for(let i=0;i<specs.length;i++)if(isRemoved(specs[i]))assert.ok(!after.some(x=>x.attrs['data-fixture-index']===String(i)));
  assert.equal(after.length,expected.length+untouched.length);
  // Repeating hydration must preserve the entire structure byte-for-byte in
  // this fixture (including custom attributes and unrelated records).
  executable.runInNewContext(context,{timeout:250});
  assert.deepEqual(fixture.snapshot(),after);
}

const seed=27012027;
const numRuns=1000;
await fc.assert(fc.property(fc.array(arbitrarySpec,{minLength:0,maxLength:48}),specs=>assertMetadata(specs)),{seed,numRuns});
// A deliberate isolated mutation demonstrates that the oracle catches a
// missing de-duplication step; no production source is changed.
const duplicateSpec=configurable.find(x=>x.name==='canonical');
const mutated=source.replace('for(const x of found){managed.add(x);x.remove();}','for(const x of found)managed.add(x);');
assert.notEqual(mutated,source);
assert.throws(()=>assertMetadata([{...duplicateSpec,value:'first'},{...duplicateSpec,value:'second'}],new vm.Script(mutated)));
console.log(`fast-check: ${numRuns} generated metadata scenarios passed (seed ${seed}); de-duplication mutation rejected`);
