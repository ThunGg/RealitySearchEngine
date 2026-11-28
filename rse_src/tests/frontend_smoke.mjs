// Tests controller behavior offline using DOM and Leaflet test doubles.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
class Element {
  constructor(id='') {this.id=id;this.value='';this.hidden=false;this.disabled=false;this.children=[];this.style={};this.dataset={};this.listeners={};this.textContent='';this.formData={};this.options=[];
    const values=new Set();this.classList={add:x=>values.add(x),remove:x=>values.delete(x),contains:x=>values.has(x),toggle:(x,b)=>{if(b)values.add(x);else values.delete(x);}};}
  addEventListener(name,cb){(this.listeners[name]??=[]).push(cb);}
  async fire(name){for(const cb of this.listeners[name]||[])await cb({currentTarget:this,target:this,preventDefault(){},stopPropagation(){}});}
  append(...nodes){this.children.push(...nodes);this.options=this.children;}
  replaceChildren(...nodes){this.children=nodes;this.options=this.children;}
  setAttribute(){} scrollIntoView(){} focus(){} reset(){this.resets=(this.resets||0)+1;}
  getBoundingClientRect(){return {left:10,top:10,width:390,height:500};}
}
const ids=[...fs.readFileSync(path.join(root,'web/client.html'),'utf8').matchAll(/id="([^"]+)"/g)].map(x=>x[1]);
const elements=new Map(ids.map(id=>[id,new Element(id)]));
globalThis.document={getElementById:id=>{assert.ok(elements.has(id),`unknown element ${id}`);return elements.get(id);},createElement:tag=>new Element(tag),createTextNode:t=>t,querySelectorAll:()=>[]};
globalThis.window={addEventListener(){}};
globalThis.innerWidth=1200;globalThis.innerHeight=900;
globalThis.requestAnimationFrame=cb=>cb();
globalThis.Option=class extends Element {constructor(label,value){super();this.textContent=label;this.value=value;}};
globalThis.FormData=class {constructor(form){this.entries=Object.entries(form.formData);} [Symbol.iterator](){return this.entries[Symbol.iterator]();}};
Object.defineProperty(globalThis,'navigator',{value:{clipboard:{writeText:async()=>{}}},configurable:true});
function layer(){return {addTo(){return this;},fitBounds(){},setView(){},flyTo(){},getZoom(){return 12;},removeLayer(){},getLatLng(){return [1.3,103.8];},setStyle(){return this;},bringToFront(){},bindTooltip(){},on(){}};}
globalThis.L={latLngBounds:x=>x,map:layer,control:{zoom:layer},tileLayer:layer,circleMarker:layer};
const requests=[];
globalThis.fetch=async (url,options={})=>{
 requests.push([url,options]);
 let data={};
 if(url==='/api/search')data={sources:[{source_id:'lta:1',source_type:'lta',mean_score:.8,sample_count:1,location:{location_name:'Park',latitude:1.3,longitude:103.8,postal_code:'123456'},images:[]}]};
 if(url==='/api/admin/me'||url==='/api/admin/login')data={username:'owner',role:1,csrf_token:'test-csrf'};
 if(url==='/api/admin/sources')data={sources:[]};
 if(url==='/api/admin/users')data={users:[]};
 return {ok:true,status:200,json:async()=>data};
};
const importSource=async name=>import('data:text/javascript;base64,'+fs.readFileSync(path.join(root,'web/static',name)).toString('base64'));
const {SearchController}=await importSource('search.js');
const {AdminController}=await importSource('admin.js');
const search=new SearchController();
search.queryInput.value='quiet park';await search.form.fire('submit');
assert.equal(search.cards.size,1);assert.equal(search.markers.size,1);assert.equal(search.searchButton.disabled,false);
await search.cards.get('lta:1').fire('click');assert.equal(search.selected,'lta:1');
search.queryInput.value='';await search.queryInput.fire('input');assert.equal(search.cards.size,0);assert.equal(search.selected,null);
search.render({sources:[{source_id:'lta:2',mean_score:.5,location:{},images:[]}],
  interpretation:{approximate:true,skipped_parts:[{text:'unsupported'}]},warnings:['One image skipped.']});
assert.ok(search.summary.textContent.includes('Approximate matches'));
assert.ok(search.summary.textContent.includes('Some query conditions'));
assert.ok(search.summary.textContent.includes('One image skipped.'));
search.render({sources:[],warnings:['No images could be scored.']});
assert.equal(search.status.textContent,'No images could be scored.');
search.render({sources:[]});
assert.ok(search.status.textContent.includes('No images available'));
const admin=new AdminController();
await elements.get('admin-open').fire('click');assert.equal(admin.csrfToken,'test-csrf');
elements.get('admin-login-form').formData={username:'owner',password:'test-only-password'};
await elements.get('admin-login-form').fire('submit');assert.equal(elements.get('admin-login-form').resets,1);
await elements.get('admin-close').fire('click');assert.equal(admin.csrfToken,null);assert.equal(admin.adminModal.hidden,true);
assert.ok(requests.find(([url,options])=>url==='/api/admin/logout'&&options.headers['X-CSRF-Token']==='test-csrf'));
console.log('PASS: search, marker selection, clear, admin open/login/logout and CSRF controller flows (DOM doubles).');

// Regression: expiry during Close must close on the very first click.
const successfulFetch = globalThis.fetch;
for (const role of [1, 2]) {
  for (const jsonBody of [true, false]) {
    admin.adminModal.hidden = false;
    admin.setAdminUser({username:'admin', role, csrf_token:'expired-csrf'});
    admin.adminSources = [{source_id:'private-source'}];
    admin.showNewPassword('helper', 'sensitive-password');
    globalThis.fetch = async () => ({ok:false, status:401, json:async()=>{
      if (!jsonBody) throw new SyntaxError('Not JSON');
      return {error:'Admin login required'};
    }});
    await elements.get('admin-close').fire('click');
    assert.equal(admin.adminModal.hidden, true);
    assert.equal(admin.csrfToken, null);
    assert.equal(elements.get('admin-close').disabled, false);
    assert.equal(admin.workspace.hidden, true);
    assert.deepEqual(admin.adminSources, []);
    assert.equal(elements.get('one-time-password-value').textContent, '');
  }
  // Expiry discovered by another action returns to login; Close needs no logout.
  admin.adminModal.hidden = false;
  admin.setAdminUser({username:'admin', role, csrf_token:'expired-csrf'});
  await elements.get('check-capture').fire('click');
  assert.equal(admin.csrfToken, null);
  assert.equal(admin.loginView.hidden, false);
  globalThis.fetch = async () => {throw new Error('Unexpected logout request');};
  await elements.get('admin-close').fire('click');
  assert.equal(admin.adminModal.hidden, true);
}
// Do not silently treat other logout failures as successful server logout.
for (const status of [403, 500]) {
  admin.adminModal.hidden = false;
  admin.setAdminUser({username:'owner', role:1, csrf_token:'valid-csrf'});
  globalThis.fetch = async () => ({ok:false, status, json:async()=>({error:'Logout failed'})});
  await elements.get('admin-close').fire('click');
  assert.equal(admin.adminModal.hidden, false);
  assert.equal(admin.csrfToken, 'valid-csrf');
  assert.equal(elements.get('admin-close').disabled, false);
}
globalThis.fetch = successfulFetch;
await elements.get('admin-close').fire('click');
await elements.get('admin-open').fire('click');
assert.equal(admin.csrfToken, 'test-csrf');
assert.equal(admin.workspace.hidden, false);
console.log('PASS: expired sessions close immediately, reset UI for both roles, preserve other errors, and allow login again.');
