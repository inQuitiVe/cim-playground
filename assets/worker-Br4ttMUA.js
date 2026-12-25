(function(){let e=e=>new URL(`../`+e,location.href).href,t=e=>postMessage(e),n,r;async function i(e){let t=await fetch(e);if(!t.ok)throw Error(`${e} ${t.status}`);return t.text()}async function a(){t({type:`progress`,stage:`runtime`}),importScripts(e(`pyodide/pyodide.js`));let a=await loadPyodide({indexURL:e(`pyodide/`)});t({type:`progress`,stage:`files`});let o=await i(e(`data/index.json`)),{python:s,workloads:c}=JSON.parse(o),[l,u,d,f]=await Promise.all([i(e(`yaml.py`)),i(e(`data/buffer-area.json`)),Promise.all(s.map(t=>i(e(`data/${t}`)))),Promise.all(c.map(({name:t})=>i(e(`data/curves/${t}.json`))))]);a.FS.mkdirTree(`/app/evaluator`),a.FS.mkdirTree(`/app/pg_engine`),a.FS.writeFile(`/app/yaml.py`,l),s.forEach((e,t)=>a.FS.writeFile(`/app/${e.replace(/^py\//,``)}`,d[t])),a.runPython(`
import json, sys
sys.path.insert(0, "/app")
from pg_engine import api, setup
from pg_engine.store import Store
setup.install()
store = Store()
def set_index(text): store.set_index(json.loads(text))
def set_buffer_areas(text): store.set_buffer_areas(json.loads(text))
def add_curve(name, text): store.add_curve(name, json.loads(text))
def add_size(key, text): store.add_size(key, json.loads(text))
def evaluate(text): return api.evaluate(text, store)
`),a.globals.get(`set_index`)(o),a.globals.get(`set_buffer_areas`)(u);let p=a.globals.get(`add_curve`);c.forEach(({name:e},t)=>p(e,f[t])),n=a.globals.get(`add_size`),r=a.globals.get(`evaluate`),t({type:`progress`,stage:`ready`})}let o=e=>t({type:`failed`,detail:e instanceof Error?e.message:String(e)});onmessage=({data:e})=>{if(e.type===`init`)return void a().catch(o);try{e.type===`size`?n(e.key,e.payload):t({type:`result`,id:e.id,response:JSON.parse(r(JSON.stringify(e.request)))})}catch(e){o(e)}}})();