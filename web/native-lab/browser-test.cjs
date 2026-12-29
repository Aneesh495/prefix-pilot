const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const http=require('node:http');
const path=require('node:path');
const {chromium}=require('playwright');
async function main(){
  let base=process.argv[2], server;
  const revision=process.argv[3];
  if(!base.startsWith('https://')){
    const root=path.resolve(base);
    const types={'.html':'text/html','.js':'text/javascript','.css':'text/css','.json':'application/json','.wasm':'application/wasm'};
    server=http.createServer(async(req,res)=>{
      const url=new URL(req.url,'http://localhost'),name=url.pathname==='/'?'index.html':url.pathname.slice(1);
      const file=path.resolve(root,name);
      if(!file.startsWith(root+path.sep)||!types[path.extname(file)]){res.writeHead(404).end();return;}
      try{const bytes=await fs.readFile(file);res.writeHead(200,{'content-type':types[path.extname(file)]});res.end(bytes);}catch{res.writeHead(404).end();}
    });
    await new Promise(r=>server.listen(0,'127.0.0.1',r));base='http://127.0.0.1:'+server.address().port+'/';
  }
  const browser=await chromium.launch({headless:true});
  try{
    const page=await browser.newPage({viewport:{width:1280,height:720},acceptDownloads:true});
    const errors=[],requests=[];
    page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>requests.push(r.url()));
    await page.goto(base);
    await page.waitForFunction(v=>document.body.dataset.revision===v,revision,{timeout:45000});
    const get=id=>page.locator('#'+id);
    await page.waitForFunction(()=>!document.getElementById('fixture').disabled,undefined,{timeout:45000});
    assert.match(await get('status').innerText(),/Ready/);
    const initial=await get('count').innerText();
    assert.ok(Number(initial)>5);
    assert.ok(await get('candidates').locator('[data-completion=function]').count());
    await get('candidates').locator('[data-completion=function]').click();
    assert.match(await get('status').innerText(),/Accepted function/);
    await get('undo').click();assert.equal(await get('count').innerText(),initial);
    await get('redo').click();assert.ok(Number(await get('count').innerText())>Number(initial));
    await page.getByText('Load your own local document',{exact:false}).click();
    await get('customText').fill('e\u0301👩‍🔬🇺🇸');
    await get('load').click();
    assert.equal(await get('count').innerText(),'3');
    assert.match(await get('counts').innerText(),/22 UTF-8 bytes · 11 UTF-16 units/);
    await get('snapValue').fill('3');await get('snap').click();
    assert.equal(await get('grapheme').innerText(),'1');
    assert.equal(await get('byte').innerText(),'3');
    await get('delete').click();assert.equal(await get('count').innerText(),'2');
    await get('undo').click();assert.equal(await get('count').innerText(),'3');
    await get('anchor').fill('1');await get('focus').fill('3');await get('select').click();
    assert.equal(await page.locator('.cluster.selected').count(),2);
    await get('insertText').fill('Z');await get('insert').click();assert.equal(await get('count').innerText(),'2');
    const event=page.waitForEvent('download');await get('export').click();const artifact=await event;
    const data=JSON.parse(await fs.readFile(await artifact.path(),'utf8'));
    assert.equal(data.text,'e\u0301Z');assert.equal(data.revision,revision);assert.equal(data.sha256.length,64);
    await get('fixture').click();assert.equal(await get('count').innerText(),initial);
    await page.setViewportSize({width:390,height:844});
    await page.waitForFunction(()=>document.documentElement.scrollWidth<=innerWidth);
    assert.deepEqual(errors,[]);
    assert.ok(requests.some(url=>url.endsWith('.wasm')));
    assert.ok(requests.every(url=>url.startsWith(base)||url.startsWith('blob:')));
    console.log('Actual native WASM: completion/undo/redo, Unicode offset snap, edit/selection, native export, reset and mobile; no external requests.');
  }finally{await browser.close();if(server)await new Promise(r=>server.close(r));}
}
main().catch(e=>{console.error(e);process.exit(1);});
