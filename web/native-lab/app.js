import init, {Editor} from './pkg/prefix_pilot_browser.js';
const el=id=>document.getElementById(id);
const node=(tag,value,className)=>{const n=document.createElement(tag);n.textContent=String(value??'');if(className)n.className=className;return n;};
let editor, state, revision;
const controls=['fixture','insert','delete','undo','redo','jump','snap','select','load','export'];
function status(message, error=false){el('status').textContent=message;el('status').classList.toggle('error',error);}
function action(call, label){try{draw(JSON.parse(call()));status(label);}catch(e){status(String(e),true);}}
const number=(id,max)=>{const v=el(id).valueAsNumber;if(!Number.isSafeInteger(v)||v<0||v>max)throw new Error('Enter an integer from 0 to '+max);return v;};
function draw(s){
  state=s;
  el('count').textContent=s.graphemes;
  el('counts').textContent=s.bytes+' UTF-8 bytes · '+s.utf16+' UTF-16 units · '+s.scalars+' scalars';
  for(const key of ['byte','utf16','scalar','grapheme'])el(key).textContent=s.cursor[key];
  el('normalized').textContent=s.normalized.normalized;
  el('projection').textContent='Projected cursor: grapheme '+s.normalized.projected_grapheme+' · '+s.normalized.source_graphemes+' → '+s.normalized.target_graphemes+' clusters';
  el('digest').textContent='Document v'+s.version+' · SHA-256 '+s.sha256;
  el('jumpValue').value=s.cursor.grapheme;el('jumpValue').max=s.graphemes;el('snapValue').value=s.cursor.utf16;el('snapValue').max=s.utf16;
  for(const key of ['anchor','focus'])el(key).max=s.graphemes;
  el('context').textContent='Left: '+(s.context.left_prefix||'∅')+'  |  right: '+(s.context.right_suffix||'∅')+' · '+s.lexiconSize+' fixture entries';
  const doc=el('document'), rows=el('rows'), candidates=el('candidates');
  doc.replaceChildren();rows.replaceChildren();candidates.replaceChildren();
  const first=node('button','│','cluster start'+(s.cursor.grapheme===0?' cursor':''));
  first.type='button';first.setAttribute('aria-label','Jump to beginning');first.addEventListener('click',()=>action(()=>editor.jump(0),'Cursor moved to start'));doc.append(first);
  for(const c of s.clusters.slice(0,500)){
    const active=s.cursor.grapheme===c.end.grapheme;
    const selected=s.selection&&c.start.grapheme>=s.selection[0]&&c.end.grapheme<=s.selection[1];
    const b=node('button',c.text===' '?'␣':c.text,'cluster'+(active?' cursor':'')+(selected?' selected':''));
    b.type='button';b.setAttribute('aria-label','Move to grapheme '+c.end.grapheme+' after '+c.text);b.dataset.boundary=c.end.grapheme;
    b.addEventListener('click',()=>action(()=>editor.jump(c.end.grapheme),'Native cursor moved'));
    doc.append(b);
    const row=node('tr','');
    const range=k=>c.start[k]+' – '+c.end[k];
    for(const v of [c.text===' '?'␣':c.text,range('byte'),range('utf16'),range('scalar'),range('grapheme')])row.append(node('td',v));
    rows.append(row);
  }
  if(s.clusters.length>500){doc.append(node('span','… first 500 displayed; full native data in export'));const r=node('tr','');const c=node('td','Only first 500 rows displayed');c.colSpan=5;r.append(c);rows.append(r);}
  for(const match of s.candidates){
    const b=node('button',match.surface);b.type='button';b.dataset.completion=match.surface;b.append(node('span','score '+match.score.toFixed(3)));b.addEventListener('click',()=>action(()=>editor.accept(match.surface),'Accepted '+match.surface));candidates.append(b);
  }
  if(!s.candidates.length)candidates.append(node('p','No current native prefix matches.','muted'));
}
async function start(){
  try{
    const response=await fetch('./source.json');if(!response.ok)throw new Error('Source metadata unavailable');revision=(await response.json()).revision;
    await init();editor=new Editor();document.body.dataset.revision=revision;
    el('revision').textContent='Source '+revision.slice(0,12);
    draw(JSON.parse(editor.snapshot()));
    for(const id of controls)el(id).disabled=false;
    el('fixture').onclick=()=>action(()=>editor.fixture(),'Fixture restored');
    el('insert').onclick=()=>action(()=>editor.insert(el('insertText').value),'Text inserted in native buffer');
    el('delete').onclick=()=>action(()=>editor.backspace(),'Native backspace applied');
    el('undo').onclick=()=>action(()=>editor.undo(),'Native undo');
    el('redo').onclick=()=>action(()=>editor.redo(),'Native redo');
    el('jump').onclick=()=>action(()=>editor.jump(number('jumpValue',state.graphemes)),'Grapheme cursor moved');
    el('snap').onclick=()=>action(()=>editor.snap_utf16(number('snapValue',state.utf16)),'UTF-16 offset snapped to valid grapheme');
    el('select').onclick=()=>action(()=>editor.select(number('anchor',state.graphemes),number('focus',state.graphemes)),'Native range selected');
    el('load').onclick=()=>action(()=>editor.reset(el('customText').value),'Local document loaded; edit history reset');
    el('export').onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify({revision,...state},null,2)+'\n'],{type:'application/json'}));const a=node('a','');a.href=u;a.download='prefix-pilot-native.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),1000);};
    status('Ready. Your text stays on this device.');
  }catch(e){status('Native initialization failed: '+String(e), true);}
}
start();
