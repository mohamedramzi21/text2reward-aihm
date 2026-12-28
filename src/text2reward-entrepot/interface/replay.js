const el = id => document.getElementById(id);
const data = JSON.parse(el('dataset').textContent);
const glyphs = {
  route:'↳', chart:'▥', book:'▤', download:'↓', map:'▧', down:'⌄', arrows:'⇆',
  shuffle:'⤨', flag:'⚑', reset:'↺', previous:'⏮', next:'⏭', compare:'⇄'
};
document.querySelectorAll('[data-icon]').forEach(icon => {
  icon.textContent = glyphs[icon.dataset.icon];
  icon.setAttribute('aria-hidden', 'true');
});
const number = n => n.toLocaleString('fr-FR', {maximumFractionDigits: 1});
const dock = i => ['Ouest → Est', 'Est → Ouest', 'Ouest → Est · ext.', 'Est → Ouest · ext.'][i];
const keys = Object.keys(data.missions);
const lookup = new Map(data.rows.map(row => [[row.plan, row.dock, row.seed, row.mission].join(), row]));
function options(id, values) {
  values.forEach(([key, title]) => el(id).add(new Option(title, key)));
}
options('plan', data.plans.map((_, i) => [i, 'Plan '+String(i+1).padStart(2,'0')]));
options('dock', data.docks.map((_, i) => [i, dock(i)]));
options('seed', data.settings.seeds.map(seed => [seed, 'Graine '+seed]));
let frame = 0, animation = 0, lastTime, maxSteps, background, views, comparing = false;

function card(run) {
  const section = document.createElement('article');
  section.className = 'card ' + run.mission;
  section.innerHTML = '<div class="identity"><span class="symbol" aria-hidden="true"></span><h2></h2><span class="status"></span></div>'
    + '<p></p><div class="map"><canvas role="img"></canvas></div>'
    + '<div class="stats" aria-label="Bilan du trajet complet"></div>';
  const before = run.mission === 'premier_essai';
  section.querySelector('.symbol').textContent = ({express:'ϟ', fragile:'◇', premier_essai:'↺'})[run.mission];
  section.querySelector('h2').textContent = before ? 'Avant correction' : comparing ? 'Après correction' : data.missions[run.mission].titre;
  section.querySelector('p').textContent = data.missions[run.mission].consigne;
  for (const [label, value] of [['Pas au total',run.steps],['Pas sur sol irrégulier',run.rough],['Collisions',run.collisions]]) {
    const stat = document.createElement('div');
    stat.innerHTML = '<b>'+value+'</b><small>'+label+'</small>';
    section.querySelector('.stats').append(stat);
  }
  el('robots').append(section);
  const canvas = section.querySelector('canvas');
  canvas.width=W*2; canvas.height=H*2;
  canvas.setAttribute('aria-label', data.missions[run.mission].titre+' · '+run.steps+' pas, '+run.rough+' sur sol irrégulier, '+(run.delivered?'livré':'délai dépassé'));
  const ctx=canvas.getContext('2d');
  ctx.scale(2,2);
  return {ctx, run, points:run.path.map(xy), goal:xy([data.lane, data.docks[run.dock][1]]),
          color:getComputedStyle(section).getPropertyValue('--accent').trim(), status:section.querySelector('.status')};
}
function verdict(left,right) {
  if (!left.delivered && !right.delivered) return 'Les deux robots dépassent la limite de '+data.limit+' pas.';
  if (!left.delivered || !right.delivered) return 'Seul le robot '+(left.delivered ? 'de gauche' : 'de droite')+' atteint le quai.';
  if (right.steps > left.steps && right.rough < left.rough)
    return 'Le robot de droite fait '+(right.steps-left.steps)+' pas de plus et réduit son exposition au sol irrégulier de '+left.rough+' à '+right.rough+' pas.';
  return 'Les deux robots atteignent le quai. Ils passent respectivement '+left.rough+' et '+right.rough+' pas sur le sol irrégulier.';
}
function selectRun() {
  stop();
  el('robots').replaceChildren();
  const id = [el('plan').value,el('dock').value,el('seed').value];
  const left = lookup.get([...id,comparing?'premier_essai':'express'].join());
  const right = lookup.get([...id,'fragile'].join());
  background=terrain(data.plans[left.plan]);
  views=[card(left),card(right)];
  maxSteps=Math.max(left.steps,right.steps);
  el('progress').max=maxSteps;
  el('conclusion').textContent=verdict(left,right);
  el('variation').textContent=comparing?'Revenir aux deux consignes':'Comparer avant et après correction';
  el('variation').setAttribute('aria-pressed',String(comparing));
  render(0);
}
function render(value) {
  frame=Math.max(0,Math.min(value,maxSteps));
  const k=Math.floor(frame);
  el('progress').value=k;
  el('progress').style.setProperty('--pct',(frame*100/maxSteps)+'%');
  el('counter').textContent='Pas '+k+' / '+maxSteps;
  el('prev').disabled = frame<=0;
  el('next').disabled = frame>=maxSteps;
  const label=animation?'Ⅱ Pause':frame===maxSteps?'↺ Rejouer':frame>0?'▶ Reprendre':'▶ Lancer';
  if(el('play').textContent!==label) el('play').textContent=label;
  for(const view of views) {
    const {status,run}=view;
    const pos=run.path[Math.min(k,run.steps)];
    const rough=data.plans[run.plan].rough.some(([r,c])=>r===pos[0]&&c===pos[1]);
    const [state,style]=frame>=run.steps?(run.delivered?['Livré','success']:['Délai dépassé','missed']):
      frame===0?['Au départ','']:rough?['Sol irrégulier','missed']:animation?['En route','running']:['En pause',''];
    if(status.textContent!==state) {
      status.textContent=state;
      status.className='status '+style;
    }
    drawMap(view,frame);
  }
}
function stop() {cancelAnimationFrame(animation); animation=0;}
function seek(step) {stop();render(step);}
function tick(time) {
  const next=frame+Math.max(0,Math.min(100,time-lastTime))*Number(el('speed').value)/360;
  lastTime=time;
  if(next>=maxSteps) stop();
  else animation=requestAnimationFrame(tick);
  render(next);
}
el('play').onclick=()=>{
  if(animation) return seek(frame);
  if(frame>=maxSteps) frame=0;
  lastTime=performance.now();
  animation=requestAnimationFrame(tick);
  render(frame);
};
el('prev').onclick=()=>seek(Math.ceil(frame)-1);
el('next').onclick=()=>seek(Math.floor(frame)+1);
el('reset').onclick=()=>seek(0);
el('variation').onclick=()=>{comparing=!comparing;selectRun();};
el('progress').oninput=()=>seek(Number(el('progress').value));
document.querySelectorAll('.selects select').forEach(select=>{select.onchange=selectRun;});
document.addEventListener('visibilitychange',()=>{if(document.hidden&&animation) seek(frame);});

const summaryRows=keys.map(key=>{
  const rows=data.rows.filter(r=>r.mission===key);
  const success=rows.filter(r=>r.delivered);
  const safe=success.filter(r=>r.rough===0);
  const avg=success.length ? number(success.reduce((sum,r)=>sum+r.steps,0)/success.length) : '—';
  return '<tr class="'+key+'"><td class="mission">'+data.missions[key].titre+'</td><td>'
    +'<span class="bar"><i style="width:'+100*success.length/rows.length+'%"></i></span>'+success.length+' / '+rows.length
    +'</td><td>'+safe.length+' / '+rows.length+'</td><td>'+avg+'</td></tr>';
});
el('summary').innerHTML='<div class="panel"><h2>Bilan des livraisons</h2><p>'
  + data.settings.seeds.length + ' graines · ' + data.plans.length + ' plans de test inédits · '
  + data.docks.length + ' couples de quais par plan · ' + number(data.settings.steps) + ' pas par entraînement</p>'
  +'<div class="scroll"><table><thead><tr><th>Consigne</th><th>Livraisons réussies</th><th>Livraisons sans secousse</th><th>Pas moyens en cas de réussite</th></tr></thead><tbody>'
  +summaryRows.join('')+'</tbody></table></div></div>';

let page=0;
const pageSize=12;
function table() {
  const filter=el('filter').value;
  const rows=data.rows.filter(r=>filter==='all'||(filter==='failed'?!r.delivered:r.mission!=='express'&&r.rough>0));
  const pages=Math.max(1,Math.ceil(rows.length/pageSize));
  page=Math.min(page,pages-1);
  el('results').replaceChildren();
  for(const row of rows.slice(page*pageSize,(page+1)*pageSize)) {
    const tr=document.createElement('tr');
    const values=[row.plan+1,dock(row.dock),row.seed,data.missions[row.mission].titre,
      row.delivered?'Livrée':'Délai dépassé',row.steps,row.rough,row.collisions];
    for(const value of values) tr.insertCell().textContent=value;
    tr.cells[4].className=row.delivered?'good':'bad';
    const button=document.createElement('button');
    button.className='replay';
    button.textContent='Voir le trajet ↗';
    button.onclick=()=>{
      el('plan').value=row.plan;el('dock').value=row.dock;el('seed').value=row.seed;
      comparing=row.mission==='premier_essai';
      selectRun();
      location.hash='simulation';
    };
    tr.insertCell().append(button);
    el('results').append(tr);
  }
  el('pageNum').textContent=rows.length?'Page '+(page+1)+' / '+pages:'Aucun trajet';
  el('backPage').disabled=page===0;
  el('forwardPage').disabled=page===pages-1;
}
el('filter').onchange=()=>{page=0; table();};
el('backPage').onclick=()=>{page--; table();};
el('forwardPage').onclick=()=>{page++; table();};
el('download').onclick=()=>{
  const keys=['mission','seed','plan','dock','delivered','steps','rough','collisions','min_steps','min_safe'];
  const rows=data.rows.map(r=>keys.map(k=>r[k]).join(','));
  const url=URL.createObjectURL(new Blob([keys.join(',')+'\n'+rows.join('\n')+'\n'],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');
  a.href=url; a.download='mesures-entrepot.csv'; a.click();
  setTimeout(()=>URL.revokeObjectURL(url),2000);
};
el('explanation').innerHTML='<article class="panel"><h2>Un environnement commun</h2>'
  +'<p>Les agents ont accès aux mêmes cases. Une secousse correspond à un pas sur le sol irrégulier, y compris si un choc laisse le robot sur place. Un épisode se termine à la livraison ou au bout de '+data.limit+' pas.</p>'
  +'<p>PPO apprend sur '+data.train_plans+' plans. Chaque politique est ensuite testée sur les mêmes '+data.plans.length+' plans réservés. La démo rejoue les actions prises par la politique en mode déterministe.</p></article>'
  +'<article class="panel"><h2>Ce que change la récompense</h2>'
  +'<p>La livraison express valorise le progrès vers le quai, mesuré en nombre de pas. La première version fragile ajoute une pénalité sur le sol irrégulier. Elle peut faire hésiter le robot au bord de la bande.</p>'
  +'<p>La correction mesure le progrès avec un coût de trajet qui tient compte du sol irrégulier. Le détour peut ainsi rapporter des points dès qu’il rapproche le robot d’un chemin plus sûr.</p>'
  +'<p>Les récompenses de cette démo sont intégrées au code. L’apprentissage et le rejeu sont hors ligne. Cette expérience mesure l’effet de ces fonctions de récompense.</p></article>';
for(const key of keys) {
  const details=document.createElement('details');
  details.className='panel '+key;
  const title=document.createElement('summary');
  title.textContent='Fonction Python · '+data.missions[key].titre;
  const code=document.createElement('pre');
  code.textContent=data.missions[key].code;
  details.append(title,code);
  el('explanation').append(details);
}
function navigation() {
  const requested=location.hash.slice(1);
  const active=['simulation','resultats','methode'].includes(requested)?requested:'simulation';
  if(animation) seek(frame);
  for(const id of ['simulation','resultats','methode']) {
    el(id).hidden=id!==active;
    const link=document.querySelector('nav a[href="#'+id+'"]');
    if(id===active) link.setAttribute('aria-current','page');
    else link.removeAttribute('aria-current');
  }
}
window.addEventListener('hashchange',navigation);
selectRun();
table();
navigation();
