// Vue de dessus. Le décor est calculé une fois par plan et réutilisé à chaque image.
const TILE = 64;
const W = data.width * TILE, H = data.height * TILE;
const xy = ([row, col]) => [(col + 0.5) * TILE, (row + 0.5) * TILE];

function box(ctx, x, y, w, h, fill, r=0, border=null, weight=1) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
  ctx.fillStyle = fill;
  ctx.fill();
  if (border) {
    ctx.strokeStyle = border;
    ctx.lineWidth = weight;
    ctx.stroke();
  }
}
function dot(ctx,x,y,r,color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x,y,r,0,Math.PI*2);
  ctx.fill();
}
function stroke(ctx,points,color,width,dashes=[]) {
  ctx.beginPath();
  for (const [x,y] of points) ctx.lineTo(x,y);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dashes);
  ctx.stroke();
  ctx.setLineDash([]);
}
function gloss(ctx, y, height, from, to) {
  const gradient = ctx.createLinearGradient(0,y,0,y+height);
  gradient.addColorStop(0,from);
  gradient.addColorStop(1,to);
  return gradient;
}
function parcel(ctx,x,y,w,h,variant) {
  const colors = [
    ['#f3d09b','#dfae77','#b87d46','#fff1ce'],
    ['#eabb82','#d9a06a','#ac7544','#fce5b5'],
    ['#f6dcb1','#edc890','#bd8a58','#ffefd1'],
    ['#bbcfdf','#98afc4','#728aa1','#e6eef7']
  ][variant%4];
  box(ctx,x+1,y+3,w,h+1,'#29384330',2);
  box(ctx,x,y,w,h,colors[2],2);
  box(ctx,x,y,w,h-4,gloss(ctx,y,h,colors[0],colors[1]),2,'#48372033');
  const tape = Math.round(w*.17);
  box(ctx,x+(w-tape)/2,y,tape,h-4,colors[3],.6);
  box(ctx,x+(w-tape)/2,y+h-4,tape,3,'#ffffff55');
  if (w>19) {
    box(ctx,x+3,y+3,w*.22,Math.min(7,h*.24),'#fffdf4',.5);
    box(ctx,x+4,y+5,w*.14,1,'#8895a4');
  }
  box(ctx,x+1,y,w-2,1.3,'#ffffff65');
}
function rack(ctx, row, start, count) {
  ctx.save();
  ctx.translate(start*TILE+5,row*TILE+2);
  const w = count*TILE-10;
  ctx.shadowColor='#17253547';ctx.shadowBlur=15;ctx.shadowOffsetY=8;
  box(ctx,0,4,w,56,'#384b62',4);
  ctx.shadowColor='transparent';
  box(ctx,0,1,w,53,gloss(ctx,0,54,'#92a5ba','#52667a'),3,'#4e6378');
  box(ctx,4,5,w-8,43,'#40556b',1);
  for (let k=0;k<count;k++) {
    const x=k*TILE, seed=((row+9)*19 + 7*(k+start) + (k+start)*row)%13;
    box(ctx,x+6,7,42,38,'#718394',1);
    if (seed===0 || seed===11) {
      box(ctx,x+6,8,42,37,'#a5b4c3',2,'#758697');
      for (let j=0;j<4;j++) box(ctx,x+11+j*10,12,3,28,'#879aac',1);
      box(ctx,x+31,34,13,6,'#eff2f5',1);
    } else if (seed%3===0) {
      parcel(ctx,x+6,5,21,40,seed);
      parcel(ctx,x+28,7,21,38,seed+1);
    } else if (seed%3===1) {
      parcel(ctx,x+5,7,24,38,seed+1);
      parcel(ctx,x+30,6,19,19,seed);
      parcel(ctx,x+30,25,19,20,seed+2);
    } else {
      parcel(ctx,x+7,5,40,40,seed);
    }
    if (k<count-1) {
      box(ctx,x+53,1,6,55,'#63798f',1);
      box(ctx,x+54,2,2,47,'#9bafbf');
    }
    box(ctx,x+19,52,15,4,'#e0e7e9',.4);
    box(ctx,x+22,53,8,1,'#536576');
  }
  for(const x of [0,w-5]) {
    box(ctx,x,0,5,58,'#52677b',1);
    box(ctx,x,0,5,3,'#b7c9d6');
    box(ctx,x,50,5,8,'#eaa148');
  }
  box(ctx,5,47,w-10,3,'#9eafbf');
  box(ctx,5,50,w-10,2,'#42556b');
  ctx.restore();
}
function terrain(plan) {
  const surface=document.createElement('canvas');
  surface.width=W*2; surface.height=H*2;
  const ctx=surface.getContext('2d');
  ctx.scale(2,2);
  for(let row=0; row<data.height; row++){
    for(let col=0; col<data.width; col++){
      const left = col*TILE, top = row*TILE;
      const tint = ['#eef1f4','#f0f3f5','#eceff2','#edf1f3'][(row*7+col*13+row*col)%4];
      box(ctx,left,top,TILE,TILE,tint,0,'#d7dee4',1.25);
      box(ctx,left+1,top+1,TILE-2,1.2,'#ffffffbb');
      dot(ctx,left+4,top+4,1.12,'#bec9d3');
    }
  }
  // Voie de transit et marquage du revêtement irrégulier.
  for(const y of [data.lane*TILE+4,(data.lane+1)*TILE-4]) {
    stroke(ctx,[[0,y],[W,y]],'#c4cdd6',2,[17,11]);
  }
  for(const row of [1,7]) {
    for(const col of [2,7,12]) {
      const [x,y]=xy([row,col]);
      for (let offset=-4; offset<=4; offset+=8) {
        stroke(ctx,[[x+offset-3,y-7],[x+offset+3,y],[x+offset-3,y+7]],'#d2dbe3',3);
      }
    }
  }
  for(const [row,col] of plan.rough) {
    const x = col*TILE, y = row*TILE;
    ctx.save();
    ctx.beginPath();ctx.rect(x,y+2,TILE,TILE-4);ctx.clip();
    box(ctx,x,y,TILE,TILE,'#fff0c0');
    for(let i=-TILE;i<TILE;i+=18) {
      stroke(ctx,[[x+i,y+TILE],[x+i+TILE,y]],'#ffda7c',8);
    }
    ctx.restore();
  }
  const first = plan.rough[0];
  const last = plan.rough[plan.rough.length-1];
  ctx.strokeStyle='#cd901d';ctx.lineWidth=2;
  ctx.strokeRect(first[1]*TILE+1,first[0]*TILE+2,(last[1]-first[1]+1)*TILE-2,TILE-4);
  for(let row=0; row<data.height;row++){
    const columns=plan.racks.filter(cell=>cell[0]===row).map(cell=>cell[1]);
    for(let k=0;k<columns.length;) {
      const head=k;
      while(k+1<columns.length && columns[k+1]===columns[k]+1) k++;
      rack(ctx,row,columns[head],k-head+1);
      k++;
    }
  }
  return surface;
}
function finish(ctx,x,y) {
  ctx.save();ctx.translate(x,y);
  ctx.shadowColor='#192b4130';ctx.shadowBlur=10;ctx.shadowOffsetY=3;
  dot(ctx,0,0,24,'white');
  ctx.shadowColor='transparent';
  dot(ctx,0,0,21,'#203148');
  box(ctx,-10,-12,2.7,25,'white',1);
  for(let i=0;i<4;i++) for(let j=0;j<3;j++)
    if((i+j)%2===0) box(ctx,-7.3+4.6*i,-11.6+4.6*j,4.7,4.7,'white');
  ctx.strokeStyle='white';ctx.lineWidth=1.5;ctx.strokeRect(-7,-11,18,13);
  ctx.restore();
}
function robot(ctx,x,y,color,heading,hit,done) {
  ctx.save();ctx.translate(x,y);
  if(hit) dot(ctx,0,0,31,'#e3464060');
  ctx.shadowColor='#15294060';ctx.shadowBlur=12;ctx.shadowOffsetY=6;
  box(ctx,-24,-23,48,48,'#38465b',12);
  ctx.shadowColor='transparent';
  ctx.save();ctx.rotate(heading);
  for (const side of [-1,1]) {
    box(ctx,-14,side*23-4,28,8,'#273445',2);
    for(let i=-11;i<14;i+=5)box(ctx,i,side*23-3,1.7,6,'#576576');
  }
  box(ctx,-24,-23,48,46,color,11,'#ffffff',2.8);
  box(ctx,-20,-20,40,27,gloss(ctx,-20,27,'#ffffff4d','#ffffff00'),9);
  box(ctx,15,-11,6,22,'#1d334d',3);
  dot(ctx,18,-6,1.7,'#ebffff');dot(ctx,18,6,1.7,'#b1fdff');
  box(ctx,-20,-9,3,18,'#ffffff7a',1.5);
  ctx.restore();
  box(ctx,-13,-13,26,26,'#14223466',4);
  parcel(ctx,-12,-15,24,26,0);
  if(done) {
    dot(ctx,18,-19,12,'white');dot(ctx,18,-19,10,'#078664');
    stroke(ctx,[[13,-19],[16,-16],[23,-23]],'white',3);
  }
  ctx.restore();
}
function simplifyPath(points) {
  const result = [];
  for (const p of points) {
    const a=result.at(-2), b=result.at(-1);
    if (b && b[0]===p[0] && b[1]===p[1]) continue;
    if (a && (a[0]===b[0] && b[0]===p[0] && (b[1]-a[1])*(p[1]-b[1])>0 ||
              a[1]===b[1] && b[1]===p[1] && (b[0]-a[0])*(p[0]-b[0])>0)) result.pop();
    result.push(p);
  }
  return result;
}
function trace(ctx, points, color, preview) {
  const path = simplifyPath(points);
  if(path.length<2) return;
  ctx.lineJoin='round';ctx.lineCap='round';
  stroke(ctx,path,'#ffffffd9',preview ? 10 : 13);
  stroke(ctx,path,color,preview ? 5.5 : 8,preview ? [13,12] : []);
  for(let i=1;i<path.length;i++){
    const [sx,sy]=path[i-1], [ex,ey]=path[i];
    const length = Math.hypot(ex-sx,ey-sy);
    if(length<103) continue;
    const count=Math.max(1,Math.floor(length/210));
    ctx.save();ctx.translate(sx,sy);ctx.rotate(Math.atan2(ey-sy,ex-sx));
    for(let j=1;j<=count;j++) {
      const cx=length*j/(count+1);
      const arrow=[[cx-6,-7.5],[cx+3,0],[cx-6,7.5]];
      stroke(ctx,arrow,preview ? 'white' : color,9);
      stroke(ctx,arrow,preview ? color : 'white',4.5);
    }
    ctx.restore();
  }
}
function drawMap(view,frame) {
  const {ctx,run,points,goal,color}=view;
  const last=run.steps,t=Math.min(frame,last);
  const k=Math.floor(t), a=points[k], b=points[Math.min(k+1,last)];
  const fraction = t-k;
  const f = fraction*fraction*(3-2*fraction);
  const now=[a[0]+(b[0]-a[0])*f, a[1]+(b[1]-a[1])*f];
  ctx.drawImage(background,0,0,W,H);
  trace(ctx,points,color,true);
  trace(ctx,[...points.slice(0,k+1),now],color,false);
  const [sx,sy]=points[0];
  dot(ctx,sx,sy,11,'white');dot(ctx,sx,sy,8,color);dot(ctx,sx,sy,3.8,'white');
  finish(ctx,...goal);
  const action=run.actions[Math.min(k,last-1)];
  const hit = k<last && a[0]===b[0] && a[1]===b[1];
  robot(ctx,now[0],now[1],color,(action-1)*Math.PI/2,hit&&fraction>.2,t===last&&run.delivered);
}
