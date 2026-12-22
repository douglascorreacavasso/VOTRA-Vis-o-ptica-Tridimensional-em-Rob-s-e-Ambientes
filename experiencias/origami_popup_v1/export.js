const p=require(process.argv[2]);
let offsets=process.argv.slice(3).map(Number);
let models=['globo','castelo','dragao','alavanca','giro_disco','giro_caixa'];
let pcs=models.flatMap((key,j)=>p.MODELOS[key].p().map(m=>({...m,id:m.id+100*j,pai:m.pai==null?null:m.pai+100*j,y0:m.y0+(m.pai==null?offsets[j]:0)})));
let a=[.6,...Array.from({length:90},(_,i)=>2*(i+1))];
let frames=[...a,...a.slice(0,-1).reverse()].map(theta=>{const {polis,cena}=p.poligonos3D(pcs,theta);return {theta,polis,errors:cena.erros,collisions:p.cruzamentos(pcs,{angulos:[theta],poligonos:()=>({polis})})}});
console.log(JSON.stringify({models,mechanisms:pcs.length,frames}))
