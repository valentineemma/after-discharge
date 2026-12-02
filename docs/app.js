"use strict";
const d = window.study;
const byId = id => document.getElementById(id);
const names = Object.keys(d.results);
const number = n => n.toLocaleString("en-US");
const rate = n => (100*n).toFixed(1)+"%";
const auc = n => n.toFixed(3);
const colors = ["#66efd1","#ffce79","#c4b6ff"];
const cutoff = name => d.thresholds[name].toFixed(5);
const set = (id, value) => { byId(id).textContent = value; };
set("raw",number(d.raw));
set("cohort",number(d.cohort));
set("prevalence",rate(d.prevalence));
set("split", "Patient-grouped split: "+number(d.train)+" training, "+number(d.validation)+" validation and "+number(d.test)+" test encounters. Models were ranked by validation AUROC. Each validation cutoff maximized sensitivity + specificity − 1.");
const chosen=d.results[d.best];
set("winner", d.best+" led on validation");
set("answer", "The discharge features showed modest predictive signal. The selected model achieved test AUROC "+auc(chosen.AUROC)+", sensitivity "+rate(chosen.Sensitivity)+" and specificity "+rate(chosen.Specificity)+" at cutoff "+cutoff(d.best)+". An always-negative classifier would reach "+rate(1-d.testPrevalence)+" accuracy and detect no early readmissions.");
set("trade","At that cutoff, the model missed "+number(chosen.FN)+" recorded early readmissions and generated "+number(chosen.FP)+" false alerts in the test set.");
byId("comparison").innerHTML=names.map(n=>{
  const m=d.results[n];
  return "<tr><th scope='row'>"+n+"</th><td>"+auc(d.validationAuc[n])+"</td><td>"+auc(m.AUROC)+"</td><td>"+rate(m.Accuracy)+"</td><td>"+rate(m.Sensitivity)+"</td><td>"+rate(m.Specificity)+"</td></tr>";
}).join("");
const model=byId("model"), cut=byId("cut");
names.forEach(n=>model.add(new Option(n,n)));
model.value=d.best;
let useValidation=true;
function renderLab(){
  const name=model.value;
  const key=useValidation ? cutoff(name) : (Number(cut.value)/100).toFixed(5);
  const m=d.results[name];
  const [tn,fp,fn,tp]=useValidation ? [m.TN,m.FP,m.FN,m.TP] : d.sweeps[name][key];
  set("cutLabel",key);
  set("active",useValidation ? "Validation-selected operating point" : "Exploratory operating point");
  Object.entries({tn,fp,fn,tp}).forEach(([id,v])=>set(id,number(v)));
  byId("metrics").innerHTML=[["Accuracy",(tn+tp)/(tn+fp+fn+tp)],["Sensitivity",tp/(tp+fn)],["Specificity",tn/(tn+fp)]].map(([label,value])=>"<div><b>"+rate(value)+"</b>"+label+"</div>").join("");
  drawRoc(fp/(fp+tn),tp/(tp+fn));
}
function validation(){
  useValidation=true;
  cut.value=Math.round(d.thresholds[model.value]*100);
  renderLab();
}
const ctx=byId("roc").getContext("2d");
function drawRoc(fpr,tpr){
  ctx.clearRect(0,0,630,470);
  const x=v=>70+510*v, y=v=>402-368*v;
  ctx.font="17px system-ui";
  ctx.fillStyle="#abc2c0";
  for(let i=0;i<=4;i++){
    const v=i/4;
    ctx.strokeStyle="#2b454a";ctx.lineWidth=1;
    ctx.beginPath();ctx.moveTo(x(0),y(v));ctx.lineTo(x(1),y(v));ctx.stroke();
    ctx.beginPath();ctx.moveTo(x(v),y(0));ctx.lineTo(x(v),y(1));ctx.stroke();
    ctx.fillText(v.toFixed(2),x(v)-16,428);ctx.fillText(v.toFixed(2),27,y(v)+5);
  }
  ctx.fillText("False positive rate",245,456);
  ctx.fillText("Sensitivity",70,23);
  ctx.setLineDash([7,6]);ctx.strokeStyle="#abc2c0";ctx.beginPath();ctx.moveTo(x(0),y(0));ctx.lineTo(x(1),y(1));ctx.stroke();ctx.setLineDash([]);
  names.forEach((n,i)=>{
    ctx.strokeStyle=colors[i];ctx.lineWidth=n===model.value?4:2;
    ctx.beginPath();ctx.moveTo(x(0),y(0));
    d.curves[n].forEach(([f,t])=>ctx.lineTo(x(f),y(t)));ctx.stroke();
  });
  ctx.beginPath();ctx.arc(x(fpr),y(tpr),7,0,2*Math.PI);ctx.fillStyle="#fff";ctx.fill();
}
byId("legend").innerHTML=names.map((n,i)=>"<div style='color:"+colors[i]+"'>● "+n+" · "+auc(d.results[n].AUROC)+"</div>").join("");
model.addEventListener("change",validation);
cut.addEventListener("input",()=>{useValidation=false;renderLab();});
byId("reset").addEventListener("click",validation);
validation();
const profile=byId("profile"), profiles=Object.keys(d.profiles);
profiles.forEach(n=>profile.add(new Option(n,n)));
const labels=["Age-band midpoint","Prior inpatient visits","Prior emergency visits","Prior outpatient visits","Hospital days","Lab procedures","Medications","Diagnoses"];
function renderCase(){
  const n=profile.value,i=profiles.indexOf(n);
  byId("details").innerHTML=d.profiles[n].map((v,j)=>"<dt>"+labels[j]+"</dt><dd>"+v+"</dd>").join("");
  byId("predictions").innerHTML=names.map(name=>{
    const score=d.scores[name][i], flagged=score>=d.thresholds[name];
    return "<p><strong>"+name+"</strong><br><span class='tag'>"+score.toFixed(4)+" · "+(flagged?"Flagged":"Unflagged")+"</span> at "+cutoff(name)+"</p>";
  }).join("");
}
profile.addEventListener("change",renderCase);
renderCase();
