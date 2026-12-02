"""Generate vector figures from the recorded proxy benchmark (ReportLab)."""
from pathlib import Path
import csv,json
from statistics import mean
from reportlab.graphics.shapes import Drawing,Rect,Line,Circle,String,Polygon
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics import renderSVG,renderPDF
from reportlab.lib.colors import HexColor as C
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];O=R/'assets';O.mkdir(exist_ok=True)
rows=list(csv.DictReader((R/'results/planning_steps.csv').open()));summary=json.loads((R/'results/summary.json').read_text())
BG='#101a28';TX='#eaf1fa';MU='#95a8c1';GR='#2a3b50';CY='#50dfc7'
colors=['#839aff','#f2bd72',CY,'#a68bee','#e495ae'];names=['Fixed-small','Fixed-large','Adaptive','Action only','Gain only'];methods=[s['method'] for s in summary]
def txt(d,x,y,s,n=11,c=TX,b=False):d.add(String(x,y,str(s),fontName='Helvetica-Bold' if b else 'Helvetica',fontSize=n,fillColor=C(c)))
def base(w,h,k,t,sub):
 d=Drawing(w,h);d.add(Rect(0,0,w,h,fillColor=C(BG),strokeColor=None));txt(d,30,h-29,k,9,CY,True);txt(d,30,h-60,t,23,TX,True);txt(d,30,h-82,sub,10,MU);return d

def save(d,name):renderSVG.drawToFile(d,str(O/(name+'.svg')));renderPDF.drawToFile(d,str(O/(name+'.pdf')))
def barstyle(c):
 for a in [c.valueAxis,c.categoryAxis]:a.strokeColor=C(GR);a.labels.fillColor=C(MU);a.labels.fontSize=10
 c.valueAxis.visibleGrid=True;c.valueAxis.gridStrokeColor=C(GR);c.valueAxis.gridStrokeWidth=.5;c.bars.strokeColor=None

d=base(1100,400,'01 / THE RESEARCH QUESTION','Imagination, on a budget.','Adaptive Parallel Planning with Visual World Models')
txt(d,38,220,'How much thinking does',27,TX,True);txt(d,38,183,'the next action deserve?',27,CY,True)
txt(d,38,125,'Observe a scene. Imagine possible futures.',13,MU);txt(d,38,100,'Refine only while the decision is still changing.',13,MU)
d.add(Rect(570,158,92,75,rx=10,fillColor=C('#1b3043'),strokeColor=C(CY)));d.add(Circle(616,195,20,fillColor=None,strokeColor=C(CY),strokeWidth=2));txt(d,576,140,'OBSERVATION',10,MU)
for i in range(11):
 y=85+18*i;d.add(Line(662,195,830,y,strokeColor=C('#2c5660')));d.add(Line(830,y,1010,245-i*4,strokeColor=C('#2c5660')))
d.add(Line(662,195,830,214,strokeColor=C('#f2bd72'),strokeWidth=3));d.add(Line(830,214,1010,233,strokeColor=C('#f2bd72'),strokeWidth=3));d.add(Circle(1010,233,22,fillColor=None,strokeColor=C(CY),strokeWidth=2));txt(d,994,271,'GOAL',10,CY);txt(d,660,48,'MANY POSSIBLE FUTURES. ONE NEXT ACTION.',10,MU);save(d,'overview')
d=base(1200,340,'02 / THE FRAMEWORK','Stop when the decision settles.','Shared rollout model + CEM search + a decision-level stopping rule')
boxes=[(25,'OBSERVE','Current state and goal'),(265,'SAMPLE','Candidate action sequences'),(505,'ROLLOUT','Evaluate futures in parallel'),(745,'CHECK','Action drift + cost gain'),(985,'ACT','Execute one action')]
for x,t,s in boxes:
 d.add(Rect(x,115,190,100,rx=10,fillColor=C('#1a2a3c'),strokeColor=C(GR)));txt(d,x+15,181,t,12,CY,True);txt(d,x+15,149,s,9,MU)
for i in range(4):
 x=boxes[i][0]+190;d.add(Line(x+7,165,x+40,165,strokeColor=C(CY),strokeWidth=1.5));d.add(Polygon([x+40,165,x+33,169,x+33,161],fillColor=C(CY),strokeColor=None))
for p in [(840,115,840,65),(840,65,360,65),(360,65,360,115)]:d.add(Line(*p,strokeColor=C('#f2bd72'),strokeWidth=1.5))
d.add(Polygon([360,115,355,107,365,107],fillColor=C('#f2bd72'),strokeColor=None));txt(d,420,40,'Still changing? Update the sampling distribution and repeat.',11,'#f2bd72');save(d,'framework')
d=base(760,460,'03 / COMPUTE ALLOCATION','Fewer imagined futures.','Mean candidate rollouts per planning call | measured analytic proxy')
c=VerticalBarChart();c.x=70;c.y=95;c.width=650;c.height=235;c.data=[[mean(float(r['rollouts']) for r in rows if r['method']==m and r['scenario']==s) for s in ['open','gate','clutter']] for m in methods[:3]];c.categoryAxis.categoryNames=['Open field','Narrow passage','Cluttered field'];c.valueAxis.valueMin=0;c.valueAxis.valueMax=1800;c.valueAxis.valueStep=300;c.barSpacing=4;c.groupSpacing=20;barstyle(c)
for i in range(3):c.bars[i].fillColor=C(colors[i])
d.add(c)
for i in range(3):d.add(Rect(80+225*i,40,10,10,fillColor=C(colors[i]),strokeColor=None));txt(d,98+225*i,40,names[i],11,MU)
save(d,'compute')
d=base(760,460,'04 / MEASURED CPU LATENCY','The time to decide.','Empirical cumulative distribution of per-call planning latency')
c=LinePlot();c.x=70;c.y=95;c.width=650;c.height=235
values=[sorted(float(r['latency_ms']) for r in rows if r['method']==m) for m in methods[:3]];cap=max(v[int(.99*(len(v)-1))] for v in values);c.data=[]
for v in values:
 p=[(v[int(i*(len(v)-1)/200)],(int(i*(len(v)-1)/200)+1)/len(v)) for i in range(201) if v[int(i*(len(v)-1)/200)]<=cap];p.append((cap,sum(x<=cap for x in v)/len(v)));c.data.append(p)
c.xValueAxis.valueMin=0;c.xValueAxis.valueMax=cap;c.yValueAxis.valueMin=0;c.yValueAxis.valueMax=1;c.yValueAxis.valueStep=.25
for a in [c.xValueAxis,c.yValueAxis]:a.strokeColor=C(GR);a.labels.fillColor=C(MU);a.labels.fontSize=10
c.yValueAxis.visibleGrid=True;c.yValueAxis.gridStrokeColor=C(GR)
for i in range(3):c.lines[i].strokeColor=C(colors[i]);c.lines[i].strokeWidth=2.5
d.add(c);txt(d,315,67,'Planning latency (ms)',11,MU)
for i in range(3):d.add(Rect(80+225*i,36,10,10,fillColor=C(colors[i]),strokeColor=None));txt(d,98+225*i,36,names[i],11,MU)
txt(d,30,13,'Display ends at the largest method p99. Complete tails are preserved in the raw CSV.',8,MU);save(d,'latency')
d=base(1200,400,'05 / STOPPING-RULE ABLATION','Less search is not automatically better control.','Mean iterations per planning call | all policies solved 90 / 90 proxy episodes')
c=VerticalBarChart();c.x=70;c.y=85;c.width=1070;c.height=200;c.data=[[s['mean_iterations'] for s in summary]];c.categoryAxis.categoryNames=names;c.valueAxis.valueMin=0;c.valueAxis.valueMax=9;c.valueAxis.valueStep=2;barstyle(c)
for i in range(5):c.bars[0,i].fillColor=C(colors[i])
c.barLabelFormat='%.2f';c.barLabels.fillColor=C(TX);c.barLabels.fontSize=12;c.barLabels.dy=5;d.add(c);txt(d,70,30,'Fixed-small already solves these easy tasks. Learned models and harder tasks are needed to establish adaptive benefits.',11,MU);save(d,'ablation')
traces=json.loads((R/'results/trajectories.json').read_text());selected=[next(t for t in traces if t['scenario']==s and t['method']=='adaptive') for s in ['gate','clutter']]
try:font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',17)
except OSError:font=ImageFont.load_default()
frames=[]
for frame in range(max(len(t['positions']) for t in selected)*2+6):
 im=Image.new('RGB',(1000,490),'#0b1320');dr=ImageDraw.Draw(im)
 for panel,t in enumerate(selected):
  x0=panel*500+48;y0=65;size=398;step=min(frame//2,len(t['positions'])-1)
  def xy(p):return x0+p[0]*size,y0+(1-p[1])*size
  dr.text((x0,20),t['scene']['name'].upper(),fill=TX,font=font);dr.rectangle((x0,y0,x0+size,y0+size),outline=GR)
  for o in t['scene']['obstacles']:
   x,y=xy([o['x'],o['y']]);rr=o['r']*size;dr.ellipse((x-rr,y-rr,x+rr,y+rr),fill='#26384d',outline='#536780',width=2)
  if step<len(t['calls']):
   call=t['calls'][step]
   for p in call['candidates']:dr.line([xy(q) for q in p],fill='#22564f',width=1)
   dr.line([xy(q) for q in call['path']],fill='#f2bd72',width=3)
  points=[xy(p) for p in t['positions'][:step+1]]
  if len(points)>1:dr.line(points,fill=TX,width=2)
  x,y=xy(t['scene']['goal']);rr=.075*size;dr.ellipse((x-rr,y-rr,x+rr,y+rr),outline=CY,width=2);x,y=xy(t['positions'][step]);dr.ellipse((x-6,y-6,x+6,y+6),fill=CY)
 frames.append(im)
frames[0].save(O/'planning.gif',save_all=True,append_images=frames[1:],duration=110,loop=0,optimize=True);frames[10].save(O/'trajectories.png')
print('Created 5 SVG/PDF figures, a trajectory PNG, and an animated GIF.')
