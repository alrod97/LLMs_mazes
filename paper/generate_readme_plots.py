"""Reference-style bubble plots of the original 2D image benchmark.

All figures use complete independently audited saved cohorts. No API calls.
Bubble sizes indicate model-family tiers, not disclosed parameter counts.
"""
from __future__ import annotations
import json
import shutil
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox
from generate_grouped_plots import OUT, NAMES, EFFORT_ORDER, collect
from generate_ultra_grouped_plots import collect as collect_ultra

FRONTIER = ('gpt-6-astra','gpt-6-sol','gpt-6-luna','claude-opus-5-5','gemini-4-argon')
PROVIDERS = {'OpenAI':'#2563eb','Anthropic':'#e53935','Google':'#ef6c00'}
CLAUDE_GENERATION_COLORS = {'4.5':'#8e63b6','4.6':'#3579b8','4.7':'#169c88','4.8':'#e69b2d','5':'#cc5a87','5.5':'#e53935'}

def claude_generation(model):
    match=re.match(r'claude-(?:haiku|sonnet|opus)-(\d+)(?:-(\d+))?',model)
    if not match:raise ValueError(f'Unknown Claude generation: {model}')
    return '.'.join(v for v in match.groups() if v is not None)

TIERS = {'Small':110,'Mid':230,'Large':440}
NAMES.update({'claude-haiku-4-5-20251001':'Haiku 4.5','claude-opus-4-6':'Opus 4.6',
              'claude-sonnet-4-6':'Sonnet 4.6'})
STYLE = ('--','-.',':','-')

def provider(model):
    return 'OpenAI' if model.startswith('gpt-') else 'Anthropic' if model.startswith('claude-') else 'Google'

def tier(model):
    if any(s in model for s in ('haiku','luna')):return 'Small'
    if any(s in model for s in ('-mini','sonnet','terra')) or model=='gpt-6-sol':return 'Mid'
    return 'Large'

def label(p):
    name=NAMES.get(p['model'],p['model']).replace('Claude ','')
    effort={'medium':'med.','default':'default'}.get(p['effort'],p['effort'])
    return f'{name} ({effort})'

def setup(ax, cases):
    ax.set_facecolor('#fafafa')
    ax.set_xscale('log')
    ax.set_xlim((6,1100) if cases==100 else (.7,140))
    ax.set_ylim(-5,115)
    ticks=[10,30,100,300,1000] if cases==100 else [1,3,10,30,100]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}K'))
    ax.set_yticks(range(0,101,20))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:g}%'))
    ax.grid(color='#e8e8e8',alpha=.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_color('#aaa')
    ax.tick_params(colors='#444',labelsize=13)
    ax.set_xlabel('Output tokens across the set (thinking + answer)',fontsize=13,fontweight='bold',labelpad=12)


def annotate(ax, points, cases, fontsize=9):
    """Place full labels in screen space, keeping labels off bubbles and peers."""
    fig=ax.figure;fig.canvas.draw();renderer=fig.canvas.get_renderer()
    bounds=ax.get_window_extent().padded(-6)
    centers=[ax.transData.transform((p['output_tokens']/1000,p['audited_solved']*100/cases)) for p in points]
    bubbles=[Bbox.from_bounds(x-14,y-14,28,28) for x,y in centers]
    occupied=[]
    placements=[]
    order=sorted(range(len(points)),key=lambda i:(-points[i]['audited_solved'],points[i]['output_tokens']))
    for i in order:
        p=points[i];x,y=centers[i]
        text=ax.text(0,0,label(p),fontsize=fontsize,fontweight='semibold')
        box=text.get_window_extent(renderer);text.remove();w,h=box.width+6,box.height+4
        candidates=[]
        for dy in (18,-28,40,-50,62,-72,84,-94,106,-116,128,-138):
            for dx in (15,-15,45,-45,90,-90,145,-145,210,-210):
                left=x+dx if dx>0 else x+dx-w
                bottom=y+dy
                b=Bbox.from_bounds(left,bottom,w,h)
                outside=max(bounds.x0-b.x0,0)+max(b.x1-bounds.x1,0)+max(bounds.y0-b.y0,0)+max(b.y1-bounds.y1,0)
                collision=sum(b.overlaps(other) for other in occupied)*10000+sum(b.overlaps(other) for other in bubbles)*3000
                distance=abs(dx)*.5+abs(dy)
                candidates.append((outside*10000+collision+distance,b))
        _,best=min(candidates,key=lambda v:v[0]);occupied.append(best)
        label_pos=ax.transData.inverted().transform((best.x0+3,best.y0+2))
        ax.annotate(label(p),(p['output_tokens']/1000,p['audited_solved']*100/cases),
                    xytext=label_pos,fontsize=fontsize,fontweight='semibold',ha='left',va='bottom',color='#222',
                    arrowprops={'arrowstyle':'-','lw':.8,'color':'#a0a0a0'},
                    bbox={'facecolor':'white','edgecolor':'none','alpha':.85,'pad':.5},zorder=6)
        placements.append({'model':p['model'],'effort':p['effort'],'inside':bool(bounds.contains(best.x0,best.y0) and bounds.contains(best.x1,best.y1))})
    return placements

def draw(ax, points, cases, fontsize=9, model_colors=None):
    setup(ax,cases)
    models=list(dict.fromkeys(p['model'] for p in points))
    for i,model in enumerate(models):
        pp=sorted((p for p in points if p['model']==model),key=lambda p:EFFORT_ORDER[p['effort']])
        color=model_colors[model] if model_colors else PROVIDERS[provider(model)]
        if len(pp)>1:
            ax.plot([p['output_tokens']/1000 for p in pp],[p['audited_solved']*100/cases for p in pp],
                    color=color,alpha=.25,lw=2.3,ls=STYLE[i%len(STYLE)],zorder=2)
        for p in pp:
            ax.scatter(p['output_tokens']/1000,p['audited_solved']*100/cases,
                       s=TIERS[tier(model)],facecolor='white' if p['cap_limited'] else color,
                       edgecolor=color if p['cap_limited'] else 'white',lw=1.6,alpha=.9,zorder=4)
    return annotate(ax,points,cases,fontsize)

def legends(fig, models, generation_colors=None):
    providers=list(dict.fromkeys(provider(m) for m in models))
    handles=[Line2D([],[],marker='o',lw=0,color=PROVIDERS[p],markersize=9,label=p) for p in providers]
    if generation_colors:
        generations=sorted({claude_generation(m) for m in models},key=lambda v:tuple(map(int,v.split('.'))))
        handles=[Line2D([],[],marker='o',lw=0,color=generation_colors[g],markersize=9,label='Claude '+g) for g in generations]
    handles += [Line2D([],[],marker='o',lw=0,color='#888',markersize=np.sqrt(v)*.55,label=k+' tier') for k,v in TIERS.items()]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.895),ncol=len(handles),frameon=True,fontsize=13)

def save(fig,stem):
    for ext in ('png','svg','pdf'):fig.savefig(OUT/f'{stem}.{ext}',dpi=220,facecolor='white')
    plt.close(fig)

def footer(fig,cases):
    fig.text(.08,.065,f'{cases} original 2D images per setting · independent shortest-path audit · output includes hidden reasoning.',fontsize=11,color='#555')
    fig.text(.08,.035,'Effort/caps are provider-specific. Open bubbles: capped unfinished answers. Size denotes family tier, not parameter count.',fontsize=11,color='#555')

def single(points,cases,stem,title):
    fig,ax=plt.subplots(figsize=(14,9));fig.subplots_adjust(left=.08,right=.96,bottom=.16,top=.79)
    fig.suptitle(title,fontsize=21,fontweight='bold',y=.97)
    models=list(dict.fromkeys(p['model'] for p in points))
    generation_colors=CLAUDE_GENERATION_COLORS if stem.startswith('fig_2d_claude_') else None
    legends(fig,models,generation_colors)
    model_colors={m:generation_colors[claude_generation(m)] for m in models} if generation_colors else None
    placements=draw(ax,points,cases,13,model_colors)
    ax.set_ylabel('Audited exact solve rate',fontsize=15,fontweight='bold',labelpad=12)
    footer(fig,cases);save(fig,stem)
    return placements

def gpt_family(points,cases,stem):
    groups=[('GPT-5.4',lambda m:m.startswith('gpt-5.4')),('GPT-5.5',lambda m:m=='gpt-5.5'),
            ('GPT-5.6',lambda m:m.startswith('gpt-5.6')),('GPT-6',lambda m:m.startswith('gpt-6-'))]
    fig,axes=plt.subplots(2,2,figsize=(18,13.6));fig.subplots_adjust(left=.065,right=.97,bottom=.15,top=.83,hspace=.39,wspace=.17)
    fig.suptitle('GPT Family · Reasoning Token Efficiency'+(' · Ultra-Hard' if cases==10 else ' · Core'),fontsize=23,fontweight='bold',y=.98)
    legends(fig,[p['model'] for p in points]);placements=[]
    for ax,(title,predicate) in zip(axes.flat,groups):
        ax.set_title(title,fontsize=15,fontweight='bold',pad=12)
        pp=[p for p in points if predicate(p['model'])]
        placements+=draw(ax,pp,cases,12)
        ax.set_ylabel('Audited exact solve rate',fontweight='bold')
    footer(fig,cases);save(fig,stem)
    return placements

def build():
    core,ultra=collect(),collect_ultra()
    plots={};layout={}
    for cases,points,suffix in [(100,core,'core'),(10,ultra,'ultra')]:
        frontier=[p for p in points if p['model'] in FRONTIER]
        assert set(p['model'] for p in frontier)==set(FRONTIER)
        gpt=[p for p in points if p['model'].startswith('gpt-')]
        claude=[p for p in points if p['model'].startswith('claude-')]
        for kind,pp in [('frontier',frontier),('gpt',gpt),('claude',claude)]:
            stem=f'fig_2d_{kind}_{suffix}';plots[stem]=pp
            if kind=='gpt':layout[stem]=gpt_family(pp,cases,stem)
            else:layout[stem]=single(pp,cases,stem,('Frontier Models' if kind=='frontier' else 'Claude Family')+' · Reasoning Token Efficiency'+(' · 100 Core Mazes' if cases==100 else ' · 10 Ultra-Hard Mazes'))
    exclusions={}
    for suffix,filename in [('core','fig_efficiency_scatter_data.json'),('ultra','fig_ultra_grouped_data.json')]:
        exclusions[suffix]=json.loads((OUT/filename).read_text())['excluded']
    data={'dataset':'Original 2D image mazes only; 100 core / 10 ultra-hard',
          'score':'Independent grid replay: reachability, legal shortest route and answer metadata',
          'x_metric':'Sum of output tokens including hidden reasoning in scored responses',
          'bubble_sizes':'Qualitative model-family tiers, not known parameter counts',
          'claude_generation_colors':CLAUDE_GENERATION_COLORS,
          'frontier_models':FRONTIER,'plots':plots,'excluded':exclusions,'label_layout':layout}
    (OUT/'fig_2d_readme_data.json').write_text(json.dumps(data,indent=2)+'\n')
    # Keep README hero and historical main-image links on the frontier cohort.
    for source,target in [('fig_2d_frontier_core','fig_latest_models'),('fig_2d_frontier_ultra','fig_ultra_latest_models')]:
        for ext in ('png','svg'):
            shutil.copyfile(OUT/f'{source}.{ext}', OUT/f'{target}.{ext}')
    shutil.copyfile(OUT/'fig_2d_frontier_core.png',OUT/'fig_efficiency_scatter.png')
    from generate_hero import build as build_hero
    build_hero()
    print('Prepared six reference-style plots:', {k:len(v) for k,v in plots.items()})

if __name__=='__main__':build()
