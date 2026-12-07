"""Draw a combined, data-faithful root/shoot module with a schematic plant.

Uses the frozen module edge CSVs, retains every directed edge, and merges only
reciprocal edges with identical tissue membership into double-headed arrows.
Node placement and plant illustration are schematic, not biological coordinates.
"""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype']='none'
matplotlib.rcParams['pdf.fonttype']=42
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, PathPatch
from matplotlib.path import Path as MPath

HERE=Path(__file__).resolve().parent
OUT=HERE/'published'
COLORS={'roots':'#3877AF','shoots':'#CC7431','both':'#27796D'}
CORE={'AT5G41670','AT1G64190','AT2G15620','AT1G30510','AT2G27510'}
SYMBOLS={'AT5G41670':'PGD3','AT1G64190':'PGD1','AT2G15620':'NIR1','AT1G30510':'RFNR2',
'AT2G27510':'FD3','AT3G60750':'TKL1','AT5G40850':'UPM1','AT3G47520':'MDH',
'AT1G24280':'G6PD3','AT1G63940':'MDAR6','AT2G33550':'ASR3'}
POS={'AT5G41670':(8.0,6.4),'AT1G64190':(8.0,4.85),'AT2G15620':(11.2,6.4),
'AT1G30510':(14.25,4.85),'AT2G27510':(4.8,6.4),
'AT5G40850':(8.1,9.2),'AT3G47520':(4.8,9.2),'AT1G24280':(11.4,9.2),
'AT1G63940':(14.3,10.7),'AT2G33550':(16.25,8.35),
'AT5G40470':(6.3,11.1),'AT3G02910':(9.5,11.1),
'AT3G60750':(5.8,2.5),'AT4G25835':(10.2,2.5)}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    membership=defaultdict(dict)
    source_hashes={}
    tissue_nodes={}
    for tissue in ('roots','shoots'):
        folder=OUT/tissue
        source=folder/'nitrogen_module_edges.csv'
        manifest=json.loads((folder/'module_figure_manifest.json').read_text())
        assert sha(source)==manifest['files'][source.name]
        source_hashes[tissue]=sha(source)
        with source.open() as handle:
            rows=list(csv.DictReader(handle))
        tissue_nodes[tissue]={r[k] for r in rows for k in ('source','target')}
        for row in rows:
            membership[row['source'],row['target']][tissue]=int(row['rank'])
    assert tissue_nodes['roots'] & tissue_nodes['shoots']==CORE
    assert set(POS)==tissue_nodes['roots']|tissue_nodes['shoots']
    assert len(membership)==35
    groups=defaultdict(list)
    for (source,target),tissues in sorted(membership.items()):
        category='both' if len(tissues)==2 else next(iter(tissues))
        groups[(tuple(sorted((source,target))),category)].append((source,target))
    # Audit the plotted links against all 41 organ-specific directed predictions.
    assert sum(len(v) for v in groups.values())==35
    assert sum(len(v) for v in membership.values())==41
    fig,ax=plt.subplots(figsize=(18,14))
    fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
    ax.set(xlim=(0,18),ylim=(0,14));ax.axis('off')
    fig.patch.set_facecolor('white')
    ax.text(.65,13.45,'Nitrogen-associated modules in Arabidopsis',fontsize=23,weight='bold',color='#203B43')
    ax.text(.65,12.98,'Five shared genes at the centre of the selected root and shoot networks',fontsize=14,color='#5C6C72')
    for y,h,color in [(7.65,4.7,'#FFF8F1'),(4.05,3.6,'#EFF8F4'),(1.45,2.6,'#F1F6FB')]:
        ax.add_patch(FancyBboxPatch((3.4,y),14.15,h,boxstyle='round,pad=0.05,rounding_size=0.15',facecolor=color,edgecolor='none',zorder=0))
    for y in (4.05,7.65):
        ax.plot([3.55,17.4],[y,y],color='#AAB8BD',lw=1,ls=(0,(4,4)),zorder=1)
    ax.text(3.7,12.0,'SHOOTS',weight='bold',fontsize=15,color=COLORS['shoots'])
    ax.text(5.35,12.0,'12 genes · 26 directed predictions',fontsize=12,color='#61717A')
    ax.text(3.7,7.25,'SHARED GENES',weight='bold',fontsize=14,color=COLORS['both'])
    ax.text(3.7,3.65,'ROOTS',weight='bold',fontsize=15,color=COLORS['roots'])
    ax.text(11.0,3.65,'7 genes · 15 directed predictions',fontsize=12,color='#61717A')
    # Schematic Arabidopsis: rosette, flowering stem and branching root.
    green='#638D55'; light='#A7C48E'
    ax.plot([1.7,1.7,1.88,1.8],[5.75,8.0,10.1,11.65],color=green,lw=3,zorder=2)
    for x,y,w,h,a in [(1.05,7.3,1.8,.7,32),(2.3,7.6,1.8,.7,-32),(.98,8.2,1.5,.6,32),(2.35,8.5,1.5,.6,-30),(1.25,9.2,1.1,.45,38),(2.2,9.8,.9,.4,-35)]:
        ax.add_patch(Ellipse((x,y),w,h,angle=a,facecolor=light,edgecolor=green,lw=1.2,zorder=2))
        ax.plot([1.75,x],[y-.35,y],color=green,lw=1,zorder=3)
    for x,y in [(1.8,11.65),(1.25,11.1),(2.4,11.3)]:
        ax.plot([1.82,x],[10.65,y],color=green,lw=1.3)
        for dx,dy in [(-.12,0),(.12,0),(0,-.12),(0,.12)]:
            ax.add_patch(Ellipse((x+dx,y+dy),.22,.19,facecolor='#FCFCF6',edgecolor='#B7BEA3',lw=.7,zorder=4))
        ax.scatter([x],[y],s=12,c='#E5BE53',zorder=5)
    rootcolor='#907451'
    for coords in [[(1.7,5.75),(1.8,4.3),(1.5,2.1)],[(1.76,4.9),(.7,4.3),(.55,3.1)],[(1.75,4.35),(2.65,3.9),(2.95,2.7)],[(1.65,3.25),(.95,2.8),(.65,2.0)],[(1.7,3.8),(2.15,3.05),(2.25,2.3)]]:
        path=MPath(coords,[MPath.MOVETO,MPath.CURVE3,MPath.CURVE3])
        ax.add_patch(PathPatch(path,facecolor='none',edgecolor=rootcolor,lw=2,zorder=2))
    ax.scatter([1.7],[5.75],s=60,c=COLORS['both'],zorder=5)
    ax.plot([1.85,3.25],[5.75,5.75],ls=(0,(3,3)),color=COLORS['both'],lw=1.2)
    ax.text(1.7,1.65,'Schematic plant',ha='center',fontsize=10,color='#72807D')
    # Nodes use locus identifiers even when no short symbol is available.
    boxes={}
    for gene,(x,y) in POS.items():
        fill='#CDE8DD' if gene in CORE else '#E3EEF8' if gene in tissue_nodes['roots'] else '#FBE5D1'
        border=COLORS['both'] if gene in CORE else COLORS['roots'] if gene in tissue_nodes['roots'] else COLORS['shoots']
        if gene=='AT2G33550': fill='#E6DAF1';border='#8A64A4'
        patch=FancyBboxPatch((x-.94,y-.36),1.88,.72,boxstyle='round,pad=0.02,rounding_size=0.09',facecolor=fill,edgecolor=border,lw=1.3,zorder=5)
        ax.add_patch(patch);boxes[gene]=patch
        if gene in SYMBOLS:
            ax.text(x,y+.1,SYMBOLS[gene],ha='center',va='center',fontsize=13,weight='bold',color='#203B43',zorder=6)
            ax.text(x,y-.17,gene,ha='center',va='center',fontsize=9.5,color='#465A61',zorder=6)
        else:
            ax.text(x,y,gene,ha='center',va='center',fontsize=11,weight='bold',color='#203B43',zorder=6)
    curved={frozenset(['AT3G60750','AT5G41670']):-.25,frozenset(['AT3G47520','AT1G64190']):-.18,
            frozenset(['AT5G41670','AT1G30510']):-.17,
            frozenset(['AT2G15620','AT1G64190']):-.12,
            frozenset(['AT2G15620','AT1G63940']):-.16,
            frozenset(['AT1G24280','AT5G40850']):.20}
    for (pair,category),directions in sorted(groups.items()):
        a,b=directions[0]
        rad=curved.get(frozenset(pair),0)
        arrow=FancyArrowPatch(POS[a],POS[b],patchA=boxes[a],patchB=boxes[b],shrinkA=3,shrinkB=3,
            arrowstyle='<|-|>' if len(directions)==2 else '-|>',mutation_scale=14,
            connectionstyle=f'arc3,rad={rad}',color=COLORS[category],lw=1.9 if category=='both' else 1.5,alpha=.9,zorder=3)
        ax.add_patch(arrow)
    for x,category,label in [(3.8,'shoots','Shoot ranking'),(7.25,'roots','Root ranking'),(10.55,'both','Both rankings')]:
        ax.add_patch(FancyArrowPatch((x,.97),(x+.6,.97),arrowstyle='-|>',mutation_scale=12,color=COLORS[category],lw=2))
        ax.text(x+.72,.97,label,va='center',fontsize=11,color='#344F58')
    ax.text(3.8,.55,'Double-headed arrows retain both predicted directions. Purple node: ASR3 (annotated transcription factor).',fontsize=10,color='#596A72')
    ax.text(3.8,.2,'Selected within each frozen top 100; expression associations, not validated regulation. Outer genes are not necessarily organ-exclusive.',fontsize=9.3,color='#596A72')
    names=['combined_nitrogen_module.png','combined_nitrogen_module.svg','combined_nitrogen_module.pdf']
    for name in names:
        fig.savefig(OUT/name,dpi=180,facecolor='white',metadata={'Creator':'CORGI'} if name.endswith('.pdf') else None)
    svg=OUT/'combined_nitrogen_module.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)
    rows=[]
    for (source,target),tissues in sorted(membership.items()):
        rows.append(dict(source=source,target=target,root_rank=tissues.get('roots',''),shoot_rank=tissues.get('shoots',''),
            membership='both' if len(tissues)==2 else next(iter(tissues))))
    csvname='combined_nitrogen_module_edges.csv'
    with (OUT/csvname).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['source','target','root_rank','shoot_rank','membership'],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    names.append(csvname)
    manifest=dict(nodes=14,shared_nodes=sorted(CORE),unique_directed_edges=35,root_directed_edges=15,
        shoot_directed_edges=26,shared_directed_edges=6,drawn_links=len(groups),source_hashes=source_hashes,
        source_files={t:f'{t}/nitrogen_module_edges.csv' for t in source_hashes},
        reciprocal_rule='Collapse reciprocal directed predictions only when tissue membership is identical; use two arrowheads',
        layout='Shoot additions above; five shared genes central; root additions below. Plant is a schematic, not expression localization evidence.',
        selection='Same post hoc gene sets and frozen top-100 edge budgets as the separate module figures',
        files={name:sha(OUT/name) for name in names},script_sha256=sha(Path(__file__)),no_inference=True,no_gold=True)
    (OUT/'combined_nitrogen_module_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'14 genes, 35 distinct directed predictions, {len(groups)} drawn links; exported PNG, SVG, PDF and edge audit.')


if __name__=='__main__':
    main()
