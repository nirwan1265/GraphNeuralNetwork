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
    # Original vector illustration guided by the user's botanical reference:
    # basal rosette, slender inflorescence, four-petalled flowers and fine roots.
    import numpy as np
    green='#749846'; dark='#64863C'

    def curve(points, color, width, z=2):
        codes=[MPath.MOVETO]+[MPath.CURVE4]*(len(points)-1)
        ax.add_patch(PathPatch(MPath(points,codes),facecolor='none',edgecolor=color,
                              lw=width,capstyle='round',zorder=z))

    def leaf(base, tip, width, fill, z=4):
        base=np.array(base); tip=np.array(tip)
        axis=tip-base; normal=np.array([-axis[1],axis[0]])/np.linalg.norm(axis)
        points=[base,base+.24*axis+width*.9*normal,
                base+.82*axis+width*normal,tip,
                base+.87*axis-width*.7*normal,
                base+.28*axis-width*.85*normal,base]
        ax.add_patch(PathPatch(MPath(points,[MPath.MOVETO]+[MPath.CURVE4]*6),
                              facecolor=fill,edgecolor=green,lw=.75,zorder=z))
        curve([base,base+.3*axis,base+.7*axis,base+.96*axis],dark,.55,z+1)
        for t in (.37,.56,.72):
            start=base+t*axis
            for sign in (-1,1):
                end=base+(t+.15)*axis+sign*width*.39*normal
                ax.plot([start[0],end[0]],[start[1],end[1]],
                        color=dark,lw=.35,alpha=.55,zorder=z+1)

    # The root crown stays aligned with the shared-gene band.
    crown=(1.68,5.75)
    curve([crown,(1.72,7.4),(1.66,9.3),(1.76,11.25)],green,1.9)
    # Sparse ascending branches and narrow siliques / cauline leaves.
    for branch in [[(1.71,8.2),(1.4,8.8),(.88,9.15),(.65,9.85)],
                   [(1.72,8.3),(2.03,8.85),(2.54,9.2),(2.68,9.85)],
                   [(1.75,10.0),(1.42,10.55),(1.08,10.65),(.95,11.0)],
                   [(1.74,10.1),(2.0,10.55),(2.18,10.85),(2.36,11.25)]]:
        curve(branch,green,1.1)
    leaf((.84,9.33),(.55,10.12),.045,'#90B85D',3)
    leaf((2.48,9.42),(2.72,10.13),.04,'#90B85D',3)
    leaf((2.12,10.72),(2.43,11.4),.055,'#90B85D',3)
    # Fine taproot and lateral roots, tapering away from the crown.
    root='#A5A77A'
    curve([crown,(1.61,4.65),(1.82,3.45),(1.67,2.3)],root,1.15)
    for points in [
        [(1.68,5.25),(1.4,5.02),(1.18,4.86),(1.03,4.48)],
        [(1.69,4.98),(1.98,4.72),(2.19,4.6),(2.34,4.17)],
        [(1.70,4.62),(1.4,4.41),(1.15,4.06),(1.06,3.69)],
        [(1.73,4.26),(1.98,4.02),(2.15,3.79),(2.2,3.47)],
        [(1.73,3.89),(1.52,3.68),(1.37,3.41),(1.3,3.11)],
        [(1.73,3.53),(1.91,3.28),(2.03,3.06),(2.02,2.8)],
        [(1.71,3.14),(1.55,2.97),(1.52,2.73),(1.48,2.56)],
        [(1.24,4.91),(1.16,4.59),(.97,4.5),(.91,4.28)],
        [(2.06,4.68),(2.1,4.43),(2.07,4.25),(2.14,4.05)],
        [(1.38,4.34),(1.24,4.23),(.96,4.2),(.89,4.02)],
        [(2.02,3.94),(2.24,3.85),(2.37,3.68),(2.42,3.54)],
        [(1.47,3.55),(1.5,3.37),(1.42,3.17),(1.49,2.98)]]:
        curve(points,root,.62)
    # Leaves radiate from one basal rosette rather than up the flowering stem.
    for tip,width,fill in [((.48,7.18),.33,'#88B457'),
                           ((2.56,7.55),.34,'#86AF50'),
                           ((.25,6.13),.36,'#93BC60'),
                           ((2.96,6.57),.35,'#8BB452'),
                           ((.52,5.03),.35,'#8AB459'),
                           ((2.96,5.45),.37,'#82AB4F'),
                           ((1.27,6.82),.14,'#91B65C'),
                           ((2.19,4.86),.25,'#93BB60')]:
        leaf(crown,tip,width,fill)
    # Small white cruciform flowers and buds on a loose inflorescence.
    for x,y in [(1.76,11.73),(1.16,11.43),(2.14,11.58)]:
        curve([(1.75,10.85),(x,11.1),(x-.08,y-.25),(x,y)],green,.85)
        for dx,dy,angle in [(-.11,.025,20),(.11,-.025,20),(.025,.14,-15),(-.025,-.14,-15)]:
            ax.add_patch(Ellipse((x+dx,y+dy),.20,.27,angle=angle,
                                facecolor='#FFFEF4',edgecolor='#AAB48A',lw=.6,zorder=6))
        ax.scatter([x],[y],s=8,c='#C0B950',zorder=7)
    for x,y,a in [(1.42,11.94,-20),(.95,11.03,35),(1.94,11.96,25)]:
        curve([(1.76,11.1),(x,11.4),(x-.05,y-.14),(x,y)],green,.7)
        ax.add_patch(Ellipse((x,y),.12,.23,angle=a,facecolor='#CED9A3',edgecolor=green,lw=.6,zorder=5))
    ax.plot([1.87,3.25],[5.75,5.75],ls=(0,(3,3)),color=COLORS['both'],lw=1.0,zorder=1)
    ax.text(1.7,1.65,'Schematic Arabidopsis',ha='center',fontsize=10,color='#72807D')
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
