"""Render the frozen top 100 edges per tissue in a running Cytoscape instance.

Uses CyREST on localhost:1234. Creates new networks without modifying existing
ones. No inference, edge rescoring, threshold tuning or regulatory labels.
"""
import hashlib
import json
import itertools
import time
import networkx as nx
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
PUBLISHED = HERE / 'published'
BASE = 'http://localhost:1234/v1'
STYLE_NAME = 'CORGI nitrogen top100'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def request(method, path, **kwargs):
    response = requests.request(method, BASE + path, timeout=120, **kwargs)
    response.raise_for_status()
    return response


def style():
    defaults = {
        'NETWORK_BACKGROUND_PAINT': '#FFFFFF', 'NETWORK_FORCE_HIGH_DETAIL': True,
        'NODE_SHAPE': 'ROUND_RECTANGLE', 'NODE_WIDTH': 145.0, 'NODE_HEIGHT': 42.0,
        'NODE_FILL_COLOR': '#D9EFEB', 'NODE_BORDER_PAINT': '#267C72',
        'NODE_BORDER_WIDTH': 1.0, 'NODE_LABEL_COLOR': '#18333A',
        'NODE_LABEL_FONT_SIZE': 14, 'NODE_LABEL_FONT_FACE': 'SansSerif,plain,14',
        'NODE_LABEL_WIDTH': 140.0,
        'EDGE_WIDTH': 2.0, 'EDGE_CURVED': True, 'EDGE_STACKING': 'AUTO_BEND',
        'EDGE_SOURCE_ARROW_SHAPE': 'NONE', 'EDGE_TARGET_ARROW_SHAPE': 'DELTA',
        'EDGE_STROKE_UNSELECTED_PAINT': '#85939F',
        'EDGE_TARGET_ARROW_UNSELECTED_PAINT': '#85939F',
        'EDGE_TRANSPARENCY': 230,
    }
    mappings = [dict(mappingType='passthrough', mappingColumn='symbol',
                     mappingColumnType='String', visualProperty='NODE_LABEL')]
    for prop in ('EDGE_STROKE_UNSELECTED_PAINT', 'EDGE_TARGET_ARROW_UNSELECTED_PAINT'):
        mappings.append(dict(mappingType='discrete', mappingColumn='highlight',
            mappingColumnType='String', visualProperty=prop,
            map=[dict(key='Top 10', value='#D97820'), dict(key='Ranks 11-100', value='#85939F')]))
    mappings.append(dict(mappingType='discrete', mappingColumn='highlight',
        mappingColumnType='String', visualProperty='EDGE_WIDTH',
        map=[dict(key='Top 10', value='4.0'), dict(key='Ranks 11-100', value='2.0')]))
    return dict(title=STYLE_NAME, defaults=[dict(visualProperty=k, value=v) for k,v in defaults.items()], mappings=mappings)


def pack_components(network, view_id):
    """Lay out connected components, prevent label overlaps, and pack for Cytoscape rendering."""
    current = request('GET', f'/networks/{network}/views/first').json()
    nodes = {n['data']['id']: n for n in current['elements']['nodes']}
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from((e['data']['source'], e['data']['target']) for e in current['elements']['edges'])
    boxes = []
    for component in sorted(nx.connected_components(graph), key=lambda c: (-len(c), min(c))):
        keys = sorted(component)
        if len(keys) == 2:
            points = {keys[0]: (0., 0.), keys[1]: (220., 0.)}
        else:
            # Bound each component's layout instead of globally magnifying a
            # nearly overlapping pair in Cytoscape's force-directed output.
            pos = nx.kamada_kawai_layout(graph.subgraph(keys), weight=None)
            span = len(keys)**.5
            points = {k:[float(pos[k][0])*115*span, float(pos[k][1])*85*span] for k in keys}
            for iteration in range(250):
                moved = False
                for a,b in itertools.combinations(keys,2):
                    dx = points[b][0]-points[a][0]; dy = points[b][1]-points[a][1]
                    ox,oy = 180.-abs(dx), 80.-abs(dy)
                    if ox > 0 and oy > 0:
                        axis = 0 if ox < oy else 1
                        delta = (ox if axis==0 else oy)/2+.1
                        sign = 1 if (dx if axis==0 else dy)>=0 else -1
                        points[a][axis] -= sign*delta; points[b][axis] += sign*delta
                        moved = True
                if not moved:
                    break
        left = min(x for x,y in points.values()); top = min(y for x,y in points.values())
        width = max(x for x,y in points.values()) - left + 145.
        height = max(y for x,y in points.values()) - top + 42.
        boxes.append((points,left,top,width,height))
    positions = {}; x = y = row_height = 0.
    row_width = max(2600., max(b[3] for b in boxes))
    for points,left,top,width,height in boxes:
        if x and x+width > row_width:
            y += row_height + 110.; x = row_height = 0.
        for key,(px,py) in points.items():
            positions[key] = (x+px-left+72.5, y+py-top+21.)
        x += width + 100.; row_height = max(row_height,height)
    assert all(abs(positions[a][0]-positions[b][0]) >= 150. or
               abs(positions[a][1]-positions[b][1]) >= 48.
               for a,b in itertools.combinations(positions,2)), 'Overlapping node rectangles'
    updates = [dict(SUID=int(k), view=[dict(visualProperty='NODE_X_LOCATION',value=x),
                                    dict(visualProperty='NODE_Y_LOCATION',value=y)])
               for k,(x,y) in positions.items()]
    request('PUT', f'/networks/{network}/views/{view_id}/nodes', json=updates)
    for table, elements in [('defaultnode',current['elements']['nodes']),('defaultedge',current['elements']['edges'])]:
        request('PUT', f'/networks/{network}/tables/{table}', json=dict(key='SUID',dataKey='SUID',
            data=[dict(SUID=int(e['data']['SUID']),selected=False) for e in elements]))
    return len(boxes)


def main():
    version = request('GET', '/version').json()
    # Use only our own dedicated style; never replace another network's style.
    styles = request('GET', '/styles').json()
    visual = style()
    if STYLE_NAME not in styles:
        request('POST', '/styles', json=visual)
    else:
        saved = request('GET', '/styles/' + quote(STYLE_NAME)).json()
        assert sorted(saved['mappings'], key=lambda m:m['visualProperty']) == sorted(visual['mappings'], key=lambda m:m['visualProperty']), 'Existing style differs'
    request('PUT', '/styles/' + quote(STYLE_NAME) + '/dependencies',
            json=[dict(visualPropertyDependency='nodeSizeLocked', enabled=False)])
    (PUBLISHED / 'top100_cytoscape_style.json').write_text(json.dumps(visual, indent=2)+'\n')
    for tissue in ('roots', 'shoots'):
        out = PUBLISHED / tissue
        manifest = out / 'top100_figure_manifest.json'
        prior = json.loads(manifest.read_text()) if manifest.exists() else None
        source = out / 'top1000_annotated.csv'
        summary = json.loads((out / 'summary.json').read_text())
        assert sha(source) == summary['files'][source.name]
        full = pd.read_csv(source)
        top = full.iloc[:100].copy()
        assert top['rank'].tolist() == list(range(1,101))
        assert not top[['source','target']].duplicated().any()
        assert (top.source != top.target).all()
        assert top.acat_rank_score.is_monotonic_decreasing
        top['highlight'] = ['Top 10' if r <= 10 else 'Ranks 11-100' for r in top['rank']]
        top.to_csv(out / 'top100_edges.csv', index=False)
        symbols = dict(zip(top.source, top.source_symbol))
        symbols.update(zip(top.target, top.target_symbol))
        nodes = [dict(data=dict(id=g, name=g, locus_id=g, symbol=str(symbols[g]), selected=False))
                 for g in sorted(symbols)]
        edges = [dict(data=dict(id=f'{tissue}_{r.rank}', source=r.source, target=r.target,
                     interaction='predicted', rank=int(r.rank), acat_rank_score=float(r.acat_rank_score),
                     highlight=r.highlight, selected=False)) for r in top.itertuples()]
        network = dict(data=dict(name=f'CORGI nitrogen {tissue} | raw ACAT | top 100',
            description='Frozen top 100 directed predictions. Orange: ranks 1-10; gray: 11-100. Directions are predictions, not validated regulation.'),
            elements=dict(nodes=nodes, edges=edges))
        if prior and prior['network_suid'] in request('GET','/networks').json():
            suid = prior['network_suid']
        else:
            created = request('POST', '/networks', params={'collection': 'CORGI nitrogen top100'}, json=network).json()
            suid = created['networkSUID']
        request('GET', '/apply/styles/' + quote(STYLE_NAME) + '/' + str(suid))
        layout = dict(network=str(suid), defaultSpringLength='100', numIterations='1000', isDeterministic='true')
        response = request('POST', '/commands/layout/force-directed', json=layout)
        if 'errors' in response.json() and response.json()['errors']:
            raise RuntimeError(response.text)
        time.sleep(2)  # CyREST tasks return before the Swing renderer has repainted.
        view_id = request('GET', f'/networks/{suid}/views').json()[0]
        components = pack_components(suid, view_id)
        request('PUT', '/networks/views/currentNetworkView', json=dict(networkViewSUID=view_id))
        time.sleep(1)
        request('GET', '/apply/fit/' + str(suid))
        time.sleep(2)
        viewport = request('GET', f'/networks/{suid}/views/{view_id}/network').json()
        scale = next(v['value'] for v in viewport if v['visualProperty']=='NETWORK_SCALE_FACTOR')
        request('PUT', f'/networks/{suid}/views/{view_id}/network',
                json=[dict(visualProperty='NETWORK_SCALE_FACTOR',value=scale*.9)])
        time.sleep(1)
        rendered = request('GET', f'/networks/{suid}/views/first').json()
        assert len(rendered['elements']['nodes']) == len(nodes)
        assert len(rendered['elements']['edges']) == 100
        ids = {n['data']['id']:n['data']['locus_id'] for n in rendered['elements']['nodes']}
        assert {(ids[e['data']['source']],ids[e['data']['target']],e['data']['rank'])
                for e in rendered['elements']['edges']} == set(zip(top.source,top.target,top['rank']))
        assert sum(e['data']['highlight']=='Top 10' for e in rendered['elements']['edges']) == 10
        (out / 'top100_cytoscape.cyjs').write_text(json.dumps(rendered, indent=2)+'\n')
        png = request('GET', f'/networks/{suid}/views/first.png', params={'w': 3200})
        assert png.content.startswith(b'\x89PNG\r\n\x1a\n'), png.headers.get('Content-Type')
        (out / 'top100_cytoscape.png').write_bytes(png.content)
        record = dict(tissue=tissue, nodes=len(nodes), edges=100, highlighted_edges=10,
            source_file=source.name, source_sha256=sha(source), cytoscape=version,
            network_suid=suid, style=STYLE_NAME, layout=layout,
            component_packing='Kamada-Kawai component coordinates; nonoverlapping 145x42 gene boxes; 2600-unit rows; 100/110-unit component gaps',
            components=components, export_margin_scale=.9, node_size_locked=False, style_sha256=sha(PUBLISHED / 'top100_cytoscape_style.json'),
            script_sha256=sha(Path(__file__)), selection='Frozen ACAT ranks 1-100; highlight ranks 1-10',
            no_inference=True, no_gold=True,
            files={name:sha(out/name) for name in ('top100_edges.csv','top100_cytoscape.cyjs','top100_cytoscape.png')})
        manifest.write_text(json.dumps(record, indent=2)+'\n')
        print(f'{tissue}: network {suid}, {len(nodes)} nodes, 100 edges, exactly 10 highlighted; PNG exported', flush=True)


if __name__ == '__main__':
    main()
