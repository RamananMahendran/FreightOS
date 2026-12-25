import json
import numpy as np
import pytest
from fastapi.testclient import TestClient
from Module4.api import app,_init_message
from Module3.passenger.registry import catalog,output_directory,build_inputs
from Module3.passenger.synthetic_corridor import fingerprint
from Module3.passenger.contracts import Movement
from Module3.passenger.synthetic_training import predict


@pytest.fixture(scope='module')
def client():return TestClient(app)


@pytest.mark.parametrize('corridor',[c['id'] for c in catalog()])
def test_real_map_replay_and_matched_comparison(client,corridor):
    response=client.post('/api/v1/sim/run',json={'benchmark_corridor':corridor,'benchmark_scenario':48,'use_stgnn':True})
    assert response.status_code==200,response.text
    payload=response.json();comparison=payload['benchmark']
    assert comparison['corridor_id']==corridor and comparison['selected_mode']=='stgnn'
    assert set(comparison['arms'])=={'timetable','stgnn'}
    assert all(r['iterations']==16 and r['passenger_snapshot_identical'] for r in comparison['arms'].values())
    assert payload['network_source']=='frozen_passenger_resource_graph'
    assert payload['sidings']==[]  # no fabricated entry siding
    assert payload['verdict']!='ACCEPT'
    resources,_,_,_=build_inputs(corridor)
    points=np.array([p for r in resources for p in r.path])
    for trip in payload['trips']:
        coords=np.array(trip['path'])
        assert ((coords>=points.min(0)-1e-6)&(coords<=points.max(0)+1e-6)).all()
        assert len(trip['path'])==len(trip['timestamps'])
    assert any(t.get('service_type')=='passenger' for t in payload['trips'])
    for event in payload['safety_events']:
        assert points[:,0].min()-1e-6<=event['lon']<=points[:,0].max()+1e-6
        assert points[:,1].min()-1e-6<=event['lat']<=points[:,1].max()+1e-6
    # Both directions must use reversed real endpoints, never synthetic routes.
    assert len(payload['corridors'])==2
    a,b=payload['corridors']
    assert a['path'][0]==b['path'][-1] and a['path'][-1]==b['path'][0]
    assert _init_message(payload)['benchmark']==comparison
    replay=client.get('/api/v1/sim/runs/'+payload['run_id']).json()
    assert replay==payload
    other=client.post('/api/v1/sim/run',json={'benchmark_corridor':corridor,'benchmark_scenario':48,'use_stgnn':False}).json()
    assert other['benchmark']['selected_mode']=='timetable'
    assert other['benchmark']['arms']==comparison['arms']
    assert other['passenger']['passenger_movements']==payload['passenger']['passenger_movements']


def test_catalog_validation_and_unknown_corridor(client):
    rows=client.get('/api/v1/sim/benchmark-corridors').json()['corridors']
    assert len(rows)>=3 and all(c['ready'] and c['model_available'] for c in rows)
    assert client.post('/api/v1/sim/run',json={'benchmark_corridor':'../../elsewhere'}).status_code==422
    assert client.post('/api/v1/sim/run',json={'benchmark_corridor':rows[0]['id'],'benchmark_scenario':1}).status_code==422
    assert client.post('/api/v1/sim/run',json={'benchmark_corridor':rows[0]['id'],'inject_breakdown':True}).status_code==422


def test_foreign_corridor_checkpoint_rejected():
    resources,_,_,_=build_inputs('palayasivaram_palur')
    with pytest.raises(ValueError,match='network mismatch'):
        predict([],[],resources,8,output_directory('walajabad_palur')/'stgnn.pt')


def test_missing_model_explicitly_rejected_without_substitution(monkeypatch,tmp_path,client):
    import Module4.benchmark as benchmark
    monkeypatch.setattr(benchmark,'output_directory',lambda _:tmp_path)
    response=client.post('/api/v1/sim/run',json={'benchmark_corridor':'walajabad_palur','use_stgnn':True})
    assert response.status_code==422 and 'No trained ST-GNN' in response.json()['detail']


def test_stream_comparison_and_recoverable_invalid_selection(client):
    payload=client.post('/api/v1/sim/run',json={'benchmark_corridor':'walajabad_palur','use_stgnn':True}).json()
    with client.websocket_connect('/ws/sim/'+payload['run_id']) as ws:
        assert ws.receive_json()['benchmark']==payload['benchmark']
        ws.send_json({'action':'pause'})
        ws.send_json({'action':'rerun','params':{'benchmark_corridor':'unknown'}})
        while True:
            message=ws.receive_json()
            if message['type']=='error':break
        assert 'Unknown benchmark corridor' in message['detail']
        ws.send_json({'action':'rerun','params':{'benchmark_corridor':'walajabad_palur','use_stgnn':False}})
        while True:
            message=ws.receive_json()
            if message['type']=='init':break
        assert message['benchmark']['selected_mode']=='timetable'


def test_custom_corridor_pack_uses_explicit_direction(monkeypatch,tmp_path):
    import Module3.passenger.registry as registry
    from Module3.passenger.synthetic_corridor import generate_timetable
    resources,adjacency,_,patterns=build_inputs()
    for row in patterns['services']+patterns['nonstop_envelopes']:
        row['direction']=1 if row['origin']=='WJ' else -1
        row['origin']='CUSTOM_A' if row['direction']==1 else 'CUSTOM_B'
    (tmp_path/'input_network.json').write_text(json.dumps({'resources':[r.model_dump() for r in resources],
        'adjacency':adjacency.tolist(),'provenance':{'source':'test fixture'}}))
    (tmp_path/'input_patterns.json').write_text(json.dumps(patterns))
    monkeypatch.setattr(registry,'configuration',lambda _: {'input_network':True})
    monkeypatch.setattr(registry,'output_directory',lambda _: tmp_path)
    mapped,_,_,source=registry.build_inputs('custom')
    day=generate_timetable(73,0,mapped,patterns=source)
    assert {r['direction'] for r in day['records']}=={-1,1}
    source['services'][0].pop('direction')
    (tmp_path/'input_patterns.json').write_text(json.dumps(source))
    with pytest.raises(ValueError,match='explicit direction'):
        registry.build_inputs('custom')
