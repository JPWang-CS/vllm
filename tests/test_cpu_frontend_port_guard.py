"""A CPU-only frontend must be checked before its actual process is spawned."""
import importlib.util,json,socket,subprocess,sys
from pathlib import Path


def test_cpu_frontend_busy_port_never_spawns_workload(tmp_path):
 source=Path(__file__).resolve().parents[1]/'scripts/ops/registered_fleet_bridge.py'
 spec=importlib.util.spec_from_file_location('frontend_port_bridge',source)
 bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
 root=tmp_path/'project';job=root/'runs/case/fleet-jobs/frontend'
 (job/'repair').mkdir(parents=True)
 (job/'repair/probe.py').write_text("from pathlib import Path;Path('SHOULD_NOT_RUN').write_text('bad')")
 marker=root/'SHOULD_NOT_RUN'
 with socket.socket() as occupied:
  occupied.bind(('127.0.0.1',0));occupied.listen()
  port=occupied.getsockname()[1]
  (job/'config.json').write_text(json.dumps({'project':str(root),'management':str(root),
   'job':'frontend','devices':[],'script':'repair/probe.py',
   'args':[json.dumps({'_fullnet_ports':{'frontend':port}})]}))
  result=subprocess.run([sys.executable,'-B','-X','utf8','-c',bridge.RUNNER,str(job)],capture_output=True,text=True,timeout=15)
 assert result.returncode!=0
 assert not marker.exists()
 assert json.loads((job/'port-preflight.json').read_text(encoding='utf-8'))['status']=='failed'
