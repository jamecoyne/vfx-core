"""Render a moving sequence through the DLL and the reference CLI, each in one process, so on one
GPU device each."""
import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"tools"))
from batch import Batch

p=argparse.ArgumentParser()
p.add_argument("host"); p.add_argument("plugin"); p.add_argument("cli"); p.add_argument("scratch")
p.add_argument("--quick",action="store_true",help="8 bit only: every mode, row order, alpha and render order")
a=p.parse_args(); scratch=Path(a.scratch); scratch.mkdir(parents=True,exist_ok=True)
subprocess.run([a.host,a.plugin,"export"],check=True)
host=Batch([a.host,a.plugin,"cases"]); cli=Batch([a.cli,"--cases"])
def reference(name,*options,frames=None):
    out=scratch/"reference.argb"
    cli.run(f"the CLI, {name}",frames or source,out,320,180,*options)
    return out.read_bytes()
cases=0
for premult in (0,1):
    raw=bytearray()
    for t in range(32):
        for y in range(180):
            for x in range(320):
                moving=20+t*6 <= x < 60+t*6 and 60 <= y < 105
                alpha=128 if premult else 255
                v=(110 if moving else 12) if premult else (220 if moving else 24)
                raw.extend((alpha,v,v,v))
    source=scratch/f"input-{premult}.argb"; source.write_bytes(raw)
    for mode,index in (("overlay",0),("matte",1),("swarm",3)):
        options=["--mode",mode]+(["--straight-alpha"] if not premult else [])
        ref=reference(f"{mode} premult={premult}",*options)
        float_ref=None if a.quick else reference(f"{mode} float premult={premult}",*options,"--float")
        for depth in ((8,) if a.quick else (8,16,32)):
            for top in (0,1):
                # Forwards, backwards, shuffled, and every frame cold on a fresh instance.
                for order in (0,1,2,3):
                    out=scratch/"output.argb"
                    name=f"{mode} {depth} bit top={top} premult={premult} order={order}"
                    host.run(name,source,out,index,depth,top,premult,order)
                    actual=out.read_bytes(); assert len(actual)==len(ref)
                    expected=ref if depth==8 else float_ref
                    error=0 if actual==expected else max(abs(x-y) for x,y in zip(actual,expected))
                    assert error <= (0 if depth==8 else 1),f"{name}: wrong picture, max error {error}"
                    cases+=1
                    print(f"{name}: max error {error}",flush=True)
def masked_frames(hidden):
    """A square crossing out from under a mask that covers the left half, with the footage's
    colour kept under the mask, or black."""
    raw=bytearray()
    for t in range(32):
        for y in range(180):
            for x in range(320):
                v=220 if 20+t*6 <= x < 60+t*6 and 60 <= y < 105 else 24
                raw.extend((0,)+(v if hidden else 0,)*3 if x<160 else (255,v,v,v))
    return bytes(raw)
def shown(raw):
    """`raw` with the colour of transparent pixels cleared."""
    return b"".join(raw[i:i+4] if raw[i] else bytes(4) for i in range(0,len(raw),4))
source=scratch/"input-masked.argb"; source.write_bytes(masked_frames(True))
clean=scratch/"input-masked-clean.argb"; clean.write_bytes(masked_frames(False))
STRAIGHT,OPAQUE=0,2
for mode,index in (("overlay",0),("matte",1),("swarm",3)):
    options=["--mode",mode,"--straight-alpha"]
    visible=shown(reference(f"{mode} masked",*options,"--hidden-color",frames=clean))
    whole=reference(f"{mode} opaque",*options)
    assert visible!=shown(whole),f"{mode}: the mask changes nothing"
    # A clip marked opaque draws its hidden half too: its alpha means nothing.
    for alpha,expected in ((STRAIGHT,visible),(OPAQUE,whole)):
        out=scratch/"output.argb"
        name=f"{mode} masked alpha={alpha}"
        host.run(name,source,out,index,8,0,alpha,0)
        actual=out.read_bytes()
        if alpha==STRAIGHT:
            actual=shown(actual)
        assert actual==expected,f"{name}: wrong picture"
        cases+=1
        print(f"{name}: same",flush=True)
host.close(); cli.close()
print(f"{cases} DLL/CLI comparisons passed")
