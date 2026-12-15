"""Collect the Isaac 4.2 people characters into a/people/<name>/ (run once, needs internet)."""
import asyncio, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "a" / "people"
S3 = "http://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.2/Isaac/People/Characters/"
NAMES = ["F_Business_02", "F_Medical_01", "M_Medical_01", "female_adult_police_01_new", "female_adult_police_03_new",
         "male_adult_police_04", "male_adult_construction_03", "original_male_adult_construction_02"]
sys.argv = [sys.argv[0]]
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaacsim import SimulationApp
kit = Path(sys.executable).parent / "Lib/site-packages/isaacsim/apps/isaac42_capstone.kit"
app = SimulationApp({"headless": True}, experience=str(kit) if kit.exists() else "")
from omni.isaac.core.utils.extensions import enable_extension
enable_extension("omni.kit.usd.collect"); app.update()
from omni.kit.usd.collect import Collector
from pxr import Usd
async def main():
    idx = {}
    for n in NAMES:
        sp = OUT / "_staging" / f"{n}.usda"; sp.parent.mkdir(parents=True, exist_ok=True)
        st = Usd.Stage.CreateNew(str(sp)); st.DefinePrim("/Item", "Xform").GetReferences().AddReference(S3 + f"{n}/{n}.usd"); st.GetRootLayer().Save()
        await Collector(str(sp), str(OUT / n), flat_collection=True, skip_existing=True).collect(None, None)
        loc = OUT / n / sp.name
        idx[n] = str(loc.relative_to(ROOT / "a")).replace("\\", "/") if loc.exists() else None
        print("collected", n, idx[n], flush=True)
    (OUT / "index.json").write_text(json.dumps(idx, indent=1), encoding="utf-8")
    print("FETCH_DONE", flush=True)
t = asyncio.ensure_future(main())
while not t.done(): app.update()
e = t.exception(); app.close()
if e: raise e
