"""Download the NVIDIA assets used by the photoreal scene into assets/nvidia (run once, needs internet).

  conda activate env_isaacsim42
  python photoreal\fetch_assets.py
"""
import asyncio
import json
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "a"  # short root: Windows paths are limited to 260 characters
S3 = "http://omniverse-content-production.s3-us-west-2.amazonaws.com/"
DT = S3 + "Assets/DigitalTwin/Assets/Warehouse/"
ASSETS = {
    "air_compressor": DT + "Equipment/Compressors/AirVertical_A/AirCompressorVertical_A01_01.usd",
    "gas_cylinder_cart": DT + "Equipment/Hand_Trucks/Gas_Cylinder_A/GasCylinderHandTruck_A01_PR_V_NVD_01.usd",
    "drum_hand_truck": DT + "Equipment/Drum_Handling/Truck_A/DrumTruck_A01_PR_V_NVD_01.usd",
    "ibc_tank": DT + "Storage/IBC_Tanks/Tank_A/IBCTank_A01_PR_NVD_01.usd",
    "industrial_drum": DT + "Storage/Drums/Fiber_A/FiberDrum_A01_PR_NVD_01.usd",
    "industrial_drum_b": DT + "Storage/Drums/Fiber_A/FiberDrum_A02_PR_NVD_01.usd",
    "pallet": DT + "Shipping/Pallets/Plastic/Economy_A/EconomyPlasticPallet_A01_PR_NVD_01.usd",
    "pallet_b": DT + "Shipping/Pallets/Plastic/ClosedDeckExport_A/ClosedDeckExportPallet_A01_PR_NVD_01.usd",
    "traffic_cone": DT + "Safety/Cones/Colored_Traffic/ColoredTrafficCone_A01_71cm_PR_V_NVD_01.usd",
    "traffic_cone_b": DT + "Safety/Cones/Heavy-Duty_Traffic/HeavyDutyTrafficCone_A01_46cm_PR_V_NVD_01.usd",
    "hand_cart": DT + "Equipment/Carts/WireTiltCart_A/WireTiltCart_A01_01.usd",
    "forklift": DT + "Equipment/Forklifts/Forklift_C/Forklift_C01_PR_V_NVD_01.usd",
    **{f"wood_crate_a0{i}": DT + f"Shipping/Wood_Crate_on_Pallet/HeavyDuty_A/HeavyDutyWoodCrateAssembly_A0{i}_PR_NVD_01.usd" for i in range(1, 7)},
    "wood_crate_b04": DT + "Shipping/Wood_Crates/HeavyDuty_A/HeavyDutyWoodCrate_A04_240x120x110cm_PR_NV_01.usd",
    "hand_cart_orig": DT + "Equipment/Carts/GravityShelfBinOrganizer_A/GravityShelfBinOrganizer_A01_01.usd",
    "ply_b01": DT + "Shipping/Wood_Crates/Plywood_B/PlywoodCrate_B01_100x100x100cm_PR_NV_01.usd",
    "ply_b02": DT + "Shipping/Wood_Crates/Plywood_B/PlywoodCrate_B02_100x100x100cm_PR_NV_01.usd",
    "ply_b03": DT + "Shipping/Wood_Crates/Plywood_B/PlywoodCrate_B03_200x100x100cm_PR_NV_01.usd",
    "ply_b06": DT + "Shipping/Wood_Crates/Plywood_B/PlywoodCrate_B06_300x200x100cm_PR_NV_01.usd",
    "stacker": DT + "Equipment/Forklifts/Forklift_A/Forklift_A01_PR_V_NVD_01.usd",
    "crate_pile_a": S3 + "Assets/ArchVis/Industrial/Containers/Wooden/WoodenCrate_A1.usd",
    "crate_pile_b": S3 + "Assets/ArchVis/Industrial/Containers/Wooden/WoodenCrate_B1.usd",
    "crate_pile_d": S3 + "Assets/ArchVis/Industrial/Containers/Wooden/WoodenCrate_D1.usd",
    "person": S3 + "Assets/Isaac/4.2/Isaac/People/Characters/male_adult_construction_01_new/male_adult_construction_01_new.usd",
    "rider": S3 + "Assets/Isaac/4.2/Isaac/People/Characters/male_adult_construction_05_new/male_adult_construction_05_new.usd",
    "bin_cart": DT + "Equipment/Carts/BinCart_A/BinCart_A01_01.usd",  # bbox = GT hand_cart
    "rack_a01": DT + "Shelving/Racks/Rack_A/Rack_A01_PR_NVD_01.usd",  # bbox = GT storage_rack
    "car_suv": S3 + "SensorRTX/sensor-rtx-tutorial-content-1.0/simready/generic_suv_compact_2019/simready/generic_suv_compact_2019.usd",
    "car_camry": S3 + "SensorRTX/sensor-rtx-tutorial-content-1.0/simready/toyota_camry_2016/simready/toyota_camry_2016.usd",
    "bike_predator": S3 + "Demos/MFG/Predator_Cycling/Predator_Viz.usd",
    "v_flatbed_blue": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/vehicles/honey/purpose_flatbed_04/2023/main.usd",
    "v_flatbed_blue2": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/vehicles/honey/purpose_flatbed_02/2023/main.usd",
    "v_flatbed_plain": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/vehicles/honey/purpose_flatbed_01/2023/main.usd",
    "v_excavator": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/vehicles/hero/excavator_large/2024/main.usd",
    "v_sedan_silver": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/vehicles/tri/auto_01/2023/main.usd",
    "v_bicycle_rider": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/props_general/ncap_bicycle/ncap_bicycle.usd",
    "v_bicycle_red": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/props_general/obs_hybrid_bicycle_01/obs_hybrid_bicycle_01.usd",
    "v_bicycle_teal": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/props_general/bike_01/bike_01.usd",
    "v_scooter": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/vehicles/honey/scooter/2023/main.usd",
    "v_boxtruck": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/vehicles/honey/purpose_boxtruck_moving/2023/main.usd",
    "v_fireengine": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/vehicles/honey/fireengine1/2023/main.usd",
    "v_bus": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/vehicles/honey/ohm/2024/main.usd",
    "v_semi": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/vehicles/honey/grand/2024/main.usd",
    "v_dump": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/vehicles/honey/drop_dumptruck_01/2024/main.usd",
    "v_stacker": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/props_general/forklift_01/forklift_01.usd",
    "v_loader": S3 + "Assets/Isaac/4.5/NVIDIA/dsready_content/nv_content/common_assets/vehicles/hero/front_wheel_loader/2024/main.usd",
    "anim_idle": S3 + "Assets/Isaac/4.2/Isaac/People/Animations/stand_idle_loop.skelanim.usd",
    "anim_sit": S3 + "Assets/Isaac/4.2/Isaac/People/Animations/Sit.skelanim.usd",
}
SKIES = [S3 + "Assets/Skies/Clear/syferfontein_18d_clear_4k.hdr", S3 + "Assets/Skies/Clear/noon_grass_4k.hdr"]

sys.argv = [sys.argv[0]]
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaacsim import SimulationApp  # noqa: E402

kit = Path(sys.executable).parent / "Lib/site-packages/isaacsim/apps/isaac42_capstone.kit"
app = SimulationApp({"headless": True}, experience=str(kit) if kit.exists() else "")
from omni.isaac.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("omni.kit.usd.collect")
app.update()
from omni.kit.usd.collect import Collector  # noqa: E402
from pxr import Usd  # noqa: E402


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = {}
    for name, url in ASSETS.items():
        stage_path = OUT / "_staging" / f"{name}.usda"
        stage_path.parent.mkdir(parents=True, exist_ok=True)
        st = Usd.Stage.CreateNew(str(stage_path))
        st.DefinePrim("/Item", "Xform").GetReferences().AddReference(url)
        st.GetRootLayer().Save()
        dest = OUT / name
        print("collect", name, flush=True)
        await Collector(str(stage_path), str(dest), flat_collection=True, skip_existing=True).collect(None, None)
        local = dest / stage_path.name  # the collected wrapper stage; the asset is referenced under /Item
        index[name] = str(local.relative_to(OUT)).replace("\\", "/") if local.exists() else None
        print("  ->", index[name], flush=True)
    for url in SKIES:
        p = OUT / "sky" / Path(url).name
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            urllib.request.urlretrieve(url, p)
        index["sky_" + p.stem] = str(p.relative_to(OUT)).replace("\\", "/")
    (OUT / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    print("FETCH_DONE", sum(v is not None for v in index.values()), "of", len(index), flush=True)


task = asyncio.ensure_future(main())
while not task.done():
    app.update()
err = task.exception()
app.close()
if err:
    raise err
